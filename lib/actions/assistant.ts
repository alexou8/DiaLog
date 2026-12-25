'use server';

import { prisma } from '@/lib/db/prisma';
import { requireOnboardedUser } from '@/lib/auth/current-user';
import { audit } from '@/lib/auth/audit';
import { isDemoEmail } from '@/lib/auth/demo';
import { RATE_LIMITS, rateLimit } from '@/lib/auth/rate-limit';
import { analyzeUser, defaultWindow, toEvidenceBundle } from '@/lib/services/analytics-service';
import { answerQuestion, parseMealText } from '@/lib/ai/pipeline';
import { resolveProviderForUser } from '@/lib/ai/provider';
import type { AssistantAnswer, MealParse } from '@/lib/ai/schemas';
import { assistantQuestionSchema, fieldErrors, quickLogSchema } from '@/lib/validation';

export interface AssistantState {
  ok: boolean;
  message?: string;
  errors?: Record<string, string>;
  question?: string;
  answer?: AssistantAnswer;
  providerId?: string;
  usedFallback?: boolean;
  /** The question described a possible emergency; `answer` is the fixed safety template. */
  emergency?: boolean;
  /** Findings the answer is allowed to cite, so the UI can show the evidence. */
  citedFindings?: {
    id: string;
    statement: string;
    sampleSize: number;
    basis: string;
    evidenceLevel: string;
  }[];
}

/**
 * The shared demo account never counts as consenting to external AI, even if
 * its row carries a consent timestamp (set before granting was locked for it,
 * see updatePreferencesAction): one visitor's consent must not send another
 * visitor's free text to a third party.
 */
function hasExternalConsent(user: {
  email: string;
  profile: { externalAiConsentAt: Date | null };
}): boolean {
  return !isDemoEmail(user.email) && user.profile.externalAiConsentAt != null;
}

const DETAIL_BY_PROFILE = { SIMPLE: 'simple', STANDARD: 'standard', DETAILED: 'detailed' } as const;

export async function askAssistantAction(
  _prev: AssistantState | null,
  formData: FormData,
): Promise<AssistantState> {
  const user = await requireOnboardedUser();

  if (!user.profile.aiEnabled) {
    return {
      ok: false,
      message:
        'The assistant is switched off for your account. You can turn it back on in Settings.',
    };
  }

  const limit = await rateLimit(`ai:${user.id}`, RATE_LIMITS.ai.limit, RATE_LIMITS.ai.windowMs);
  if (!limit.ok) {
    return {
      ok: false,
      message: 'You have asked a lot of questions in a short time. Please try again shortly.',
    };
  }

  const parsed = assistantQuestionSchema.safeParse({
    question: formData.get('question'),
    detailLevel: formData.get('detailLevel') ?? DETAIL_BY_PROFILE[user.profile.detailLevel],
  });
  if (!parsed.success) return { ok: false, errors: fieldErrors(parsed.error) };

  const window = defaultWindow(90);
  const { result } = await analyzeUser(user.id, user.profile, window);
  const bundle = toEvidenceBundle(result, user.profile, window);

  // Without consent this resolves to the local provider, so neither the
  // question nor anything else leaves the server. The pipeline re-applies the
  // same gate (and the bundle redaction) itself, so this call site cannot be
  // the only thing standing between the question and a third party.
  const externalConsent = hasExternalConsent(user);
  const outcome = await answerQuestion({
    question: parsed.data.question,
    bundle,
    detailLevel: parsed.data.detailLevel,
    provider: resolveProviderForUser({ preferred: process.env.AI_PROVIDER, externalConsent }),
    externalConsent,
  });

  const cited = outcome.answer.citedFindingIds
    .map((id) => bundle.findings.find((finding) => finding.id === id))
    .filter((finding): finding is NonNullable<typeof finding> => finding != null)
    .map((finding) => ({
      id: finding.id,
      statement: finding.statement,
      sampleSize: finding.sampleSize,
      basis: finding.basis,
      evidenceLevel: finding.evidenceLevel,
    }));

  // Conversations are stored so the user can look back at what they asked.
  // The evidence used is stored alongside, so an old answer can still be audited.
  // The conversation id comes from the client, so it is never trusted as a
  // sole key. An `upsert` keyed on `{ id }` alone would match — and append
  // messages to — a conversation owned by somebody else, which is exactly the
  // ownership rule lib/db/health-records.ts exists to enforce for every other
  // record type. Resolve the id scoped to the signed-in user and fall back to
  // a fresh conversation when it does not match, rather than writing into a
  // row we do not own.
  const requestedId = formData.get('conversationId')?.toString();
  const title = parsed.data.question.slice(0, 80);
  const existing = requestedId
    ? await prisma.aIConversation.findFirst({
        where: { id: requestedId, userId: user.id },
        select: { id: true },
      })
    : null;
  const conversation =
    existing ?? (await prisma.aIConversation.create({ data: { userId: user.id, title } }));

  await prisma.aIMessage.createMany({
    data: [
      { conversationId: conversation.id, role: 'user', content: parsed.data.question },
      {
        conversationId: conversation.id,
        role: 'assistant',
        content: outcome.answer.shortAnswer,
        evidence: { findings: cited },
        providerId: outcome.providerId,
      },
    ],
  });

  await audit({ userId: user.id, action: 'ai.question', detail: outcome.providerId });

  return {
    ok: true,
    question: parsed.data.question,
    answer: outcome.answer,
    providerId: outcome.providerId,
    usedFallback: outcome.usedFallback,
    emergency: outcome.emergency,
    citedFindings: cited,
  };
}

export interface QuickLogState {
  ok: boolean;
  message?: string;
  errors?: Record<string, string>;
  original?: string;
  proposal?: MealParse;
  providerId?: string;
  /** The text described a possible emergency; show `emergencyAnswer` before the proposal. */
  emergency?: boolean;
  /** The fixed safety template (same as the assistant's); present only when `emergency`. */
  emergencyAnswer?: AssistantAnswer;
}

/**
 * Turn a sentence into proposed records. Nothing is saved here — the proposal
 * is returned for the user to check and edit first.
 */
export async function proposeQuickLogAction(
  _prev: QuickLogState | null,
  formData: FormData,
): Promise<QuickLogState> {
  const user = await requireOnboardedUser();
  if (!user.profile.aiEnabled) {
    return {
      ok: false,
      message: 'Quick logging uses the assistant, which is switched off for your account.',
    };
  }

  const limit = await rateLimit(`ai:${user.id}`, RATE_LIMITS.ai.limit, RATE_LIMITS.ai.windowMs);
  if (!limit.ok) return { ok: false, message: 'Please wait a moment before trying again.' };

  const parsed = quickLogSchema.safeParse({ text: formData.get('text') });
  if (!parsed.success) return { ok: false, errors: fieldErrors(parsed.error) };

  // Quick-log text is free text (a meal sentence can name medication or
  // symptoms), so it gets the same consent gate as a question. It used to go
  // to the external provider word for word with no consent check (review C2).
  const externalConsent = hasExternalConsent(user);
  const outcome = await parseMealText({
    text: parsed.data.text,
    provider: resolveProviderForUser({ preferred: process.env.AI_PROVIDER, externalConsent }),
    externalConsent,
  });

  await audit({ userId: user.id, action: 'ai.quick_log_parse', detail: outcome.providerId });

  return {
    ok: true,
    original: parsed.data.text,
    proposal: outcome.parse,
    providerId: outcome.providerId,
    emergency: outcome.emergency,
    ...(outcome.emergencyAnswer ? { emergencyAnswer: outcome.emergencyAnswer } : {}),
  };
}
