'use server';

import { revalidatePath } from 'next/cache';
import { redirect } from 'next/navigation';
import { requireOnboardedUser } from '@/lib/auth/current-user';
import { audit } from '@/lib/auth/audit';
import { RATE_LIMITS, rateLimit } from '@/lib/auth/rate-limit';
import {
  createExperiment,
  deleteExperiment,
  finishExperiment,
  recordAdherence,
} from '@/lib/services/experiment-service';
import {
  createExperimentSchema,
  experimentAdherenceSchema,
  experimentIdSchema,
  fieldErrors,
} from '@/lib/validation';

export interface ExperimentActionState {
  ok: boolean;
  message?: string;
  errors?: Record<string, string>;
  /** Echoed back on failure so nothing chosen is lost without JavaScript. */
  values?: Record<string, string>;
}

const GONE = 'That experiment is no longer running. Go back to Experiments to see where it stands.';

async function limited(userId: string): Promise<ExperimentActionState | null> {
  const { ok } = await rateLimit(
    `write:${userId}`,
    RATE_LIMITS.write.limit,
    RATE_LIMITS.write.windowMs,
  );
  return ok
    ? null
    : {
        ok: false,
        message: 'Too many changes in a short time. Please wait a moment and try again.',
      };
}

function submitted(formData: FormData): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [key, value] of formData) {
    if (typeof value === 'string' && !key.startsWith('$')) out[key] = value;
  }
  return out;
}

/** The layout too: Insights, Reports and Home hold results back while one runs. */
function refresh(): void {
  revalidatePath('/app', 'layout');
}

export async function createExperimentAction(
  _prev: ExperimentActionState | null,
  formData: FormData,
): Promise<ExperimentActionState> {
  const user = await requireOnboardedUser();
  const blocked = await limited(user.id);
  if (blocked) return { ...blocked, values: submitted(formData) };
  const parsed = createExperimentSchema.safeParse(Object.fromEntries(formData));
  if (!parsed.success) {
    return { ok: false, errors: fieldErrors(parsed.error), values: submitted(formData) };
  }
  const created = await createExperiment(user.id, {
    habitId: parsed.data.habitId,
    blocks: parsed.data.blocks,
    timezone: user.profile.timezone,
  });
  if (!created.ok) {
    return {
      ok: false,
      message:
        'You already have an experiment running. Finish or end it first: two at once would blur each other.',
      values: submitted(formData),
    };
  }
  await audit({ userId: user.id, action: 'experiment.create', entity: 'experiment' });
  refresh();
  redirect(`/app/experiments/${created.id}`);
}

export async function recordAdherenceAction(
  _prev: ExperimentActionState | null,
  formData: FormData,
): Promise<ExperimentActionState> {
  const user = await requireOnboardedUser();
  const blocked = await limited(user.id);
  if (blocked) return { ...blocked, values: submitted(formData) };
  const parsed = experimentAdherenceSchema.safeParse(Object.fromEntries(formData));
  if (!parsed.success) {
    return { ok: false, errors: fieldErrors(parsed.error), values: submitted(formData) };
  }
  const outcome = await recordAdherence(user.id, parsed.data);
  if (outcome === 'not-found') return { ok: false, message: GONE };
  if (outcome === 'future-day') {
    return { ok: false, message: 'That day has not come yet.', values: submitted(formData) };
  }
  refresh();
  return { ok: true, message: 'Saved. Thank you.' };
}

async function finish(
  formData: FormData,
  how: 'completed' | 'ended-early',
): Promise<ExperimentActionState> {
  const user = await requireOnboardedUser();
  const blocked = await limited(user.id);
  if (blocked) return blocked;
  const parsed = experimentIdSchema.safeParse(Object.fromEntries(formData));
  if (!parsed.success) return { ok: false, message: GONE };
  const { experimentId } = parsed.data;
  const outcome = await finishExperiment(user.id, experimentId, how);
  if (outcome === 'not-found') return { ok: false, message: GONE };
  if (outcome === 'not-ready') {
    return {
      ok: false,
      message: 'The last day is not over yet. The result opens once its readings are in.',
    };
  }
  await audit({ userId: user.id, action: `experiment.${how}`, entity: 'experiment' });
  refresh();
  redirect(`/app/experiments/${experimentId}/result`);
}

export async function completeExperimentAction(
  _prev: ExperimentActionState | null,
  formData: FormData,
): Promise<ExperimentActionState> {
  return finish(formData, 'completed');
}

export async function endExperimentEarlyAction(
  _prev: ExperimentActionState | null,
  formData: FormData,
): Promise<ExperimentActionState> {
  return finish(formData, 'ended-early');
}

export async function deleteExperimentAction(
  _prev: ExperimentActionState | null,
  formData: FormData,
): Promise<ExperimentActionState> {
  const user = await requireOnboardedUser();
  const blocked = await limited(user.id);
  if (blocked) return blocked;
  const parsed = experimentIdSchema.safeParse(Object.fromEntries(formData));
  if (!parsed.success || !(await deleteExperiment(user.id, parsed.data.experimentId))) {
    return { ok: false, message: 'That experiment was not found. It may already be deleted.' };
  }
  await audit({ userId: user.id, action: 'experiment.delete', entity: 'experiment' });
  refresh();
  redirect('/app/experiments');
}
