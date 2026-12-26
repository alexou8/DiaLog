/**
 * Fixed-window rate limiting, counted in Postgres.
 *
 * The counts are shared by every server instance and survive a restart. They
 * used to live in a Map per process, which on serverless gave an attacker a
 * fresh budget on every warm instance and every cold start.
 *
 * If the store cannot be reached, the attempt is refused, never let through:
 * these budgets are the only brake on password guessing. That costs no
 * availability worth having, because every limited action needs the same
 * database to do its work. See docs/SECURITY.md, "Rate limiting".
 */
import { createHmac } from 'node:crypto';
import { countHit, deleteBudget, deleteExpiredBudgets } from './rate-limit-store';

export interface RateLimitResult {
  ok: boolean;
  remaining: number;
  retryAfterSeconds: number;
}

/**
 * The store could not be reached. Left uncaught it fails the request, which is
 * the safe outcome; a route that redirects catches it to show its own message.
 */
export class RateLimitUnavailableError extends Error {
  constructor(cause: unknown) {
    super('The rate-limit store could not be reached, so the request was refused.', { cause });
    this.name = 'RateLimitUnavailableError';
  }
}

export async function rateLimit(
  key: string,
  limit: number,
  windowMs: number,
): Promise<RateLimitResult> {
  await cleanUpNowAndThen();
  let hit;
  try {
    hit = await countHit(storedKey(key), windowMs);
  } catch (error) {
    throw new RateLimitUnavailableError(error);
  }
  return hit.count > limit
    ? { ok: false, remaining: 0, retryAfterSeconds: hit.retryAfterSeconds }
    : { ok: true, remaining: limit - hit.count, retryAfterSeconds: 0 };
}

/**
 * Forget a budget. Used where a budget should only count failures: the caller
 * still charges every attempt up front (so concurrent requests cannot all slip
 * past the check before any is counted) and refunds the whole budget once an
 * attempt succeeds.
 */
export async function resetRateLimit(key: string): Promise<void> {
  try {
    await deleteBudget(storedKey(key));
  } catch {
    // The attempt already succeeded. A budget left charged expires by itself.
  }
}

const CLEAN_UP_EVERY_MS = 60_000;
let lastCleanUp = 0;

/** Expired rows are swept by ordinary traffic, at most once a minute per instance. */
async function cleanUpNowAndThen(): Promise<void> {
  if (Date.now() - lastCleanUp < CLEAN_UP_EVERY_MS) return;
  lastCleanUp = Date.now();
  try {
    await deleteExpiredBudgets();
  } catch {
    // An expired row left behind is ignored by the count, only untidy.
  }
}

function secret(): string {
  const value = process.env.AUTH_SECRET;
  if (!value || value.length < 32) throw new Error('Rate limiting is not configured.');
  return value;
}

/**
 * Keys name an IP address, an email or a user id. The table holds only their
 * HMAC: a plain hash of an IPv4 address can be reversed by trying them all.
 */
function storedKey(key: string): string {
  return createHmac('sha256', secret()).update(`rate-limit-bucket\0${key}`).digest('hex');
}

/**
 * Bucket key for one account, derived from the email typed into a form.
 *
 * Keyed by the address rather than a user id so an unknown address is limited
 * exactly like a known one; anything else would make the limiter itself an
 * account-existence oracle. HMAC'd here as well as in the store, so the raw
 * address goes no further than this function. `scope` is mixed into the MAC so the sign-in
 * and any future per-account buckets can never collide. Callers must already
 * have checked that AUTH_SECRET is configured (both credential actions do).
 */
export function accountRateLimitKey(scope: string, email: string): string {
  const digest = createHmac('sha256', secret())
    .update(`rate-limit-account\0${scope}\0`)
    .update(email.trim().toLowerCase())
    .digest('hex');
  return `${scope}:${digest}`;
}

export const RATE_LIMITS = {
  signIn: { limit: 10, windowMs: 15 * 60_000 },
  // Per ACCOUNT (by email), on top of the per-IP budget above. The IP budget
  // stops one client trying many accounts; this one stops many clients (a
  // botnet, or one client rotating addresses) trying one account. Looser than
  // the IP budget because anyone can spend it on a victim's behalf: at 20 per
  // 15 minutes a deliberate lockout lasts at most a quarter of an hour and
  // leaves password recovery and Google sign-in working, while a distributed
  // guesser gets ~80 guesses an hour against a
  // password of at least 10 characters. A successful sign-in clears the
  // bucket, so only failures accumulate: otherwise ordinary traffic to one
  // account (the shared demo, whose recovery and Google paths are disabled)
  // locked it out for everyone.
  signInAccount: { limit: 20, windowMs: 15 * 60_000 },
  // Starting a redirect to Google is not a credential guess — there is nothing
  // to brute force — so this gets its own, looser budget rather than spending
  // the sign-in one. It exists only to stop the endpoint being used to mint
  // attempt cookies in bulk. Shared-NAT offices and the e2e suite both make
  // more than ten of these in a quarter of an hour.
  oauthStart: { limit: 30, windowMs: 15 * 60_000 },
  signUp: { limit: 5, windowMs: 60 * 60_000 },
  passwordResetIp: { limit: 10, windowMs: 15 * 60_000 },
  passwordResetEmail: { limit: 3, windowMs: 60 * 60_000 },
  passwordResetSubmit: { limit: 10, windowMs: 15 * 60_000 },
  import: { limit: 20, windowMs: 60 * 60_000 },
  ai: { limit: 30, windowMs: 60 * 60_000 },
  write: { limit: 240, windowMs: 60 * 60_000 },
} as const;
