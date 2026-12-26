/**
 * Where rate-limit budgets are counted: one Postgres row per budget and
 * window, shared by every server instance. Every time here comes from the
 * database clock, so instances whose clocks disagree still agree on a window.
 *
 * It is `statement_timestamp()`, not `clock_timestamp()`. The latter is read
 * afresh at each mention, so the count and the expiry could disagree on whether
 * a window had ended, and Postgres cannot use an index to compare against it.
 */
import { prisma } from '@/lib/db/prisma';

export interface Hit {
  /** Attempts in this window, this one included. */
  count: number;
  retryAfterSeconds: number;
}

/**
 * Count one attempt and return the new total, starting a new window when the
 * old one is over. One statement, so Postgres's row lock puts simultaneous
 * attempts in order and each gets its own number.
 */
export async function countHit(key: string, windowMs: number): Promise<Hit> {
  const rows = await prisma.$queryRaw<Hit[]>`
    INSERT INTO "RateLimitBucket" AS b ("key", "count", "resetAt")
    VALUES (${key}, 1, statement_timestamp() + ${windowMs}::int * interval '1 millisecond')
    ON CONFLICT ("key") DO UPDATE SET
      "count" = CASE WHEN b."resetAt" <= statement_timestamp() THEN 1 ELSE b."count" + 1 END,
      "resetAt" = CASE WHEN b."resetAt" <= statement_timestamp()
        THEN EXCLUDED."resetAt" ELSE b."resetAt" END
    RETURNING b."count",
      GREATEST(1, CEIL(EXTRACT(EPOCH FROM b."resetAt" - statement_timestamp())))::int
        AS "retryAfterSeconds"`;
  const hit = rows[0];
  if (!hit) throw new Error('The rate-limit store returned no row.');
  return hit;
}

export async function deleteBudget(key: string): Promise<void> {
  await prisma.rateLimitBucket.deleteMany({ where: { key } });
}

/**
 * Oldest first through the index on `resetAt`, bounded, and skipping rows in
 * use, so it never makes a request wait long however many budgets are live.
 */
export async function deleteExpiredBudgets(): Promise<void> {
  await prisma.$executeRaw`
    DELETE FROM "RateLimitBucket" WHERE "key" IN (
      SELECT "key" FROM "RateLimitBucket" WHERE "resetAt" <= statement_timestamp()
      ORDER BY "resetAt" LIMIT 500 FOR UPDATE SKIP LOCKED
    )`;
}
