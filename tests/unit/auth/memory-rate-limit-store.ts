/**
 * Stands in for `lib/auth/rate-limit-store.ts` in tests that mock the database.
 * The real store is tested in tests/integration/rate-limit.test.ts.
 */
import type { Hit } from '@/lib/auth/rate-limit-store';

const counts = new Map<string, number>();

export async function countHit(key: string, windowMs: number): Promise<Hit> {
  const count = (counts.get(key) ?? 0) + 1;
  counts.set(key, count);
  return { count, retryAfterSeconds: Math.ceil(windowMs / 1000) };
}
export async function deleteBudget(key: string): Promise<void> {
  counts.delete(key);
}
export async function deleteExpiredBudgets(): Promise<void> {}

export function clearBudgets(): void {
  counts.clear();
}
