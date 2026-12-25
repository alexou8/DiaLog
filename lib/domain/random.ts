/**
 * mulberry32: a small, fast, deterministic 32-bit PRNG. One seed always gives
 * one sequence, which experiment plans, the demo and the analytics rely on:
 * changing it would change stored schedules and published examples. Not for
 * secrets, and seeds that must be unpredictable come from `node:crypto`.
 */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
