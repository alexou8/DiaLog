/**
 * Where a number in a sentence came from.
 *
 * Every glucose number a finding states is a weighted sum of stored readings:
 * an average gives each of them a share, a change gives the readings before
 * the meal a negative one. Keeping those weights answers two questions a count
 * attached to the whole finding cannot: how many distinct readings are behind
 * this number, and what could be worked out by combining it with the others.
 *
 * Only used to decide what may leave the deployment
 * (lib/services/evidence-bundle.ts). The weights themselves never do.
 */
import { MIN_SHARED_GROUP } from '@/lib/domain/evidence';

/** Reading id to its weight in the number. */
export type ReadingWeights = ReadonlyMap<string, number>;

/** A number together with the readings it was computed from. */
export interface Measured {
  value: number;
  weights: ReadingWeights;
}

/** One glucose number quoted in a finding's statement. */
export interface StatedFigure {
  label: string;
  /** Exactly as it appears in the statement, unit included. */
  text: string;
  /**
   * Distinct records behind it: readings, or the days, nights or meals they
   * were first averaged into, whichever is fewer.
   */
  records: number;
  weights: ReadingWeights;
}

const EPSILON = 1e-12;

function weightedSum(parts: readonly { of: Measured; weight: number }[]): Measured {
  const weights = new Map<string, number>();
  let value = 0;
  for (const { of, weight } of parts) {
    value += of.value * weight;
    for (const [id, w] of of.weights) weights.set(id, (weights.get(id) ?? 0) + w * weight);
  }
  // A reading that ends one meal and starts another can cancel out entirely.
  for (const [id, w] of weights) if (Math.abs(w) < EPSILON) weights.delete(id);
  return { value, weights };
}

export function averageOf(items: readonly Measured[]): Measured | null {
  if (items.length === 0) return null;
  const { weights } = weightedSum(items.map((of) => ({ of, weight: 1 / items.length })));
  // Summed and then divided, as the statistics do, so both round the same way.
  return { value: items.reduce((total, { value }) => total + value, 0) / items.length, weights };
}

export const differenceOf = (a: Measured, b: Measured): Measured =>
  weightedSum([
    { of: a, weight: 1 },
    { of: b, weight: -1 },
  ]);

export function stated(
  label: string,
  text: string,
  measured: Measured,
  /** How many days, nights or meals were averaged. */
  units: number,
): StatedFigure {
  return {
    label,
    text,
    records: Math.min(units, measured.weights.size),
    weights: measured.weights,
  };
}

/**
 * Whether these numbers, taken together, protect every group of fewer than
 * MIN_SHARED_GROUP readings.
 *
 * Whoever holds the numbers can add and subtract them. The average of ten
 * readings and the average of nine of them give the tenth exactly, though each
 * covers more than five. In general some combination isolates four readings or
 * fewer only if taking those readings away leaves the numbers with less
 * information between them, that is, lowers the rank of the weights.
 *
 * So the readings are dealt into five separate sets, each of full rank on its
 * own. Taking away four readings can spoil four of the sets at most, and the
 * fifth still holds the full rank. The dealing is greedy, so it can refuse a
 * safe combination. It cannot allow an unsafe one.
 */
export function protectsSmallGroups(figures: readonly ReadingWeights[]): boolean {
  const ids = new Set(figures.flatMap((weights) => [...weights.keys()]));
  // Common patterns first, so the rare ones are kept for the sets that need them.
  const patterns = new Map<string, number[][]>();
  for (const id of ids) {
    const row = figures.map((weights) => weights.get(id) ?? 0);
    const key = row.map((w) => w.toPrecision(9)).join('|');
    const same = patterns.get(key);
    if (same) same.push(row);
    else patterns.set(key, [row]);
  }
  const groups = [...patterns.values()].sort((a, b) => b.length - a.length);

  let fullRank: number | null = null;
  for (let set = 0; set < MIN_SHARED_GROUP; set++) {
    const basis: { row: number[]; pivot: number }[] = [];
    for (const group of groups) {
      const candidate = group[group.length - 1];
      // Rows in one group are identical, so one of them is all a set can use.
      if (candidate && extendsBasis(basis, candidate)) group.pop();
      if (basis.length === figures.length) break;
    }
    fullRank ??= basis.length;
    if (basis.length < fullRank) return false;
  }
  return true;
}

/** Adds `row` to the basis if it is independent of it. */
function extendsBasis(basis: { row: number[]; pivot: number }[], row: number[]): boolean {
  const largest = (r: readonly number[]) => Math.max(...r.map(Math.abs));
  const scale = largest(row);
  if (scale === 0) return false;
  const rest = row.map((w) => w / scale);
  for (const { row: b, pivot } of basis) {
    const factor = rest[pivot]! / b[pivot]!;
    if (factor !== 0) for (let i = 0; i < rest.length; i++) rest[i]! -= factor * b[i]!;
  }
  if (largest(rest) < 1e-9) return false;
  const pivot = rest.reduce((best, w, i) => (Math.abs(w) > Math.abs(rest[best]!) ? i : best), 0);
  basis.push({ row: rest, pivot });
  return true;
}
