/**
 * The analysis of a personal experiment, exactly as the plan fixed it.
 *
 * The only randomness relied on is the coin that ordered the days. Under "the
 * habit makes no difference", each day would have come out the same whichever
 * way its block had been ordered, so every one of the 2^m orders gives a
 * difference that was equally likely. The p-value is the share of those that
 * are at least as extreme as the one that happened. That needs no normal
 * distribution, no equal variances and no independence between days, which is
 * the point: one person's glucose has none of those.
 *
 * Pure: no database, no clock.
 */
import { mean } from '@/lib/analytics/stats';
import type { Arm } from './design';

export type Adherence = 'FOLLOWED' | 'NOT_FOLLOWED';

/** One planned day with what was (or was not) measured. */
export interface DayResult {
  dayKey: string;
  blockIndex: number;
  position: number;
  arm: Arm;
  adherence: Adherence | null;
  /** Change from before the meal, or null with the reason in `status`. */
  changeMgdl: number | null;
  status: DayStatus;
}

export type DayStatus =
  | 'usable'
  | 'no-meal'
  | 'no-reading-before'
  | 'no-reading-after'
  | 'recent-earlier-meal'
  | 'next-meal-too-soon'
  /** The day is not over, or its readings could still change. */
  | 'pending'
  /** Never happened, because the experiment was ended first. */
  | 'not-reached';

/** Both days of a block, in calendar order, plus which came first. */
export interface CompleteBlock {
  blockIndex: number;
  first: number;
  second: number;
  habitFirst: boolean;
}

export function completeBlocks(days: readonly DayResult[]): CompleteBlock[] {
  const byBlock = new Map<number, DayResult[]>();
  for (const day of days)
    byBlock.set(day.blockIndex, [...(byBlock.get(day.blockIndex) ?? []), day]);
  const out: CompleteBlock[] = [];
  for (const [blockIndex, pair] of [...byBlock].sort((a, b) => a[0] - b[0])) {
    const first = pair.find((d) => d.position === 0);
    const second = pair.find((d) => d.position === 1);
    if (first?.changeMgdl == null || second?.changeMgdl == null) continue;
    out.push({
      blockIndex,
      first: first.changeMgdl,
      second: second.changeMgdl,
      habitFirst: first.arm === 'HABIT',
    });
  }
  return out;
}

/** Habit minus usual within each block. Negative means a smaller rise with the habit. */
export function blockDifferences(blocks: readonly CompleteBlock[]): number[] {
  return blocks.map((b) => (b.habitFirst ? b.first - b.second : b.second - b.first));
}

/** 2^20 orders is about a million; plans stop at 12 blocks, far below this. */
const MAX_ENUMERATED_BLOCKS = 20;

export interface RandomizationTest {
  /** Mean within-block difference, habit minus usual, less `shift`. */
  statistic: number;
  /** Orders the design could have drawn for these blocks. */
  assignments: number;
  /** How many of them are at least as extreme as the one drawn. */
  asExtreme: number;
  pValue: number;
}

/**
 * Exact two-sided randomization test of "the habit shifts the outcome by
 * exactly `shift`". Walks every order the design could have drawn, relabels
 * the days accordingly and recomputes the statistic.
 */
export function randomizationTest(
  blocks: readonly CompleteBlock[],
  shift = 0,
): RandomizationTest | null {
  const m = blocks.length;
  if (m === 0 || m > MAX_ENUMERATED_BLOCKS) return null;
  // Take the hypothesised shift off the habit days. If the hypothesis is
  // right, what is left is what each day would have been as a usual day, and
  // the labels are arbitrary.
  const asUsual = blocks.map((b) => ({
    first: b.first - (b.habitFirst ? shift : 0),
    second: b.second - (b.habitFirst ? 0 : shift),
  }));
  const statisticFor = (habitFirst: (i: number) => boolean) => {
    let total = 0;
    for (let i = 0; i < m; i++) {
      const { first, second } = asUsual[i]!;
      total += habitFirst(i) ? first - second : second - first;
    }
    return total / m;
  };

  const statistic = statisticFor((i) => blocks[i]!.habitFirst);
  // Sums of the same numbers in another order can differ in the last bits; a
  // tie must count as a tie or the p-value comes out too small.
  const scale = Math.max(1, ...asUsual.map((b) => Math.abs(b.first) + Math.abs(b.second)));
  const threshold = Math.abs(statistic) - 1e-9 * scale;
  const assignments = 2 ** m;
  let asExtreme = 0;
  for (let order = 0; order < assignments; order++) {
    if (Math.abs(statisticFor((i) => ((order >> i) & 1) === 1)) >= threshold) asExtreme += 1;
  }
  return { statistic, assignments, asExtreme, pValue: asExtreme / assignments };
}

export interface Interval {
  low: number;
  high: number;
}

/**
 * Every constant shift the test above would NOT reject at `alpha`: the
 * confidence interval that belongs to this test.
 *
 * Found exactly rather than by searching. Swapping the labels of a set S of
 * blocks makes the shifted statistic at least as large precisely when the mean
 * of the differences in S is at most the shift, so the p-value only changes at
 * the means of subsets of the differences. With c = floor(alpha/2 * 2^m), the
 * interval runs from the c-th smallest subset mean to the c-th largest. When
 * c is 0 the design cannot reject any shift and there is no finite interval.
 */
export function invertRandomizationTest(
  differences: readonly number[],
  alpha: number,
): Interval | null {
  const m = differences.length;
  if (m === 0 || m > MAX_ENUMERATED_BLOCKS) return null;
  const c = Math.floor((alpha / 2) * 2 ** m);
  if (c < 1) return null;
  const subsetMeans = new Float64Array(2 ** m - 1);
  for (let subset = 1; subset < 2 ** m; subset++) {
    let total = 0;
    let size = 0;
    for (let i = 0; i < m; i++) {
      if ((subset >> i) & 1) {
        total += differences[i]!;
        size += 1;
      }
    }
    subsetMeans[subset - 1] = total / size;
  }
  subsetMeans.sort();
  return { low: subsetMeans[c - 1]!, high: subsetMeans[subsetMeans.length - c]! };
}

export type Verdict = 'supported' | 'not-supported' | 'inconclusive';

export type VerdictReason =
  /** Smaller rise with the habit, more than chance ordering would explain. */
  | 'smaller-rise'
  /** Larger rise with the habit, more than chance ordering would explain. */
  | 'larger-rise'
  /** The interval rules out a drop as large as the plan set out to find. */
  | 'no-worthwhile-drop'
  | 'interval-too-wide'
  | 'too-few-blocks'
  | 'ended-early';

export interface ExperimentAnalysis {
  plannedBlocks: number;
  requiredBlocks: number;
  completeBlocks: number;
  /** Means over complete blocks only, so both describe the same blocks. */
  habitMeanMgdl: number | null;
  usualMeanMgdl: number | null;
  /** Habit minus usual. */
  differenceMgdl: number | null;
  pValue: number | null;
  assignments: number | null;
  interval: Interval | null;
  verdict: Verdict;
  reason: VerdictReason;
  endedEarly: boolean;
}

export interface AnalysisPlan {
  blocks: number;
  requiredBlocks: number;
  alpha: number;
  worthwhileDifferenceMgdl: number;
}

/**
 * Judge the experiment by its plan. Days are compared by what was assigned,
 * whether or not it was followed: people skip the walk on the days they feel
 * worst, so keeping only the days that went to plan would compare good days
 * with ordinary ones.
 */
export function analyzeExperiment(
  days: readonly DayResult[],
  plan: AnalysisPlan,
  options: { endedEarly: boolean },
): ExperimentAnalysis {
  const blocks = completeBlocks(days);
  const differences = blockDifferences(blocks);
  const test = randomizationTest(blocks);
  const interval = invertRandomizationTest(differences, plan.alpha);
  const { verdict, reason } = judge();

  return {
    plannedBlocks: plan.blocks,
    requiredBlocks: plan.requiredBlocks,
    completeBlocks: blocks.length,
    habitMeanMgdl: mean(blocks.map((b) => (b.habitFirst ? b.first : b.second))),
    usualMeanMgdl: mean(blocks.map((b) => (b.habitFirst ? b.second : b.first))),
    differenceMgdl: mean(differences),
    pValue: test?.pValue ?? null,
    assignments: test?.assignments ?? null,
    interval,
    verdict,
    reason,
    endedEarly: options.endedEarly,
  };

  function judge(): { verdict: Verdict; reason: VerdictReason } {
    // Stopping when the readings look good is how chance gets mistaken for an
    // effect, and the person can see their own readings throughout. So a plan
    // cut short never reaches a conclusion; its numbers are shown as they are.
    if (options.endedEarly) return { verdict: 'inconclusive', reason: 'ended-early' };
    if (blocks.length < plan.requiredBlocks || !test || !interval) {
      return { verdict: 'inconclusive', reason: 'too-few-blocks' };
    }
    if (test.pValue <= plan.alpha) {
      return test.statistic < 0
        ? { verdict: 'supported', reason: 'smaller-rise' }
        : { verdict: 'not-supported', reason: 'larger-rise' };
    }
    if (interval.low > -plan.worthwhileDifferenceMgdl) {
      return { verdict: 'not-supported', reason: 'no-worthwhile-drop' };
    }
    return { verdict: 'inconclusive', reason: 'interval-too-wide' };
  }
}
