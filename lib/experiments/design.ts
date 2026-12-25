/**
 * The plan: what is compared, for how long, in what order, and how it will be
 * judged. Everything here is decided before the first day and never revised,
 * because a rule chosen after seeing the readings can be chosen to fit them.
 *
 * Design: pairs ("blocks") of consecutive days. Within each block one day is
 * the habit and the other is usual, and a fair seeded draw decides which comes
 * first. Pairing neighbouring days cancels slow drift (a good week, a new
 * sensor); the random order is what makes the comparison an experiment rather
 * than an observation, and it is also the entire basis of the statistics in
 * analysis.ts: no distribution is assumed anywhere.
 */
import { mulberry32 } from '@/lib/analytics/ml/cluster';
import { MEAL_EPISODE_RULES } from '@/lib/analytics/meal-episodes';
import { dayKeyInZone, zonedDateToUtc } from '@/lib/domain/time';
import type { HabitId } from './habits';

/**
 * Stored with every experiment, and checked whenever one is read: a plan is
 * judged by the rules it was fixed under or not at all. Bump it when a rule
 * below, or the choice of records in `experimentRecords`, changes, and keep the
 * old rules for the plans that still run on them.
 *
 * Version 1 existed only before the feature was released, so no code for it is
 * kept: it let readings from before the draw into the result and settled the
 * last day at 3 am by the clock.
 */
export const PLAN_VERSION = 2;

export const ARMS = ['HABIT', 'USUAL'] as const;
export type Arm = (typeof ARMS)[number];

export const ALPHA = 0.05;

/**
 * The smallest difference the plan sets out to find: 1 mmol/L (18 mg/dL).
 * A home meter may be up to 15 mg/dL off at everyday levels and still meet its
 * accuracy standard (ISO 15197), so a smaller average difference is hard to
 * tell from the meter itself. A convention, not a clinical threshold.
 */
export const WORTHWHILE_DIFFERENCE_MGDL = 18;

/** 4 is offered although it cannot answer: the setup page says so, which is the lesson. */
export const BLOCK_OPTIONS = [4, 6, 8, 10, 12] as const;
export type BlockCount = (typeof BLOCK_OPTIONS)[number];
export const DEFAULT_BLOCKS: BlockCount = 8;

/**
 * With k blocks there are 2^k equally likely orders. The most extreme result
 * possible is matched only by its mirror image, so no two-sided p-value can be
 * below 2/2^k whatever the readings say.
 */
export function smallestPValue(blocks: number): number {
  return 2 / 2 ** blocks;
}

/** Fewest complete blocks that could reach `ALPHA` at all (6 for 0.05). */
export const MIN_BLOCKS_TO_ANSWER = (() => {
  let k = 1;
  while (smallestPValue(k) > ALPHA) k += 1;
  return k;
})();

export function canAnswer(blocks: number): boolean {
  return blocks >= MIN_BLOCKS_TO_ANSWER;
}

/**
 * Pre-registered minimum: this many blocks need a usable result on both days.
 * Two thirds of the plan, and never fewer than could reach a conclusion.
 */
export function requiredBlocks(blocks: number): number {
  return Math.max(MIN_BLOCKS_TO_ANSWER, Math.ceil((blocks * 2) / 3));
}

/** One independent fair coin per block: true when the habit day comes first. */
export function drawOrders(seed: number, blocks: number): boolean[] {
  const rng = mulberry32(seed);
  return Array.from({ length: blocks }, () => rng() < 0.5);
}

/** Calendar arithmetic on a YYYY-MM-DD key, free of time zones and DST. */
export function addDays(dayKey: string, days: number): string {
  const [y, m, d] = dayKey.split('-').map(Number) as [number, number, number];
  return new Date(Date.UTC(y, m - 1, d + days)).toISOString().slice(0, 10);
}

export interface ScheduledDay {
  blockIndex: number;
  /** 0 or 1 within the block. */
  position: number;
  dayKey: string;
  arm: Arm;
}

export function buildSchedule(seed: number, blocks: number, startDay: string): ScheduledDay[] {
  return drawOrders(seed, blocks).flatMap((habitFirst, blockIndex) =>
    [0, 1].map((position) => ({
      blockIndex,
      position,
      dayKey: addDays(startDay, blockIndex * 2 + position),
      arm: ((position === 0) === habitFirst ? 'HABIT' : 'USUAL') as Arm,
    })),
  );
}

/** Tomorrow, in the person's time zone: no reading taken before the plan can be part of it. */
export function firstPlanDay(now: Date, timezone: string): string {
  return addDays(dayKeyInZone(now, timezone), 1);
}

/**
 * When a day's result can no longer change: the outcome window after the last
 * moment a meal could still be that day's. Elapsed time from local midnight,
 * not a clock time: on the night the clocks go forward 03:00 comes an hour
 * early, and would have cut off readings still inside the window.
 */
export function daySettledAt(dayKey: string, timezone: string): Date {
  const midnight = zonedDateToUtc(`${addDays(dayKey, 1)}T00:00:00`, timezone);
  return new Date(midnight.getTime() + MEAL_EPISODE_RULES.outcomeEndMin * 60_000);
}

/** The fixed plan as stored, in enough detail to be read without this code. */
export interface PlanSnapshot {
  version: typeof PLAN_VERSION;
  habitId: HabitId;
  blocks: number;
  design: string;
  outcome: string;
  analysis: string;
  alpha: number;
  requiredBlocks: number;
  worthwhileDifferenceMgdl: number;
}

export function planSnapshot(habitId: HabitId, blocks: number, mealName: string): PlanSnapshot {
  const { baselineMaxAgeMin, outcomeStartMin, outcomeEndMin, binMin, minGapBeforeMin } =
    MEAL_EPISODE_RULES;
  return {
    version: PLAN_VERSION,
    habitId,
    blocks,
    design: `${blocks} blocks of two consecutive days. In each block one day is the habit and one is usual, in an order drawn at random when the plan was fixed.`,
    outcome: `The first ${mealName} logged each day: average glucose ${outcomeStartMin}-${outcomeEndMin} minutes after eating (in ${binMin}-minute bins, up to the next meal) minus the last reading in the ${baselineMaxAgeMin} minutes before eating. A day is left out when another meal or snack was logged in the ${minGapBeforeMin} minutes before, or before the first reading afterwards. Only readings added after the plan was fixed count, and only a ${mealName} added after it can be measured. An earlier meal is used only to tell whether the first ${mealName} came too soon after it.`,
    analysis:
      'By assignment. Mean of the within-block differences, habit minus usual; exact two-sided randomization test over every possible order; interval from inverting that test.',
    alpha: ALPHA,
    requiredBlocks: requiredBlocks(blocks),
    worthwhileDifferenceMgdl: WORTHWHILE_DIFFERENCE_MGDL,
  };
}
