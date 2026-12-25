/**
 * A finished personal experiment for the demo account. SYNTHETIC, like the
 * rest of the seed: the invented walk effect in seed.ts is what it measures.
 *
 * The plan, the per-day results and the verdict come from the same modules the
 * app uses, run over the seeded records. Nothing here writes a result by hand,
 * so the demo shows whatever the analysis makes of the synthetic days,
 * including the ones the seed left unlogged.
 */
import type { GlucoseContext, MealType, Prisma } from '@prisma/client';
import { mulberry32 } from '@/lib/analytics/ml/cluster';
import { analyzeExperiment } from '@/lib/experiments/analysis';
import { addDays, buildSchedule, daySettledAt, planSnapshot } from '@/lib/experiments/design';
import { HABITS } from '@/lib/experiments/habits';
import { dayResults, type PlannedDay } from '@/lib/experiments/outcomes';

const HABIT = HABITS['walk-after-dinner'];
const BLOCKS = 10;
const DRAW_SEED = 2026;
/** Days ago the first planned day falls; the last is 17 days ago. */
export const FIRST_DAY_AGO = 36;

export interface DemoPlanDay extends PlannedDay {
  /** Whether the demo person actually walked, which is not always the plan. */
  walked: boolean;
}

/** The planned days keyed by how many days ago they were. */
export function demoPlan(firstDayKey: string): Map<number, DemoPlanDay> {
  // Its own stream, so adding the experiment left the rest of the seeded
  // history exactly as it was.
  const random = mulberry32(DRAW_SEED);
  return new Map(
    buildSchedule(DRAW_SEED, BLOCKS, firstDayKey).map((day, index) => {
      const walked = day.arm === 'HABIT' ? random() < 0.9 : random() < 0.05;
      const asPlanned = walked === (day.arm === 'HABIT');
      return [
        FIRST_DAY_AGO - index,
        { ...day, walked, adherence: asPlanned ? 'FOLLOWED' : 'NOT_FOLLOWED' },
      ];
    }),
  );
}

export function demoExperiment(args: {
  userId: string;
  timezone: string;
  plan: ReadonlyMap<number, DemoPlanDay>;
  /** Days with any records at all; the others get no answer either. */
  loggedDays: ReadonlySet<string>;
  meals: readonly Prisma.MealCreateManyInput[];
  glucose: readonly Prisma.GlucoseReadingCreateManyInput[];
}): Prisma.ExperimentUncheckedCreateInput {
  const days: PlannedDay[] = [...args.plan.values()].map(({ walked: _walked, ...day }) => ({
    ...day,
    adherence: args.loggedDays.has(day.dayKey) ? day.adherence : null,
  }));
  const startDay = days[0]!.dayKey;
  const endDay = days[days.length - 1]!.dayKey;
  // Opened the morning after the last day had settled.
  const endedAt = new Date(daySettledAt(endDay, args.timezone).getTime() + 6 * 60 * 60_000);
  const plan = planSnapshot(HABIT.id, BLOCKS, HABIT.mealName);
  const results = dayResults({
    days,
    mealType: HABIT.mealType,
    timezone: args.timezone,
    now: endedAt,
    meals: args.meals.map((m, i) => ({
      id: `meal-${i}`,
      takenAt: m.takenAt as Date,
      mealType: m.mealType as MealType,
      carbsG: m.carbsG ?? null,
      description: m.description,
    })),
    glucose: args.glucose.map((g, i) => ({
      id: `glucose-${i}`,
      takenAt: g.takenAt as Date,
      valueMgdl: g.valueMgdl,
      context: g.context as GlucoseContext,
    })),
  });
  const result = {
    days: results,
    analysis: analyzeExperiment(results, plan, { endedEarly: false }),
  };
  return {
    userId: args.userId,
    habitId: HABIT.id,
    blocks: BLOCKS,
    seed: DRAW_SEED,
    startDay,
    endDay,
    timezone: args.timezone,
    mealType: HABIT.mealType,
    plan: { ...plan },
    status: 'COMPLETED',
    // The evening before the first day, as the app itself would have it.
    createdAt: new Date(
      daySettledAt(addDays(startDay, -2), args.timezone).getTime() + 17 * 3_600_000,
    ),
    endedAt,
    result: result as unknown as Prisma.InputJsonObject,
    days: { create: days },
  };
}
