/**
 * The one synthetic history DiaLog ships.
 *
 * Two things read it: `prisma/seed.ts` writes it to the demo account, and the
 * public `/demo` page analyses it in memory. They share this generator so the
 * page a visitor plays with is the same data, produced the same way, as the
 * seeded product — not a second dataset arranged to look good.
 *
 * What is built in: fasting and post-meal readings that respond to
 * carbohydrate load and to evening walks, skipped days, two genuinely unusual
 * readings, a gentle downward drift over the last five weeks, and one finished
 * personal experiment (see synthetic-experiment.ts). What is not:
 * any knowledge of the evidence thresholds. The grades that come out are
 * whatever `runAnalytics` says, including the unflattering ones.
 *
 * It is SYNTHETIC and carries no clinical meaning whatsoever.
 *
 * The order of the `random()` calls is the dataset: reordering them, or adding
 * one in the middle, silently changes every record after it.
 */
import type { GlucoseContext, Intensity, MealType } from '@prisma/client';
import { mulberry32 } from '@/lib/analytics/ml/cluster';
import { demoPlan, FIRST_DAY_AGO, type DemoPlanDay } from './synthetic-experiment';

export const SYNTHETIC_DAYS = 90;
export const SYNTHETIC_TIMEZONE = 'America/Toronto';
export const SYNTHETIC_TARGET = { lowMgdl: 72, highMgdl: 180 } as const;
const SEED = 20260824;
/** Its own stream, so readings before dinner were added without moving any other record. */
const BEFORE_DINNER_SEED = 20261225;

export interface SyntheticHistory {
  glucose: { takenAt: Date; valueMgdl: number; context: GlucoseContext; note?: string }[];
  meals: {
    takenAt: Date;
    mealType: MealType;
    description: string;
    carbsG: number;
    proteinG: number;
    fatG: number;
    fiberG?: number;
  }[];
  exercise: {
    takenAt: Date;
    endedAt: Date;
    activity: string;
    durationMin: number;
    intensity: Intensity;
  }[];
  sleep: { takenAt: Date; endedAt: Date; durationMin: number; quality: number }[];
  medications: { takenAt: Date; name: string; dose: string }[];
  /** The personal experiment running through the middle of it, by days ago. */
  experimentPlan: ReadonlyMap<number, DemoPlanDay>;
  /** Local days with any records at all. */
  loggedDays: ReadonlySet<string>;
}

/**
 * Generate the history ending on the UTC calendar day of `today`. Everything
 * except the dates is fixed, so two calls differ only in where they sit in
 * time.
 */
export function generateSyntheticHistory(today: Date, days = SYNTHETIC_DAYS): SyntheticHistory {
  const random = mulberry32(SEED);
  const beforeDinnerRandom = mulberry32(BEFORE_DINNER_SEED);

  /** Box–Muller, for readings that scatter like measurements rather than uniformly. */
  function gaussian(mean: number, sd: number): number {
    const u = Math.max(random(), 1e-9);
    const v = Math.max(random(), 1e-9);
    return mean + sd * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  function at(dayOffset: number, hour: number, minute = 0): Date {
    const base = new Date(today);
    base.setUTCHours(0, 0, 0, 0);
    const date = new Date(base.getTime() - dayOffset * 86_400_000);
    // The demo timezone is UTC-4/-5; adding the offset keeps meals at meal times.
    date.setUTCHours(hour + 4, minute, 0, 0);
    return date;
  }

  const glucose: SyntheticHistory['glucose'] = [];
  const meals: SyntheticHistory['meals'] = [];
  const exercise: SyntheticHistory['exercise'] = [];
  const sleep: SyntheticHistory['sleep'] = [];
  const medications: SyntheticHistory['medications'] = [];

  const DINNERS: { description: string; carbs: number }[] = [
    { description: 'Salmon, rice and green beans', carbs: 52 },
    { description: 'Chicken stir-fry with noodles', carbs: 68 },
    { description: 'Lentil soup and bread', carbs: 45 },
    { description: 'Pasta with tomato sauce', carbs: 82 },
    { description: 'Roast chicken and potatoes', carbs: 40 },
    { description: 'Beef chili and cornbread', carbs: 61 },
  ];

  // `at` keeps the local date equal to this UTC date at every hour it is called
  // with, so the plan's days and the records' days line up.
  const dayKeyOf = (day: number) => at(day, 12).toISOString().slice(0, 10);
  const experimentPlan = demoPlan(dayKeyOf(FIRST_DAY_AGO));
  const loggedDays = new Set<string>();

  for (let day = days; day >= 0; day--) {
    // A few skipped days, the way real logging actually goes.
    if (random() < 0.12) continue;
    loggedDays.add(dayKeyOf(day));

    // A slow improvement over the most recent five weeks.
    const drift = day < 35 ? -(35 - day) * 0.25 : 0;
    // Drawn either way, so the rest of the history does not depend on the plan.
    const walkedByHabit = random() < (day < 35 ? 0.62 : 0.28);
    const walkedAfterDinner = experimentPlan.get(day)?.walked ?? walkedByHabit;
    const sleptWell = random() < 0.7;

    // --- Morning: fasting reading
    const fasting = gaussian(126 + drift + (sleptWell ? 0 : 6), 11);
    glucose.push({
      takenAt: at(day, 7, 15),
      valueMgdl: Math.round(fasting),
      context: 'FASTING',
    });

    medications.push({
      takenAt: at(day, 7, 30),
      name: 'Metformin',
      dose: '500 mg',
    });

    // --- Breakfast and its response
    const breakfastCarbs = Math.round(gaussian(38, 9));
    meals.push({
      takenAt: at(day, 8, 0),
      mealType: 'BREAKFAST',
      description: random() < 0.5 ? 'Oatmeal with berries' : 'Toast, eggs and coffee',
      carbsG: breakfastCarbs,
      proteinG: Math.round(gaussian(14, 4)),
      fatG: Math.round(gaussian(11, 4)),
    });
    const postBreakfast = fasting + breakfastCarbs * 0.9 + gaussian(0, 14);
    glucose.push({
      takenAt: at(day, 10, 0),
      valueMgdl: Math.round(postBreakfast),
      context: 'AFTER_MEAL',
    });

    // --- Dinner and its response, which is where the walk shows up
    if (day <= FIRST_DAY_AGO) {
      // Reading before dinner became a routine with the experiment, and stayed.
      glucose.push({
        takenAt: at(day, 18, 15),
        valueMgdl: Math.round(fasting + 4 + 16 * (beforeDinnerRandom() - 0.5)),
        context: 'BEFORE_MEAL',
      });
    }
    // Drawn either way, as above. During the experiment both days of a pair have
    // the same dinner, as the app suggests.
    const drawnDinner = Math.floor(random() * DINNERS.length);
    const pair = experimentPlan.get(day)?.blockIndex;
    const dinner = DINNERS[pair === undefined ? drawnDinner : pair % DINNERS.length]!;
    meals.push({
      takenAt: at(day, 18, 30),
      mealType: 'DINNER',
      description: dinner.description,
      carbsG: dinner.carbs,
      proteinG: Math.round(gaussian(28, 6)),
      fatG: Math.round(gaussian(18, 5)),
      fiberG: Math.round(gaussian(6, 2)),
    });

    // Drawn exactly when it always was, to keep every later draw in place.
    const drawnMinutes = walkedByHabit ? gaussian(24, 6) : 24;
    if (walkedAfterDinner) {
      const minutes = Math.round(drawnMinutes);
      exercise.push({
        takenAt: at(day, 19, 15),
        endedAt: at(day, 19, 15 + minutes),
        activity: 'Walking',
        durationMin: Math.max(10, minutes),
        intensity: 'LIGHT',
      });
    }

    const postDinner =
      fasting + dinner.carbs * 0.95 + (walkedAfterDinner ? -21 : 6) + gaussian(0, 15) + drift;
    glucose.push({
      takenAt: at(day, 20, 30),
      valueMgdl: Math.round(postDinner),
      context: 'AFTER_MEAL',
    });

    // --- Bedtime reading, most nights
    if (random() < 0.55) {
      const bedtime = gaussian(138 + drift, 13);
      glucose.push({
        takenAt: at(day, 22, 30),
        valueMgdl: Math.round(bedtime),
        context: 'BEDTIME',
      });
    }

    const sleepMinutes = Math.round(sleptWell ? gaussian(455, 30) : gaussian(340, 35));
    sleep.push({
      takenAt: at(day + 1, 23, 15),
      endedAt: at(day, 6, 45),
      durationMin: sleepMinutes,
      quality: sleptWell ? 4 : 2,
    });
  }

  // Two readings that are genuinely unusual for this person, so the anomaly
  // detector has something real to find.
  for (const [day, value] of [
    [9, 268],
    [23, 61],
  ] as const) {
    glucose.push({
      takenAt: at(day, 15, 40),
      valueMgdl: value,
      context: 'RANDOM',
      note: value > 200 ? 'Felt off, big lunch out' : 'Skipped lunch',
    });
  }

  return { glucose, meals, exercise, sleep, medications, experimentPlan, loggedDays };
}
