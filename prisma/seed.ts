/**
 * Development seed.
 *
 * Generates a demo account with a realistic-looking three months of records:
 * fasting/post-meal readings that respond to carbohydrate load and to evening
 * walks, occasional missed days, a couple of genuinely unusual readings, and a
 * gentle downward drift in the last few weeks. One finished personal
 * experiment sits in the middle of it (see seed-experiment.ts). This exists so the dashboard,
 * analytics and reports can be exercised end to end — it is SYNTHETIC data and
 * carries no clinical meaning whatsoever.
 */
import { PrismaClient, type GlucoseContext, type MealType, type Prisma } from '@prisma/client';
import bcrypt from 'bcryptjs';
import { createHash, randomUUID } from 'node:crypto';
import { demoExperiment, demoPlan, FIRST_DAY_AGO } from './seed-experiment';

const prisma = new PrismaClient();

const DEMO_EMAIL = 'demo@dialog.health';
const DEMO_PASSWORD = 'demo-account-2026';
const DAYS = 90;
const TIMEZONE = 'America/Toronto';

/** Deterministic PRNG so repeated seeds produce the same demo history. */
function mulberry32(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const random = mulberry32(20260824);
/** Separate, so these readings were added without reshuffling every other one. */
const beforeDinnerRandom = mulberry32(20261225);

/** Box–Muller, for readings that scatter like measurements rather than uniformly. */
function gaussian(mean: number, sd: number): number {
  const u = Math.max(random(), 1e-9);
  const v = Math.max(random(), 1e-9);
  return mean + sd * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function key(type: string, at: Date, value: number | null | undefined, extra = ''): string {
  const minute = Math.floor(at.getTime() / 60_000);
  const rounded = value == null ? '' : Math.round(value * 100) / 100;
  return createHash('sha256')
    .update([type, '', minute, rounded, extra.toLowerCase()].join('|'))
    .digest('hex')
    .slice(0, 32);
}

function at(dayOffset: number, hour: number, minute = 0): Date {
  const base = new Date();
  base.setUTCHours(0, 0, 0, 0);
  const date = new Date(base.getTime() - dayOffset * 86_400_000);
  // The demo timezone is UTC-4/-5; adding the offset keeps meals at meal times.
  date.setUTCHours(hour + 4, minute, 0, 0);
  return date;
}

async function main() {
  // Everything is generated in memory first and written in ONE transaction at
  // the end. The seed deletes the demo account before recreating it, and the
  // same script runs against the real public demo database (seed-demo.yml): a
  // failure part-way — an unmigrated schema, a dropped connection, a bad row —
  // must roll back to the previous demo account, not leave it deleted and not
  // recreated. The id is chosen up front so records can reference it before the
  // user row exists.
  const userId = randomUUID();
  const passwordHash = await bcrypt.hash(DEMO_PASSWORD, 10);

  const glucose: Prisma.GlucoseReadingCreateManyInput[] = [];
  const meals: Prisma.MealCreateManyInput[] = [];
  const exercise: Prisma.ExerciseSessionCreateManyInput[] = [];
  const sleep: Prisma.SleepSessionCreateManyInput[] = [];
  const medications: Prisma.MedicationEventCreateManyInput[] = [];

  const DINNERS: { description: string; carbs: number }[] = [
    { description: 'Salmon, rice and green beans', carbs: 52 },
    { description: 'Chicken stir-fry with noodles', carbs: 68 },
    { description: 'Lentil soup and bread', carbs: 45 },
    { description: 'Pasta with tomato sauce', carbs: 82 },
    { description: 'Roast chicken and potatoes', carbs: 40 },
    { description: 'Beef chili and cornbread', carbs: 61 },
  ];

  // `at` keeps the demo's local date equal to this UTC date at every hour it is
  // called with, so the plan's days and the records' days line up.
  const dayKeyOf = (day: number) => at(day, 12).toISOString().slice(0, 10);
  const plan = demoPlan(dayKeyOf(FIRST_DAY_AGO));
  const loggedDays = new Set<string>();

  for (let day = DAYS; day >= 0; day--) {
    // A few skipped days, the way real logging actually goes.
    if (random() < 0.12) continue;
    loggedDays.add(dayKeyOf(day));

    // A slow improvement over the most recent five weeks.
    const drift = day < 35 ? -(35 - day) * 0.25 : 0;
    // Drawn either way, so the rest of the history does not depend on the plan.
    const walkedByHabit = random() < (day < 35 ? 0.62 : 0.28);
    const walkedAfterDinner = plan.get(day)?.walked ?? walkedByHabit;
    const sleptWell = random() < 0.7;

    // --- Morning: fasting reading
    const fasting = gaussian(126 + drift + (sleptWell ? 0 : 6), 11);
    glucose.push({
      userId,
      takenAt: at(day, 7, 15),
      valueMgdl: Math.round(fasting),
      context: 'FASTING' as GlucoseContext,
      source: 'SEED',
      dedupeKey: key('glucose', at(day, 7, 15), Math.round(fasting)),
    });

    medications.push({
      userId,
      takenAt: at(day, 7, 30),
      name: 'Metformin',
      dose: '500 mg',
      source: 'SEED',
      dedupeKey: key('medication', at(day, 7, 30), null, 'metformin'),
    });

    // --- Breakfast and its response
    const breakfastCarbs = Math.round(gaussian(38, 9));
    meals.push({
      userId,
      takenAt: at(day, 8, 0),
      mealType: 'BREAKFAST' as MealType,
      description: random() < 0.5 ? 'Oatmeal with berries' : 'Toast, eggs and coffee',
      carbsG: breakfastCarbs,
      proteinG: Math.round(gaussian(14, 4)),
      fatG: Math.round(gaussian(11, 4)),
      source: 'SEED',
      dedupeKey: key('meal', at(day, 8, 0), null, 'breakfast'),
    });
    const postBreakfast = fasting + breakfastCarbs * 0.9 + gaussian(0, 14);
    glucose.push({
      userId,
      takenAt: at(day, 10, 0),
      valueMgdl: Math.round(postBreakfast),
      context: 'AFTER_MEAL' as GlucoseContext,
      source: 'SEED',
      dedupeKey: key('glucose', at(day, 10, 0), Math.round(postBreakfast)),
    });

    // --- Dinner and its response, which is where the walk shows up
    if (day <= FIRST_DAY_AGO) {
      // Reading before dinner became a routine with the experiment, and stayed.
      const beforeDinner = Math.round(fasting + 4 + 16 * (beforeDinnerRandom() - 0.5));
      glucose.push({
        userId,
        takenAt: at(day, 18, 15),
        valueMgdl: beforeDinner,
        context: 'BEFORE_MEAL' as GlucoseContext,
        source: 'SEED',
        dedupeKey: key('glucose', at(day, 18, 15), beforeDinner),
      });
    }
    // Drawn either way, as above. During the experiment both days of a pair have
    // the same dinner, as the app suggests.
    const drawnDinner = Math.floor(random() * DINNERS.length);
    const pair = plan.get(day)?.blockIndex;
    const dinner = DINNERS[pair === undefined ? drawnDinner : pair % DINNERS.length]!;
    meals.push({
      userId,
      takenAt: at(day, 18, 30),
      mealType: 'DINNER' as MealType,
      description: dinner.description,
      carbsG: dinner.carbs,
      proteinG: Math.round(gaussian(28, 6)),
      fatG: Math.round(gaussian(18, 5)),
      fiberG: Math.round(gaussian(6, 2)),
      source: 'SEED',
      dedupeKey: key('meal', at(day, 18, 30), null, dinner.description),
    });

    if (walkedAfterDinner) {
      const minutes = Math.round(gaussian(24, 6));
      exercise.push({
        userId,
        takenAt: at(day, 19, 15),
        endedAt: at(day, 19, 15 + minutes),
        activity: 'Walking',
        durationMin: Math.max(10, minutes),
        intensity: 'LIGHT',
        source: 'SEED',
        dedupeKey: key('exercise', at(day, 19, 15), minutes, 'walking'),
      });
    }

    const postDinner =
      fasting + dinner.carbs * 0.95 + (walkedAfterDinner ? -21 : 6) + gaussian(0, 15) + drift;
    glucose.push({
      userId,
      takenAt: at(day, 20, 30),
      valueMgdl: Math.round(postDinner),
      context: 'AFTER_MEAL' as GlucoseContext,
      source: 'SEED',
      dedupeKey: key('glucose', at(day, 20, 30), Math.round(postDinner)),
    });

    // --- Bedtime reading, most nights
    if (random() < 0.55) {
      const bedtime = gaussian(138 + drift, 13);
      glucose.push({
        userId,
        takenAt: at(day, 22, 30),
        valueMgdl: Math.round(bedtime),
        context: 'BEDTIME' as GlucoseContext,
        source: 'SEED',
        dedupeKey: key('glucose', at(day, 22, 30), Math.round(bedtime)),
      });
    }

    const sleepMinutes = Math.round(sleptWell ? gaussian(455, 30) : gaussian(340, 35));
    sleep.push({
      userId,
      takenAt: at(day + 1, 23, 15),
      endedAt: at(day, 6, 45),
      durationMin: sleepMinutes,
      quality: sleptWell ? 4 : 2,
      source: 'SEED',
      dedupeKey: key('sleep', at(day + 1, 23, 15), sleepMinutes),
    });
  }

  // Two readings that are genuinely unusual for this person, so the anomaly
  // detector has something real to find.
  for (const [day, value] of [
    [9, 268],
    [23, 61],
  ] as const) {
    glucose.push({
      userId,
      takenAt: at(day, 15, 40),
      valueMgdl: value,
      context: 'RANDOM' as GlucoseContext,
      note: value > 200 ? 'Felt off, big lunch out' : 'Skipped lunch',
      source: 'SEED',
      dedupeKey: key('glucose', at(day, 15, 40), value),
    });
  }

  const experiment = demoExperiment({
    userId,
    timezone: TIMEZONE,
    plan,
    loggedDays,
    meals,
    glucose,
  });

  await prisma.$transaction(
    async (tx) => {
      // Cascades to the demo account's own rows only; every other account is
      // untouched.
      await tx.user.deleteMany({ where: { email: DEMO_EMAIL } });
      await tx.user.create({
        data: {
          id: userId,
          email: DEMO_EMAIL,
          passwordHash,
          profile: {
            create: {
              displayName: 'Marie',
              glucoseUnit: 'MMOLL',
              locale: 'en-CA',
              timezone: TIMEZONE,
              condition: 'TYPE_2',
              targetLowMgdl: 72,
              targetHighMgdl: 180,
              goals: ['understand', 'food', 'movement'],
              onboardingCompletedAt: new Date(),
            },
          },
        },
      });
      await tx.glucoseReading.createMany({ data: glucose, skipDuplicates: true });
      await tx.meal.createMany({ data: meals, skipDuplicates: true });
      await tx.exerciseSession.createMany({ data: exercise, skipDuplicates: true });
      await tx.sleepSession.createMany({ data: sleep, skipDuplicates: true });
      await tx.medicationEvent.createMany({ data: medications, skipDuplicates: true });
      await tx.experiment.create({ data: experiment });
    },
    // several hundred rows over a possibly remote, pooled connection: well past the 5 s
    // default for an interactive transaction.
    { timeout: 60_000 },
  );

  console.log(
    `Seeded ${DEMO_EMAIL} (password: ${DEMO_PASSWORD}) with ${glucose.length} readings, ${meals.length} meals, ${exercise.length} activity sessions, ${sleep.length} nights of sleep and one finished experiment.`,
  );
  console.log('This is synthetic demonstration data. It has no clinical meaning.');
}

main()
  .catch((error) => {
    console.error(error);
    process.exit(1);
  })
  .finally(() => prisma.$disconnect());
