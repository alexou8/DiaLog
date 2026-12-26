/**
 * Development seed.
 *
 * Generates a demo account with a realistic-looking three months of records:
 * fasting/post-meal readings that respond to carbohydrate load and to evening
 * walks, occasional missed days, a couple of genuinely unusual readings, and a
 * gentle downward drift in the last few weeks. This exists so the dashboard,
 * analytics and reports can be exercised end to end — it is SYNTHETIC data and
 * carries no clinical meaning whatsoever.
 */
import { PrismaClient, type Prisma } from '@prisma/client';
import bcrypt from 'bcryptjs';
import { createHash, randomUUID } from 'node:crypto';
import { demoExperiment } from '../lib/demo/synthetic-experiment';
import {
  generateSyntheticHistory,
  SYNTHETIC_TARGET,
  SYNTHETIC_TIMEZONE,
} from '../lib/demo/synthetic-history';

const prisma = new PrismaClient();

const DEMO_EMAIL = 'demo@dialog.health';
const DEMO_PASSWORD = 'demo-account-2026';

function key(type: string, at: Date, value: number | null | undefined, extra = ''): string {
  const minute = Math.floor(at.getTime() / 60_000);
  const rounded = value == null ? '' : Math.round(value * 100) / 100;
  return createHash('sha256')
    .update([type, '', minute, rounded, extra.toLowerCase()].join('|'))
    .digest('hex')
    .slice(0, 32);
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

  const history = generateSyntheticHistory(new Date());
  const source = 'SEED' as const;

  const glucose: Prisma.GlucoseReadingCreateManyInput[] = history.glucose.map((g) => ({
    ...g,
    userId,
    source,
    dedupeKey: key('glucose', g.takenAt, g.valueMgdl),
  }));
  const meals: Prisma.MealCreateManyInput[] = history.meals.map((m) => ({
    ...m,
    userId,
    source,
    dedupeKey: key(
      'meal',
      m.takenAt,
      null,
      m.mealType === 'BREAKFAST' ? 'breakfast' : m.description,
    ),
  }));
  const exercise: Prisma.ExerciseSessionCreateManyInput[] = history.exercise.map((e) => ({
    ...e,
    userId,
    source,
    dedupeKey: key('exercise', e.takenAt, e.durationMin, e.activity),
  }));
  const sleep: Prisma.SleepSessionCreateManyInput[] = history.sleep.map((s) => ({
    ...s,
    userId,
    source,
    dedupeKey: key('sleep', s.takenAt, s.durationMin),
  }));
  const medications: Prisma.MedicationEventCreateManyInput[] = history.medications.map((m) => ({
    ...m,
    userId,
    source,
    dedupeKey: key('medication', m.takenAt, null, m.name),
  }));

  const experiment = demoExperiment({
    userId,
    timezone: SYNTHETIC_TIMEZONE,
    plan: history.experimentPlan,
    loggedDays: history.loggedDays,
    meals: history.meals,
    glucose: history.glucose,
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
              timezone: SYNTHETIC_TIMEZONE,
              condition: 'TYPE_2',
              targetLowMgdl: SYNTHETIC_TARGET.lowMgdl,
              targetHighMgdl: SYNTHETIC_TARGET.highMgdl,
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
