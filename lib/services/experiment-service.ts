/**
 * Personal experiments: storage and lifecycle.
 *
 * Every function takes the owner's id and puts it in the query, so an id from
 * another account simply does not match. The statistics live in
 * lib/experiments/ and never touch the database.
 *
 * Lifecycle: ACTIVE -> COMPLETED (after the last planned day) or ENDED_EARLY.
 * The change is one-way, and the result is computed and stored in that same
 * step. Until then nothing computes one, so there is nothing to peek at;
 * afterwards the stored result is what is shown, so adding or removing a
 * reading later cannot nudge a conclusion over the line.
 */
import { randomInt } from 'node:crypto';
import { Prisma } from '@prisma/client';
import { z } from 'zod';
import { prisma } from '@/lib/db/prisma';
import { experimentRecords, glucoseInWindow, mealsInWindow } from '@/lib/db/health-records';
import { buildMealEpisodes } from '@/lib/analytics/meal-episodes';
import type { WithheldAnalyses } from '@/lib/analytics/types';
import { dayKeyInZone, daysAgo, zonedDateToUtc } from '@/lib/domain/time';
import {
  analyzeExperiment,
  type Adherence,
  type DayResult,
  type ExperimentAnalysis,
} from '@/lib/experiments/analysis';
import {
  addDays,
  ARMS,
  buildSchedule,
  daySettledAt,
  firstPlanDay,
  PLAN_VERSION,
  planSnapshot,
  type BlockCount,
  type PlanSnapshot,
} from '@/lib/experiments/design';
import { HABIT_IDS, HABITS, isHabitId, type Habit, type HabitId } from '@/lib/experiments/habits';
import { dayResults, type PlannedDay } from '@/lib/experiments/outcomes';

const planSchema = z.object({
  version: z.literal(PLAN_VERSION),
  habitId: z.enum(HABIT_IDS),
  blocks: z.number(),
  design: z.string(),
  outcome: z.string(),
  analysis: z.string(),
  alpha: z.number(),
  requiredBlocks: z.number(),
  worthwhileDifferenceMgdl: z.number(),
}) satisfies z.ZodType<PlanSnapshot>;

const nullableNumber = z.number().nullable();

/** The stored result. Parsed on the way out: a JSON column is not typed by the database. */
const storedResultSchema = z.object({
  days: z.array(
    z.object({
      dayKey: z.string(),
      blockIndex: z.number(),
      position: z.number(),
      arm: z.enum(ARMS),
      adherence: z.enum(['FOLLOWED', 'NOT_FOLLOWED']).nullable(),
      changeMgdl: nullableNumber,
      status: z.enum([
        'usable',
        'no-meal',
        'no-reading-before',
        'no-reading-after',
        'recent-earlier-meal',
        'next-meal-too-soon',
        'pending',
        'not-reached',
      ]),
    }),
  ),
  analysis: z.object({
    plannedBlocks: z.number(),
    requiredBlocks: z.number(),
    completeBlocks: z.number(),
    habitMeanMgdl: nullableNumber,
    usualMeanMgdl: nullableNumber,
    differenceMgdl: nullableNumber,
    pValue: nullableNumber,
    assignments: nullableNumber,
    interval: z.object({ low: z.number(), high: z.number() }).nullable(),
    verdict: z.enum(['supported', 'not-supported', 'inconclusive']),
    reason: z.enum([
      'smaller-rise',
      'larger-rise',
      'no-worthwhile-drop',
      'interval-too-wide',
      'too-few-blocks',
      'ended-early',
    ]),
    endedEarly: z.boolean(),
  }),
});

export interface StoredResult {
  days: DayResult[];
  analysis: ExperimentAnalysis;
}

export interface ExperimentView {
  id: string;
  habit: Habit;
  blocks: number;
  startDay: string;
  endDay: string;
  timezone: string;
  status: 'ACTIVE' | 'COMPLETED' | 'ENDED_EARLY';
  createdAt: Date;
  endedAt: Date | null;
  plan: PlanSnapshot;
  days: PlannedDay[];
  /** Null while active. */
  result: StoredResult | null;
  /** The moment the last day's readings are settled and the result may be shown. */
  readyAt: Date;
}

const withDays = {
  days: { orderBy: [{ blockIndex: 'asc' }, { position: 'asc' }] },
} satisfies Prisma.ExperimentInclude;

type ExperimentRow = Prisma.ExperimentGetPayload<{ include: typeof withDays }>;

function toView(row: ExperimentRow): ExperimentView {
  if (!isHabitId(row.habitId)) throw new Error('Unknown experiment habit.');
  return {
    id: row.id,
    habit: HABITS[row.habitId],
    blocks: row.blocks,
    startDay: row.startDay,
    endDay: row.endDay,
    timezone: row.timezone,
    status: row.status,
    createdAt: row.createdAt,
    endedAt: row.endedAt,
    plan: planSchema.parse(row.plan),
    days: row.days.map((d) => ({
      blockIndex: d.blockIndex,
      position: d.position,
      dayKey: d.dayKey,
      arm: d.arm,
      adherence: d.adherence,
    })),
    result: row.result === null ? null : storedResultSchema.parse(row.result),
    readyAt: daySettledAt(row.endDay, row.timezone),
  };
}

export async function listExperiments(userId: string): Promise<ExperimentView[]> {
  const rows = await prisma.experiment.findMany({
    where: { userId },
    orderBy: { createdAt: 'desc' },
    take: 50,
    include: withDays,
  });
  return rows.map(toView);
}

export async function getExperiment(
  userId: string,
  id: string,
  db: Prisma.TransactionClient = prisma,
): Promise<ExperimentView | null> {
  const row = await db.experiment.findFirst({ where: { id, userId }, include: withDays });
  return row ? toView(row) : null;
}

/** The one running experiment, if any (`activeKey` allows a single one). */
export async function activeExperiment(userId: string): Promise<ExperimentView | null> {
  const row = await prisma.experiment.findFirst({
    where: { userId, status: 'ACTIVE' },
    include: withDays,
  });
  return row ? toView(row) : null;
}

export type CreateResult = { ok: true; id: string } | { ok: false; reason: 'already-active' };

/**
 * Fix a plan. The whole schedule is drawn and written before the first day,
 * which is always tomorrow, so no reading that already exists can be in it.
 */
export async function createExperiment(
  userId: string,
  input: { habitId: HabitId; blocks: BlockCount; timezone: string },
  now = new Date(),
  // Injectable so tests can fix the draw; the app always uses the system's
  // cryptographic source.
  seed = randomInt(2 ** 31 - 1),
): Promise<CreateResult> {
  const habit = HABITS[input.habitId];
  const startDay = firstPlanDay(now, input.timezone);
  const days = buildSchedule(seed, input.blocks, startDay);
  try {
    const row = await prisma.experiment.create({
      data: {
        userId,
        habitId: habit.id,
        blocks: input.blocks,
        seed,
        startDay,
        endDay: days[days.length - 1]!.dayKey,
        timezone: input.timezone,
        mealType: habit.mealType,
        plan: { ...planSnapshot(habit.id, input.blocks, habit.mealName) },
        activeKey: userId,
        // The same instant the draw was made, which decides what may count.
        createdAt: now,
        days: { create: days },
      },
      select: { id: true },
    });
    return { ok: true, id: row.id };
  } catch (error) {
    // `activeKey` is unique: another experiment is still running.
    if (error instanceof Prisma.PrismaClientKnownRequestError && error.code === 'P2002') {
      return { ok: false, reason: 'already-active' };
    }
    throw error;
  }
}

export type AdherenceResult = 'saved' | 'not-found' | 'future-day';

/** Record whether a day went to plan. Only while active, and never for a day that has not come. */
export async function recordAdherence(
  userId: string,
  input: { experimentId: string; dayKey: string; adherence: Adherence },
  now = new Date(),
): Promise<AdherenceResult> {
  return prisma.$transaction(async (tx) => {
    // Writing the experiment row, though nothing on it changes, is what makes
    // this safe next to a finalisation. If one is under way it either waits
    // here and then finds the experiment closed, or is made to start again and
    // sees this answer. An answer reported as saved is always in the result.
    const open = await tx.experiment.updateMany({
      where: { id: input.experimentId, userId, status: 'ACTIVE' },
      data: { status: 'ACTIVE' },
    });
    if (open.count === 0) return 'not-found';
    const { timezone } = await tx.experiment.findFirstOrThrow({
      where: { id: input.experimentId, userId },
      select: { timezone: true },
    });
    if (input.dayKey > dayKeyInZone(now, timezone)) return 'future-day';
    const { count } = await tx.experimentDay.updateMany({
      where: {
        dayKey: input.dayKey,
        experimentId: input.experimentId,
        experiment: { userId, status: 'ACTIVE' },
      },
      data: { adherence: input.adherence },
    });
    return count === 1 ? 'saved' : 'not-found';
  });
}

/**
 * Which days have been measured so far. Statuses only: the measured change is
 * stripped here rather than in the page, so no caller can show a running score.
 */
export async function dayStatuses(
  userId: string,
  view: ExperimentView,
  now = new Date(),
): Promise<Omit<DayResult, 'changeMgdl'>[]> {
  const days = await computeDays(prisma, userId, view, now, null);
  return days.map(({ changeMgdl: _hidden, ...rest }) => rest);
}

async function computeDays(
  db: Prisma.TransactionClient,
  userId: string,
  view: ExperimentView,
  now: Date,
  endedAt: Date | null,
): Promise<DayResult[]> {
  // A day either side: the meal before the first day's, and the readings that
  // run past midnight on the last.
  const window = {
    userId,
    from: zonedDateToUtc(`${addDays(view.startDay, -1)}T00:00:00`, view.timezone),
    to: zonedDateToUtc(`${addDays(view.endDay, 2)}T00:00:00`, view.timezone),
  };
  const { meals, glucose } = await experimentRecords(db, window, {
    fixedAt: view.createdAt,
    firstDayAt: zonedDateToUtc(`${view.startDay}T00:00:00`, view.timezone),
  });
  return dayResults({
    days: view.days,
    mealType: view.habit.mealType,
    timezone: view.timezone,
    meals,
    glucose,
    now,
    endedAt,
  });
}

export type FinishResult = 'finished' | 'not-found' | 'not-ready';

/** Each retry means someone else's write got in between; more than this is not normal use. */
const FINISH_ATTEMPTS = 5;

/**
 * Stop the experiment and store its result, once.
 *
 * `completed` is refused until the last day has settled. Ending early is
 * always allowed: someone who wants to stop must be able to.
 *
 * The plan, the answers, the meals and the readings are read, and the result
 * written, in one repeatable-read transaction. The result is permanent, so it
 * must describe the record as it was at a single moment, never the meals from
 * before an import with the readings from after it. If an answer was saved in
 * the meantime Postgres refuses the write, and the whole step runs again.
 */
export async function finishExperiment(
  userId: string,
  id: string,
  how: 'completed' | 'ended-early',
  now = new Date(),
): Promise<FinishResult> {
  for (let attempt = 1; ; attempt++) {
    try {
      return await prisma.$transaction((tx) => finishOnce(tx, userId, id, how, now), {
        isolationLevel: Prisma.TransactionIsolationLevel.RepeatableRead,
        timeout: 15_000,
      });
    } catch (error) {
      const conflict =
        error instanceof Prisma.PrismaClientKnownRequestError && error.code === 'P2034';
      if (!conflict || attempt === FINISH_ATTEMPTS) throw error;
      // A moment for the other write to finish, longer each time.
      await new Promise((resolve) => setTimeout(resolve, attempt * 30));
    }
  }
}

async function finishOnce(
  tx: Prisma.TransactionClient,
  userId: string,
  id: string,
  how: 'completed' | 'ended-early',
  now: Date,
): Promise<FinishResult> {
  const view = await getExperiment(userId, id, tx);
  if (!view || view.status !== 'ACTIVE') return 'not-found';
  const ready = now >= view.readyAt;
  if (how === 'completed' && !ready) return 'not-ready';
  // Pressing "end early" on a page left open past the last day ends nothing
  // early: every planned day happened.
  const endedEarly = !ready;

  const days = await computeDays(tx, userId, view, now, endedEarly ? now : null);
  const result: StoredResult = {
    days,
    analysis: analyzeExperiment(days, view.plan, { endedEarly }),
  };
  const { count } = await tx.experiment.updateMany({
    where: { id, userId, status: 'ACTIVE' },
    data: {
      status: endedEarly ? 'ENDED_EARLY' : 'COMPLETED',
      activeKey: null,
      endedAt: now,
      result: result as unknown as Prisma.InputJsonObject,
    },
  });
  return count === 1 ? 'finished' : 'not-found';
}

export async function deleteExperiment(userId: string, id: string): Promise<boolean> {
  const { count } = await prisma.experiment.deleteMany({ where: { id, userId } });
  return count > 0;
}

/** Analyses to hold back while an experiment runs, or undefined when none is. */
export async function withheldForExperiment(userId: string): Promise<WithheldAnalyses | undefined> {
  const active = await prisma.experiment.findFirst({
    where: { userId, status: 'ACTIVE' },
    select: { habitId: true },
  });
  if (!active || !isHabitId(active.habitId)) return undefined;
  const { withholds, title } = HABITS[active.habitId];
  if (withholds.findingKinds.length === 0 && withholds.factors.length === 0) return undefined;
  return {
    ...withholds,
    reason: `Held back while your experiment "${title}" is running, so it cannot show you the result early.`,
  };
}

export interface Readiness {
  mealsLogged: number;
  mealsMeasured: number;
}

/**
 * How many of the last 30 days would have counted, per meal. Someone who
 * rarely takes a reading before dinner finds that out here rather than after
 * three weeks.
 */
export async function experimentReadiness(
  userId: string,
  timezone: string,
  now = new Date(),
): Promise<Record<HabitId, Readiness>> {
  const window = { userId, from: daysAgo(30, now), to: now };
  const [meals, glucose] = await Promise.all([mealsInWindow(window), glucoseInWindow(window)]);
  const episodes = buildMealEpisodes(meals, glucose);
  const out = {} as Record<HabitId, Readiness>;
  for (const id of HABIT_IDS) {
    const seen = new Set<string>();
    const readiness: Readiness = { mealsLogged: 0, mealsMeasured: 0 };
    for (const episode of episodes) {
      if (episode.mealType !== HABITS[id].mealType) continue;
      const day = dayKeyInZone(episode.startedAt, timezone);
      if (seen.has(day)) continue;
      seen.add(day);
      readiness.mealsLogged += 1;
      if (episode.changeMgdl !== null) readiness.mealsMeasured += 1;
    }
    out[id] = readiness;
  }
  return out;
}
