/**
 * Personal experiments against a real database: ownership, the one-way
 * lifecycle, no peeking, and erasure. The server actions are called for real,
 * with only Next's request-scoped APIs stood in for.
 */
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';

const jar = vi.hoisted(() => ({ session: undefined as string | undefined }));
vi.mock('next/headers', () => ({
  cookies: async () => ({
    get: (name: string) =>
      name === 'dialog_session' && jar.session ? { name, value: jar.session } : undefined,
    set: () => undefined,
    delete: () => undefined,
  }),
  headers: async () => new Headers(),
}));
vi.mock('next/cache', () => ({ revalidatePath: () => undefined }));
vi.mock('next/navigation', () => ({
  redirect: (url: string) => {
    throw new Error(`REDIRECT ${url}`);
  },
}));

import {
  completeExperimentAction,
  createExperimentAction,
  deleteExperimentAction,
  endExperimentEarlyAction,
  recordAdherenceAction,
} from '@/lib/actions/experiments';
import { signSession } from '@/lib/auth/session';
import { deleteAllHealthData } from '@/lib/db/health-records';
import { dayKeyInZone, zonedDateToUtc } from '@/lib/domain/time';
import { addDays, PLAN_VERSION } from '@/lib/experiments/design';
import { analyzeUser } from '@/lib/services/analytics-service';
import {
  createExperiment,
  dayStatuses,
  deleteExperiment,
  finishExperiment,
  getExperiment,
  listExperiments,
  recordAdherence,
} from '@/lib/services/experiment-service';
import { buildJsonExport } from '@/lib/services/export-service';
import { createTestUser, deleteTestUser, prisma, type SeededUser } from './test-helpers';

const TZ = 'America/Toronto';
const MIN = 60_000;
/** 20:00 on 1 March in Toronto, so day 1 is 2 March. */
const CREATED = new Date('2026-03-02T01:00:00Z');
const AFTER = new Date('2026-04-15T12:00:00Z');

let owner: SeededUser;
let stranger: SeededUser;

beforeAll(async () => {
  owner = await createTestUser('experiment-owner');
  stranger = await createTestUser('experiment-stranger');
});
afterAll(async () => {
  await deleteTestUser(owner.user.id);
  await deleteTestUser(stranger.user.id);
});

async function start(userId: string, blocks: 4 | 6 | 8 = 8, seed = 12345) {
  const created = await createExperiment(
    userId,
    { habitId: 'walk-after-dinner', blocks, timezone: TZ },
    CREATED,
    seed,
  );
  if (!created.ok) throw new Error(created.reason);
  return (await getExperiment(userId, created.id))!;
}

/** Dinner with a reading before and after on each planned day; walk days rise 25 less. */
async function logDinners(userId: string, view: Awaited<ReturnType<typeof start>>, skip = 0) {
  for (const [i, day] of view.days.slice(skip).entries()) {
    const at = zonedDateToUtc(`${day.dayKey}T18:30:00`, TZ).getTime();
    await prisma.meal.create({
      data: {
        userId,
        takenAt: new Date(at),
        mealType: 'DINNER',
        description: 'Dinner',
        dedupeKey: `x-dinner-${view.id}-${day.dayKey}`,
      },
    });
    const rise = (day.arm === 'HABIT' ? 35 : 60) + (i % 3);
    await prisma.glucoseReading.createMany({
      data: [
        [at - 10 * MIN, 110],
        [at + 90 * MIN, 110 + rise],
      ].map(([t, valueMgdl]) => ({
        userId,
        takenAt: new Date(t!),
        valueMgdl: valueMgdl!,
        dedupeKey: `x-${view.id}-${t}`,
      })),
    });
  }
}

const signIn = async ({ user }: SeededUser) => {
  jar.session = await signSession({ userId: user.id, tokenVersion: user.tokenVersion });
};
const form = (values: Record<string, string>) => {
  const data = new FormData();
  for (const [key, value] of Object.entries(values)) data.set(key, value);
  return data;
};

describe('lifecycle', () => {
  it('fixes the whole plan on creation, starting tomorrow in the person’s zone', async () => {
    const view = await start(owner.user.id);
    expect(view).toMatchObject({
      status: 'ACTIVE',
      startDay: '2026-03-02',
      endDay: '2026-03-17',
      timezone: TZ,
      result: null,
    });
    expect(view.days).toHaveLength(16);
    expect(view.plan).toMatchObject({ requiredBlocks: 6, alpha: 0.05, blocks: 8 });
    await deleteExperiment(owner.user.id, view.id);
  });

  it('refuses a second running experiment, including two requests at once', async () => {
    const attempts = await Promise.all(
      [1, 2, 3].map((seed) =>
        createExperiment(
          owner.user.id,
          { habitId: 'carbs-last-dinner', blocks: 6, timezone: TZ },
          CREATED,
          seed,
        ),
      ),
    );
    expect(attempts.filter((a) => a.ok)).toHaveLength(1);
    expect(await prisma.experiment.count({ where: { userId: owner.user.id } })).toBe(1);
    // Another person's running experiment is no obstacle.
    const theirs = await start(stranger.user.id);
    await deleteExperiment(stranger.user.id, theirs.id);
    await prisma.experiment.deleteMany({ where: { userId: owner.user.id } });
  });

  it('shows no estimate while running, then stores one result that later edits cannot move', async () => {
    const view = await start(owner.user.id);
    await logDinners(owner.user.id, view);

    const midway = new Date('2026-03-10T12:00:00Z');
    const statuses = await dayStatuses(owner.user.id, view, midway);
    expect(statuses.filter((d) => d.status === 'usable')).toHaveLength(8);
    for (const day of statuses) expect(day).not.toHaveProperty('changeMgdl');
    expect(await finishExperiment(owner.user.id, view.id, 'completed', midway)).toBe('not-ready');
    expect((await getExperiment(owner.user.id, view.id))!.result).toBeNull();

    expect(await finishExperiment(owner.user.id, view.id, 'completed', AFTER)).toBe('finished');
    const done = (await getExperiment(owner.user.id, view.id))!;
    expect(done.status).toBe('COMPLETED');
    expect(done.result!.analysis).toMatchObject({
      verdict: 'supported',
      completeBlocks: 8,
      assignments: 256,
      pValue: 2 / 256,
    });

    await prisma.glucoseReading.deleteMany({ where: { userId: owner.user.id } });
    expect(await finishExperiment(owner.user.id, view.id, 'completed', AFTER)).toBe('not-found');
    expect((await getExperiment(owner.user.id, view.id))!.result).toEqual(done.result);
    // Finishing frees the slot for the next one.
    const next = await start(owner.user.id, 6);
    await deleteAllHealthData(owner.user.id);
    expect(await getExperiment(owner.user.id, next.id)).toBeNull();
  });

  it('labels an early end, keeps unreached days, and draws no conclusion', async () => {
    const view = await start(owner.user.id);
    await logDinners(owner.user.id, view);
    const now = new Date('2026-03-15T12:00:00Z'); // 13 of 16 days settled
    expect(await finishExperiment(owner.user.id, view.id, 'ended-early', now)).toBe('finished');
    const { status, result } = (await getExperiment(owner.user.id, view.id))!;
    expect(status).toBe('ENDED_EARLY');
    expect(result!.analysis).toMatchObject({
      verdict: 'inconclusive',
      reason: 'ended-early',
      completeBlocks: 6,
    });
    expect(result!.days).toHaveLength(16);
    expect(result!.days.filter((d) => d.status === 'not-reached')).toHaveLength(3);
    await deleteAllHealthData(owner.user.id);
  });

  it('reports missing days instead of dropping them', async () => {
    const view = await start(owner.user.id);
    await logDinners(owner.user.id, view, 5);
    await finishExperiment(owner.user.id, view.id, 'completed', AFTER);
    const { result } = (await getExperiment(owner.user.id, view.id))!;
    expect(result!.days.filter((d) => d.status === 'no-meal')).toHaveLength(5);
    expect(result!.analysis).toMatchObject({ completeBlocks: 5, reason: 'too-few-blocks' });
    await deleteAllHealthData(owner.user.id);
  });

  it('records adherence only for days that have come, and only while running', async () => {
    const view = await start(owner.user.id);
    const now = new Date('2026-03-03T23:00:00Z');
    const mark = (dayKey: string) =>
      recordAdherence(
        owner.user.id,
        { experimentId: view.id, dayKey, adherence: 'NOT_FOLLOWED' },
        now,
      );
    expect(await mark('2026-03-03')).toBe('saved');
    expect(await mark('2026-03-04')).toBe('future-day');
    expect(await mark('2026-03-01')).toBe('not-found');
    await finishExperiment(owner.user.id, view.id, 'completed', AFTER);
    expect(await mark('2026-03-03')).toBe('not-found');
    const { result } = (await getExperiment(owner.user.id, view.id))!;
    expect(result!.days[1]!.adherence).toBe('NOT_FOLLOWED');
    await deleteAllHealthData(owner.user.id);
  });
});

describe('integrity of the result', () => {
  // Also when an assertion fails, so one failure does not become nine.
  afterEach(() => deleteAllHealthData(owner.user.id));

  it('leaves out meals and readings that already existed when the order was drawn', async () => {
    // Imports accept times up to 24 hours ahead, so tomorrow's dinner can be in
    // the record before the plan is. Those numbers were known at the draw.
    const now = new Date();
    const firstDay = addDays(dayKeyInZone(now, TZ), 1);
    const dinner = zonedDateToUtc(`${firstDay}T18:30:00`, TZ).getTime();
    const early = { userId: owner.user.id, createdAt: new Date(now.getTime() - 60_000) };
    const meal = { mealType: 'DINNER' as const, description: 'Dinner' };
    await prisma.meal.create({
      data: { ...early, ...meal, takenAt: new Date(dinner), dedupeKey: 'pre-dinner' },
    });
    await prisma.glucoseReading.createMany({
      data: [
        [dinner - 10 * MIN, 110],
        [dinner + 90 * MIN, 300],
      ].map(([t, valueMgdl]) => ({
        ...early,
        takenAt: new Date(t!),
        valueMgdl: valueMgdl!,
        dedupeKey: `pre-${t}`,
      })),
    });
    const created = await createExperiment(
      owner.user.id,
      { habitId: 'walk-after-dinner', blocks: 4, timezone: TZ },
      now,
      1,
    );
    if (!created.ok) throw new Error(created.reason);
    const view = (await getExperiment(owner.user.id, created.id))!;
    const later = new Date(view.readyAt.getTime() + MIN);
    expect((await dayStatuses(owner.user.id, view, later))[0]!.status).toBe('no-meal');

    // The same dinner logged afterwards counts.
    await prisma.meal.create({
      data: {
        userId: owner.user.id,
        ...meal,
        takenAt: new Date(dinner + MIN),
        createdAt: new Date(now.getTime() + MIN),
        dedupeKey: 'post-dinner',
      },
    });
    expect((await dayStatuses(owner.user.id, view, later))[0]!.status).toBe('no-reading-after');
    await finishExperiment(owner.user.id, view.id, 'completed', later);
    const { result } = (await getExperiment(owner.user.id, view.id))!;
    expect(result!.days[0]).toMatchObject({ status: 'no-reading-after', changeMgdl: null });
    await deleteAllHealthData(owner.user.id);
  });

  it('does not measure from a reading taken before the draw, even minutes before', async () => {
    const today = dayKeyInZone(new Date(), TZ);
    const midnight = zonedDateToUtc(`${addDays(today, 1)}T00:00:00`, TZ).getTime();
    const fixedAt = new Date(midnight - 5 * MIN);
    const add = async (at: number, valueMgdl: number) =>
      prisma.glucoseReading.create({
        data: {
          userId: owner.user.id,
          takenAt: new Date(at),
          createdAt: new Date(at),
          valueMgdl,
          dedupeKey: `late-${at}`,
        },
      });
    const eat = async (at: number, mealType: 'DINNER' | 'SNACK') =>
      prisma.meal.create({
        data: {
          userId: owner.user.id,
          takenAt: new Date(at),
          createdAt: new Date(at),
          mealType,
          description: 'Late',
          dedupeKey: `late-${at}`,
        },
      });
    await add(midnight - 10 * MIN, 104);
    const created = await createExperiment(
      owner.user.id,
      { habitId: 'walk-after-dinner', blocks: 4, timezone: TZ },
      fixedAt,
      1,
    );
    if (!created.ok) throw new Error(created.reason);
    await eat(midnight + 10 * MIN, 'DINNER');
    await add(midnight + 100 * MIN, 160);
    const view = (await getExperiment(owner.user.id, created.id))!;
    const firstDay = async () =>
      (await dayStatuses(owner.user.id, view, new Date(view.readyAt.getTime())))[0]!.status;
    expect(await firstDay()).toBe('no-reading-before');

    // Taken after the draw, the same reading is a fair starting point.
    await add(midnight + 5 * MIN, 104);
    expect(await firstDay()).toBe('usable');
    // An earlier snack still matters, whenever it was logged: it can only
    // leave the day out, never supply a number.
    await eat(midnight - 20 * MIN, 'SNACK');
    expect(await firstDay()).toBe('recent-earlier-meal');
  });

  it('refuses a plan whose rules it does not have', async () => {
    const view = await start(owner.user.id, 6);
    expect(view.plan.version).toBe(PLAN_VERSION);
    await prisma.experiment.update({
      where: { id: view.id },
      data: { plan: { ...view.plan, version: PLAN_VERSION - 1 } },
    });
    await expect(finishExperiment(owner.user.id, view.id, 'completed', AFTER)).rejects.toThrow();
    expect((await prisma.experiment.findUniqueOrThrow({ where: { id: view.id } })).status).toBe(
      'ACTIVE',
    );
  });

  it('never stores a result that disagrees with an answer it reported as saved', async () => {
    for (let round = 0; round < 6; round++) {
      const view = await start(owner.user.id, 6);
      const saves = view.days.map((day) =>
        recordAdherence(
          owner.user.id,
          { experimentId: view.id, dayKey: day.dayKey, adherence: 'NOT_FOLLOWED' },
          AFTER,
        ),
      );
      const [finished, ...answers] = await Promise.all([
        finishExperiment(owner.user.id, view.id, 'completed', AFTER),
        ...saves,
      ]);
      expect(finished).toBe('finished');
      const done = (await getExperiment(owner.user.id, view.id))!;
      const saved = answers.map((a) => (a === 'saved' ? 'NOT_FOLLOWED' : null));
      expect(done.days.map((d) => d.adherence)).toEqual(saved);
      expect(done.result!.days.map((d) => d.adherence)).toEqual(saved);
      await deleteAllHealthData(owner.user.id);
    }
  });

  it('is computed from one snapshot when an import lands half way through', async () => {
    const view = await start(owner.user.id, 6);
    await logDinners(owner.user.id, view);
    const day = view.days[0]!;
    const at = zonedDateToUtc(`${day.dayKey}T18:30:00`, TZ).getTime();
    const common = { userId: owner.user.id };
    // An import holds the readings table while the result is being worked out,
    // so the meals are read before it commits and the readings after. Seeing
    // the new reading without the new snack would credit it to dinner.
    let finishing!: Promise<string>;
    await prisma.$transaction(async (tx) => {
      await tx.$executeRaw`LOCK TABLE "GlucoseReading" IN ACCESS EXCLUSIVE MODE`;
      finishing = finishExperiment(owner.user.id, view.id, 'completed', AFTER);
      await new Promise((resolve) => setTimeout(resolve, 700));
      await tx.meal.create({
        data: {
          ...common,
          takenAt: new Date(at + 95 * MIN),
          mealType: 'SNACK',
          description: 'Snack',
          dedupeKey: 'mid-snack',
        },
      });
      await tx.glucoseReading.create({
        data: {
          ...common,
          takenAt: new Date(at + 100 * MIN),
          valueMgdl: 380,
          dedupeKey: 'mid-reading',
        },
      });
    });
    expect(await finishing).toBe('finished');
    const { result } = (await getExperiment(owner.user.id, view.id))!;
    const before = day.arm === 'HABIT' ? 35 : 60;
    expect(result!.days[0]).toMatchObject({ status: 'usable', changeMgdl: before });
    await deleteAllHealthData(owner.user.id);
  });
});

describe('no peeking from elsewhere in the app', () => {
  it('holds back the active-evenings comparison while a walking experiment runs', async () => {
    const view = await start(owner.user.id);
    await logDinners(owner.user.id, view);
    for (const day of view.days.filter((d) => d.arm === 'HABIT')) {
      const at = zonedDateToUtc(`${day.dayKey}T19:00:00`, TZ);
      await prisma.exerciseSession.create({
        data: {
          userId: owner.user.id,
          takenAt: at,
          activity: 'Walking',
          durationMin: 15,
          dedupeKey: `x-walk-${day.dayKey}`,
        },
      });
    }
    const window = { from: new Date('2026-03-01T00:00:00Z'), to: new Date('2026-03-20T00:00:00Z') };
    const kinds = async () => {
      const { result } = await analyzeUser(owner.user.id, owner.profile, window);
      return {
        findings: result.findings.map((f) => f.kind),
        skipped: result.dataQuality.skippedAnalyses.find(
          (s) => s.analysis === 'association:post-dinner-activity',
        ),
      };
    };
    const during = await kinds();
    expect(during.findings).not.toContain('post-dinner-activity');
    expect(during.skipped?.reason).toMatch(/Held back while your experiment/);

    await finishExperiment(owner.user.id, view.id, 'completed', AFTER);
    const after = await kinds();
    expect(after.findings).toContain('post-dinner-activity');
    expect(after.skipped).toBeUndefined();
    await deleteAllHealthData(owner.user.id);
  });
});

describe('another account', () => {
  it('cannot read, mark, finish or delete it through the service or the actions', async () => {
    const view = await start(owner.user.id);
    const dayKey = view.days[0]!.dayKey;
    const them = stranger.user.id;
    expect(await getExperiment(them, view.id)).toBeNull();
    expect(await listExperiments(them)).toEqual([]);
    expect(
      await recordAdherence(them, { experimentId: view.id, dayKey, adherence: 'FOLLOWED' }, AFTER),
    ).toBe('not-found');
    expect(await finishExperiment(them, view.id, 'ended-early', AFTER)).toBe('not-found');
    expect(await deleteExperiment(them, view.id)).toBe(false);

    await signIn(stranger);
    const id = { experimentId: view.id };
    for (const attempt of [
      recordAdherenceAction(null, form({ ...id, dayKey, adherence: 'FOLLOWED' })),
      completeExperimentAction(null, form(id)),
      endExperimentEarlyAction(null, form(id)),
      deleteExperimentAction(null, form(id)),
    ]) {
      expect((await attempt).ok).toBe(false);
    }
    jar.session = undefined;

    const untouched = (await getExperiment(owner.user.id, view.id))!;
    expect(untouched).toEqual(view);
    expect(JSON.stringify((await buildJsonExport(them)).experiments)).toBe('[]');
    await deleteAllHealthData(owner.user.id);
  });

  it('loses nothing when someone else erases their records', async () => {
    const mine = await start(owner.user.id);
    const theirs = await start(stranger.user.id);
    await deleteAllHealthData(stranger.user.id);
    expect(await getExperiment(stranger.user.id, theirs.id)).toBeNull();
    expect(await getExperiment(owner.user.id, mine.id)).not.toBeNull();
    await deleteAllHealthData(owner.user.id);
  });
});

describe('actions', () => {
  it('validate the plan: only listed habits and sizes, and the care-team step', async () => {
    await signIn(owner);
    const good = { habitId: 'walk-after-dinner', blocks: '8', careTeam: 'yes' };
    for (const [field, value] of [
      ['habitId', 'skip-my-insulin'],
      ['blocks', '7'],
      ['blocks', '1000000'],
      ['careTeam', ''],
    ] as const) {
      const state = await createExperimentAction(null, form({ ...good, [field]: value }));
      expect(state.ok).toBe(false);
      expect(state.errors).toHaveProperty(field);
    }
    expect(await prisma.experiment.count({ where: { userId: owner.user.id } })).toBe(0);

    await expect(createExperimentAction(null, form(good))).rejects.toThrow(
      /REDIRECT \/app\/experiments\//,
    );
    expect((await createExperimentAction(null, form(good))).message).toMatch(/already have/);
    const [view] = await listExperiments(owner.user.id);
    await expect(endExperimentEarlyAction(null, form({ experimentId: view!.id }))).rejects.toThrow(
      /\/result$/,
    );
    await expect(deleteExperimentAction(null, form({ experimentId: view!.id }))).rejects.toThrow(
      'REDIRECT /app/experiments',
    );
    jar.session = undefined;
  });

  it('require a session', async () => {
    jar.session = undefined;
    await expect(
      createExperimentAction(
        null,
        form({ habitId: 'walk-after-dinner', blocks: '8', careTeam: 'yes' }),
      ),
    ).rejects.toThrow('REDIRECT /sign-in');
  });
});

describe('export and erasure', () => {
  it('exports the plan, every day and the stored result', async () => {
    const view = await start(owner.user.id);
    await logDinners(owner.user.id, view);
    await finishExperiment(owner.user.id, view.id, 'completed', AFTER);
    const [exported] = (await buildJsonExport(owner.user.id)).experiments as Record<
      string,
      unknown
    >[];
    expect(exported).toMatchObject({
      id: view.id,
      habitId: 'walk-after-dinner',
      status: 'COMPLETED',
      seed: 12345,
      result: { analysis: { verdict: 'supported' } },
    });
    expect(exported!.days).toHaveLength(16);
    await deleteAllHealthData(owner.user.id);
  });

  it('goes with "delete all my records" and with the account', async () => {
    const view = await start(owner.user.id);
    expect((await deleteAllHealthData(owner.user.id)).experiments).toBe(1);
    expect(await prisma.experimentDay.count({ where: { experimentId: view.id } })).toBe(0);

    const doomed = await createTestUser('experiment-doomed');
    const theirs = await start(doomed.user.id);
    await deleteTestUser(doomed.user.id);
    expect(await prisma.experiment.count({ where: { id: theirs.id } })).toBe(0);
    expect(await prisma.experimentDay.count({ where: { experimentId: theirs.id } })).toBe(0);
  });
});
