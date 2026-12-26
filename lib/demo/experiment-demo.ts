/**
 * The personal-experiment scene on the public /demo page.
 *
 * The visitor sets how much a walk really changes things, which nobody running
 * a real experiment can know, and sees whether the experiment finds it. The
 * days are simulated here; everything after that is the app's own code: the
 * draw of the days (`buildSchedule`), the meal rules (`dayResults`), the test
 * and the verdict (`analyzeExperiment`) and the wording (`describeResult`).
 * None of it is told what the visitor chose.
 *
 * Pure: it runs in the browser for one experiment, and at build time for the
 * tally over many.
 */
import { mulberry32 } from '@/lib/domain/random';
import type { GlucosePoint, MealPoint } from '@/lib/analytics/types';
import { zonedDateToUtc } from '@/lib/domain/time';
import {
  analyzeExperiment,
  type DayResult,
  type ExperimentAnalysis,
  type Verdict,
} from '@/lib/experiments/analysis';
import {
  addDays,
  buildSchedule,
  daySettledAt,
  planSnapshot,
  type BlockCount,
} from '@/lib/experiments/design';
import { describeResult, type ResultText } from '@/lib/experiments/describe';
import { HABITS } from '@/lib/experiments/habits';
import { dayResults, type PlannedDay } from '@/lib/experiments/outcomes';
import { SYNTHETIC_TIMEZONE } from './synthetic-history';

export const DEMO_HABIT = HABITS['walk-after-dinner'];
/**
 * What the walk "really" does here, as a smaller rise in mg/dL: nothing, the
 * size the plan sets out to find (1.0 mmol/L), and twice that.
 */
export const DEMO_EFFECTS = [0, 18, 36] as const;
export type DemoEffect = (typeof DEMO_EFFECTS)[number];
export const DEMO_BLOCKS = [4, 8, 12] as const satisfies readonly BlockCount[];
export type DemoBlocks = (typeof DEMO_BLOCKS)[number];
/** What the demo opens on, and the example on the landing page: the first run at the largest effect. */
export const DEMO_OPENING = {
  effect: 36,
  blocks: 8,
  run: 1,
} as const satisfies { effect: DemoEffect; blocks: DemoBlocks; run: number };
/** `/demo?walk=modest` opens the scene on that effect. */
export const DEMO_EFFECT_PARAM = 'walk';
export const DEMO_EFFECT_NAMES: Record<DemoEffect, string> = {
  0: 'none',
  18: 'modest',
  36: 'strong',
};

/** The effect an address asks for; anything unknown gets the usual opening. */
export function demoEffectFrom(name: string | null): DemoEffect {
  return DEMO_EFFECTS.find((effect) => DEMO_EFFECT_NAMES[effect] === name) ?? DEMO_OPENING.effect;
}

/** Repeats behind the tally. "Run it again" steps through the same ones. */
export const DEMO_REPEATS = 200;

/** How the invented person's days behave. Round numbers, chosen before looking at any result. */
const PERSON = {
  startDay: '2026-06-01',
  /** Rise after dinner on a usual day, and how much it differs between pairs. */
  rise: 50,
  pairSpread: 12,
  /** Everything else that makes one evening unlike the next. */
  daySpread: 14,
  missedReading: 0.05,
  skippedWalk: 0.1,
} as const;

export interface DemoExperiment {
  days: DayResult[];
  analysis: ExperimentAnalysis;
  text: ResultText;
}

export function runDemoExperiment(
  effect: DemoEffect,
  blocks: DemoBlocks,
  run: number,
): DemoExperiment {
  // The days get their own stream. If they shared the one that drew the order,
  // the two could be related, which is exactly what randomising is meant to rule out.
  const random = mulberry32(run * 7919 + 13);
  const gaussian = (sd: number) =>
    sd *
    Math.sqrt(-2 * Math.log(Math.max(random(), 1e-9))) *
    Math.cos(2 * Math.PI * Math.max(random(), 1e-9));

  const meals: MealPoint[] = [];
  const glucose: GlucosePoint[] = [];
  let pairRise = 0;
  const days: PlannedDay[] = buildSchedule(run, blocks, PERSON.startDay).map((day) => {
    if (day.position === 0) pairRise = PERSON.rise + gaussian(PERSON.pairSpread);
    // Drawn for every day, so the same run at another effect has the same days.
    const skipped = random() < PERSON.skippedWalk;
    const missed = random() < PERSON.missedReading;
    const noise = gaussian(PERSON.daySpread);
    const before = 115 + gaussian(10);

    const walked = day.arm === 'HABIT' && !skipped;
    const dinner = zonedDateToUtc(`${day.dayKey}T18:30:00`, SYNTHETIC_TIMEZONE);
    const at = (minutes: number) => new Date(dinner.getTime() + minutes * 60_000);
    meals.push({
      id: `meal-${day.dayKey}`,
      takenAt: dinner,
      mealType: 'DINNER',
      carbsG: null,
      description: 'Dinner',
    });
    glucose.push({
      id: `before-${day.dayKey}`,
      takenAt: at(-10),
      valueMgdl: Math.round(before),
      context: 'BEFORE_MEAL',
    });
    if (!missed) {
      glucose.push({
        id: `after-${day.dayKey}`,
        takenAt: at(110),
        valueMgdl: Math.round(before + pairRise - (walked ? effect : 0) + noise),
        context: 'AFTER_MEAL',
      });
    }
    return { ...day, adherence: day.arm === 'HABIT' && skipped ? 'NOT_FOLLOWED' : 'FOLLOWED' };
  });

  const plan = planSnapshot(DEMO_HABIT.id, blocks, DEMO_HABIT.mealName);
  const results = dayResults({
    days,
    mealType: DEMO_HABIT.mealType,
    timezone: SYNTHETIC_TIMEZONE,
    meals,
    glucose,
    now: daySettledAt(addDays(PERSON.startDay, blocks * 2), SYNTHETIC_TIMEZONE),
  });
  const analysis = analyzeExperiment(results, plan, { endedEarly: false });
  return {
    days: results,
    analysis,
    text: describeResult(DEMO_HABIT, analysis, results, plan.worthwhileDifferenceMgdl, 'MMOLL'),
  };
}

export type DemoTally = Record<`${DemoEffect}-${DemoBlocks}`, Record<Verdict, number>>;

/** How the same settings turn out over `DEMO_REPEATS` separate experiments. */
export function buildDemoTally(): DemoTally {
  const tally = {} as DemoTally;
  for (const effect of DEMO_EFFECTS) {
    for (const blocks of DEMO_BLOCKS) {
      const counts: Record<Verdict, number> = { supported: 0, 'not-supported': 0, inconclusive: 0 };
      for (let run = 1; run <= DEMO_REPEATS; run++) {
        counts[runDemoExperiment(effect, blocks, run).analysis.verdict] += 1;
      }
      tally[`${effect}-${blocks}`] = counts;
    }
  }
  return tally;
}
