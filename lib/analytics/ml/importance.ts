/**
 * Personalised factor rankings: which logged factors go with this person's
 * post-meal glucose, and whether that held up on days the model had not seen.
 *
 * Implementation: standardised (z-scored) ridge regression via the normal
 * equations, beta = (X^T X + lambda I)^-1 X^T y. Because every column is
 * standardised, coefficients are comparable in magnitude and no intercept is
 * needed. Ridge rather than plain OLS because the features are correlated and
 * one person's history is a small, noisy sample.
 *
 * What it takes to be ranked. An earlier version fitted every CGM reading in
 * the post-meal window, scored itself on the data it was fitted to, and graded
 * confidence by row count, so two densely sampled meals could unlock "strong"
 * findings. Now:
 *
 *   1. One outcome per eligible meal (lib/analytics/meal-episodes.ts). A
 *      sensor's sampling rate cannot change the sample size.
 *   2. Enough separate days, not just enough meals (gradeIndependentSupport).
 *   3. Factors that never vary are dropped before fitting: a constant has no
 *      direction to report.
 *   4. The model must predict later days better than "your average so far",
 *      with everything, including the scaling, learned from earlier days only.
 *   5. A factor is listed only if its direction survives resampling whole days
 *      and its size is not negligible.
 *
 * Failing any of these returns a reason instead of a ranking. This is NOT a
 * causal model, and every result carries that caveat.
 */
import {
  capEvidence,
  gradeIndependentSupport,
  EVIDENCE_THRESHOLDS,
  type EvidenceLevel,
} from '@/lib/domain/evidence';
import { dayKeyInZone, hourInZone, weekdayInZone } from '@/lib/domain/time';
import { mean, stdDev } from '../stats';
import { computeGlucoseFeatures } from '../features';
import { buildMealEpisodes, type MealEpisode } from '../meal-episodes';
import type { AnalyticsInput, GlucosePoint } from '../types';
import { mulberry32 } from '@/lib/domain/random';

const CANDIDATE_PREDICTORS = [
  'lastMealCarbsG',
  'minutesSinceMedication',
  'minutesSinceExercise',
  'exerciseMinutesPrior3h',
  'sleepHoursPriorNight',
  'hour',
  'weekend',
] as const;
export type PredictorKey = (typeof CANDIDATE_PREDICTORS)[number];

const PREDICTOR_LABELS: Record<PredictorKey, string> = {
  lastMealCarbsG: 'more carbs in the meal',
  minutesSinceMedication: 'more time since your last logged medication',
  minutesSinceExercise: 'more time since your last logged exercise',
  exerciseMinutesPrior3h: 'more exercise minutes in the 3h before the reading',
  sleepHoursPriorNight: 'more hours slept the night before',
  hour: 'eating later in the day',
  // Was the weekday number (0 = Sunday), which a linear model reads as
  // "Saturday is six times Monday". Weekend or not is a question it can answer.
  weekend: 'weekend days',
};

export interface FeatureCoefficient {
  feature: PredictorKey;
  label: string;
  /** Never zero: a factor without a stable direction is dropped, not ranked. */
  standardizedCoefficient: number;
  /** Share of day-resampled refits in which the direction was the same (0-1). */
  directionStability: number;
}

export interface FeatureImportanceResult {
  outcome:
    | 'change in glucose from before the meal (60-180 min after)'
    | 'post-meal glucose level (60-180 min after a meal)';
  /** Meals, one outcome each. */
  sampleSize: number;
  distinctDays: number;
  evidenceLevel: EvidenceLevel;
  featuresUsed: PredictorKey[];
  featuresDropped: { feature: PredictorKey; reason: string }[];
  coefficients: FeatureCoefficient[]; // ranked by |standardizedCoefficient| descending
  ridgeLambda: number;
  /**
   * Fraction of squared error removed on later, unseen days compared with
   * predicting the average of the earlier ones. Always at least
   * MIN_HELD_OUT_SKILL here: a model that does not beat it is not reported.
   */
  heldOutSkill: number;
  heldOutMeals: number;
  warning: string;
}

/**
 * What a factor's coefficient says, in words. A model fitted on the change from
 * before the meal knows nothing about the level: 200 to 160 is a lower change
 * than 120 to 100, and finishes higher. Nor is it always a rise. A coefficient
 * that rounds to 0.00, which is how it is shown, gets no direction.
 */
export function describeDirection(
  outcome: FeatureImportanceResult['outcome'],
  coefficient: number,
): string {
  if (Math.abs(coefficient) < 0.005) return 'no difference either way';
  const way = coefficient > 0 ? 'higher' : 'lower';
  return outcome.startsWith('change')
    ? `a ${way} change in glucose from before the meal`
    : `${way} glucose after meals`;
}

export interface FeatureImportanceOutcome {
  result: FeatureImportanceResult | null;
  /** Why there is no ranking; null when there is one. */
  reason: string | null;
}

/** One row per eligible meal. */
export interface MealRow {
  dayKey: string;
  outcome: number;
  x: number[];
}

/** Conventions, stated once. */
const MIN_ABS_COEFFICIENT = 0.1;
const MIN_DIRECTION_STABILITY = 0.975;
const RESAMPLES = 200;
/**
 * Beating the average by a hair happens by luck. With this margin, about 1 in
 * 20 synthetic histories of pure noise still gets a ranking (the simulation is
 * in tests/unit/analytics/factor-ranking.test.ts); without it, about 1 in 7 did.
 */
const MIN_HELD_OUT_SKILL = 0.05;
/** The first half of the days only ever trains; the rest is predicted in this many steps. */
const TEST_BLOCKS = 3;

// --- minimal dense linear algebra (small matrices only: a handful of features) ---

function transpose(m: number[][]): number[][] {
  const rows = m.length;
  const cols = m[0]?.length ?? 0;
  const out: number[][] = Array.from({ length: cols }, () => new Array(rows).fill(0));
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      out[j]![i] = m[i]![j]!;
    }
  }
  return out;
}

function matMul(a: number[][], b: number[][]): number[][] {
  const n = a.length;
  const k = a[0]?.length ?? 0;
  const m = b[0]?.length ?? 0;
  const out: number[][] = Array.from({ length: n }, () => new Array(m).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < m; j++) {
      let s = 0;
      for (let t = 0; t < k; t++) s += (a[i]![t] ?? 0) * (b[t]![j] ?? 0);
      out[i]![j] = s;
    }
  }
  return out;
}

/** Gauss-Jordan inversion of a small square matrix. Returns null if singular. */
function invert(matrix: readonly number[][]): number[][] | null {
  const n = matrix.length;
  const a = matrix.map((row) => [...row]);
  const inv: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  );

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(a[col]?.[col] ?? 0);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(a[r]?.[col] ?? 0);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-12) return null; // singular (shouldn't happen with ridge regularisation)
    if (pivotRow !== col) {
      const tmpA = a[col]!;
      a[col] = a[pivotRow]!;
      a[pivotRow] = tmpA;
      const tmpI = inv[col]!;
      inv[col] = inv[pivotRow]!;
      inv[pivotRow] = tmpI;
    }
    const pivot = a[col]![col]!;
    for (let j = 0; j < n; j++) {
      a[col]![j] = a[col]![j]! / pivot;
      inv[col]![j] = inv[col]![j]! / pivot;
    }
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = a[r]![col]!;
      if (factor === 0) continue;
      for (let j = 0; j < n; j++) {
        a[r]![j] = a[r]![j]! - factor * a[col]![j]!;
        inv[r]![j] = inv[r]![j]! - factor * inv[col]![j]!;
      }
    }
  }
  return inv;
}

export interface RidgeFit {
  means: number[];
  sds: number[];
  yMean: number;
  ySd: number;
  /** Standardised coefficients. 0 for a column that is constant in this training set. */
  beta: number[];
}

/** Fit on `rows` alone. Means and scales come from these rows and nothing else. */
export function fitRidge(rows: readonly MealRow[], lambda: number): RidgeFit | null {
  const p = rows[0]?.x.length ?? 0;
  if (rows.length < 2 || p === 0) return null;
  const y = rows.map((r) => r.outcome);
  const yMean = mean(y)!;
  const ySd = stdDev(y) ?? 0;
  const means: number[] = [];
  const sds: number[] = [];
  for (let j = 0; j < p; j++) {
    const column = rows.map((r) => r.x[j]!);
    means.push(mean(column)!);
    sds.push(stdDev(column) ?? 0);
  }
  if (!(ySd > 1e-9)) return { means, sds, yMean, ySd: 0, beta: new Array<number>(p).fill(0) };

  const active = sds.flatMap((sd, j) => (sd > 1e-9 ? [j] : []));
  const beta = new Array<number>(p).fill(0);
  if (active.length > 0) {
    const X = rows.map((r) => active.map((j) => (r.x[j]! - means[j]!) / sds[j]!));
    const Y = y.map((v) => [(v - yMean) / ySd]);
    const Xt = transpose(X);
    const ridged = matMul(Xt, X).map((row, i) => row.map((v, j) => v + (i === j ? lambda : 0)));
    const inv = invert(ridged);
    if (!inv) return null;
    const solved = matMul(inv, matMul(Xt, Y));
    active.forEach((j, i) => (beta[j] = solved[i]?.[0] ?? 0));
  }
  return { means, sds, yMean, ySd, beta };
}

function predict(fit: RidgeFit, x: readonly number[]): number {
  let z = 0;
  for (let j = 0; j < fit.beta.length; j++) {
    if (fit.beta[j] !== 0) z += fit.beta[j]! * ((x[j]! - fit.means[j]!) / fit.sds[j]!);
  }
  return fit.yMean + z * fit.ySd;
}

export interface ChronologicalFold {
  trainDays: string[];
  testDays: string[];
  fit: RidgeFit;
}

export interface ChronologicalValidation {
  /** 1 - SSE(model) / SSE(mean of earlier days), pooled over every test block. */
  skill: number | null;
  /** Test blocks in which the model beat that mean. */
  blocksImproved: number;
  testMeals: number;
  folds: ChronologicalFold[];
}

/**
 * Expanding-window validation over whole days: train on the first half, predict
 * the next block; add that block, predict the next. No day is ever split
 * between training and testing, and no later day informs an earlier fit.
 */
export function validateChronologically(
  rows: readonly MealRow[],
  lambda: number,
): ChronologicalValidation {
  const days = [...new Set(rows.map((r) => r.dayKey))].sort();
  const firstTest = Math.ceil(days.length / 2);
  const testDays = days.length - firstTest;
  const folds: ChronologicalFold[] = [];
  let sseModel = 0;
  let sseMean = 0;
  let testMeals = 0;
  let blocksImproved = 0;
  for (let b = 0; b < TEST_BLOCKS; b++) {
    const from = firstTest + Math.floor((b * testDays) / TEST_BLOCKS);
    const to = firstTest + Math.floor(((b + 1) * testDays) / TEST_BLOCKS);
    if (to <= from) continue;
    const trainSet = new Set(days.slice(0, from));
    const testSet = new Set(days.slice(from, to));
    const fit = fitRidge(
      rows.filter((r) => trainSet.has(r.dayKey)),
      lambda,
    );
    if (!fit) continue;
    let blockModel = 0;
    let blockMean = 0;
    for (const row of rows) {
      if (!testSet.has(row.dayKey)) continue;
      blockModel += (row.outcome - predict(fit, row.x)) ** 2;
      blockMean += (row.outcome - fit.yMean) ** 2;
      testMeals += 1;
    }
    if (blockModel < blockMean) blocksImproved += 1;
    sseModel += blockModel;
    sseMean += blockMean;
    folds.push({ trainDays: [...trainSet], testDays: [...testSet], fit });
  }
  return { skill: sseMean > 0 ? 1 - sseModel / sseMean : null, blocksImproved, testMeals, folds };
}

/** For each column, the share of day-resampled refits agreeing with `beta` on direction. */
function directionStability(rows: readonly MealRow[], beta: number[], lambda: number): number[] {
  const byDay = new Map<string, MealRow[]>();
  for (const row of rows) {
    const bucket = byDay.get(row.dayKey);
    if (bucket) bucket.push(row);
    else byDay.set(row.dayKey, [row]);
  }
  const days = [...byDay.values()];
  // Fixed seed: the same records must always give the same page.
  const rng = mulberry32(20260901);
  const agree = new Array<number>(beta.length).fill(0);
  for (let i = 0; i < RESAMPLES; i++) {
    const sample: MealRow[] = [];
    for (let d = 0; d < days.length; d++) sample.push(...days[Math.floor(rng() * days.length)]!);
    const fit = fitRidge(sample, lambda);
    if (!fit) continue;
    fit.beta.forEach((v, j) => {
      if (v !== 0 && Math.sign(v) === Math.sign(beta[j]!)) agree[j]! += 1;
    });
  }
  return agree.map((n) => n / RESAMPLES);
}

export interface FeatureImportanceOptions {
  ridgeLambda?: number;
  /** Minimum fraction of meals a candidate predictor must be known for, to be included. */
  minCoverage?: number;
}

/** The predictors for each meal, using nothing that happened after its first outcome reading. */
function predictorsFor(
  input: AnalyticsInput,
  episodes: readonly MealEpisode[],
): Record<PredictorKey, number | null>[] {
  // Looked up as of the first outcome reading, so an activity logged after it
  // cannot count, by reusing the per-reading feature merge.
  const asOf: GlucosePoint[] = episodes.map((e) => ({
    id: e.mealId,
    takenAt: e.firstOutcomeAt!,
    valueMgdl: e.levelMgdl!,
    context: 'UNKNOWN',
  }));
  const rows = computeGlucoseFeatures(
    asOf,
    input.meals,
    input.medications,
    input.exercise,
    input.sleep,
    { timezone: input.timezone },
  );
  return episodes.map((e, i) => {
    const weekday = weekdayInZone(e.startedAt, input.timezone);
    const row = rows[i]!;
    return {
      lastMealCarbsG: e.carbsG,
      minutesSinceMedication: row.minutesSinceMedication,
      minutesSinceExercise: row.minutesSinceExercise,
      exerciseMinutesPrior3h: row.exerciseMinutesPrior3h,
      sleepHoursPriorNight: row.sleepHoursPriorNight,
      hour: hourInZone(e.startedAt, input.timezone),
      weekend: weekday === 0 || weekday === 6 ? 1 : 0,
    };
  });
}

/** The ranking, or the specific reason there is none. */
export function analyzeFeatureImportance(
  input: AnalyticsInput,
  options: FeatureImportanceOptions = {},
): FeatureImportanceOutcome {
  const lambda = options.ridgeLambda ?? 1.0;
  const minCoverage = options.minCoverage ?? 0.5;
  const minMeals = EVIDENCE_THRESHOLDS.model!.early;
  const minDays = EVIDENCE_THRESHOLDS.trend!.early;
  const none = (reason: string): FeatureImportanceOutcome => ({ result: null, reason });
  const dayOf = (e: MealEpisode) => dayKeyInZone(e.startedAt, input.timezone);
  const daysIn = (list: readonly MealEpisode[]) => new Set(list.map(dayOf)).size;
  const enough = (list: readonly MealEpisode[]) =>
    list.length >= minMeals && daysIn(list) >= minDays;

  // Change from the starting reading when enough meals have one. Otherwise the
  // level, as before, held to an early signal because it cannot tell "started
  // high" from "went up".
  const episodes = buildMealEpisodes(input.meals, input.glucose);
  const measured = episodes.filter((e) => e.changeMgdl !== null);
  const levels = episodes.filter((e) => e.levelMgdl !== null);
  const onChange = enough(measured);
  const eligible = onChange ? measured : levels;
  if (!enough(eligible)) {
    return none(
      `Needs at least ${minMeals} meals with a reading 1 to 3 hours after, on at least ${minDays} separate days. You have ${eligible.length} on ${daysIn(eligible)}.`,
    );
  }

  const values = predictorsFor(input, eligible);
  const featuresDropped: { feature: PredictorKey; reason: string }[] = [];
  let candidates: PredictorKey[] = [];
  for (const key of CANDIDATE_PREDICTORS) {
    const coverage = values.filter((v) => v[key] !== null).length / values.length;
    if (coverage < minCoverage) {
      featuresDropped.push({
        feature: key,
        reason: `only ${Math.round(coverage * 100)}% of meals had this logged (need ${Math.round(minCoverage * 100)}%)`,
      });
    } else candidates.push(key);
  }

  const complete = eligible.flatMap((episode, i) =>
    candidates.every((key) => values[i]![key] !== null) ? [{ episode, v: values[i]! }] : [],
  );
  candidates = candidates.filter((key) => {
    if (new Set(complete.map(({ v }) => v[key])).size > 1) return true;
    featuresDropped.push({ feature: key, reason: 'it was the same at every meal' });
    return false;
  });
  const completeDays = daysIn(complete.map((c) => c.episode));
  if (complete.length < minMeals || completeDays < minDays) {
    return none(
      `Only ${complete.length} meals on ${completeDays} separate days had every factor logged (needs ${minMeals} meals on ${minDays} days).`,
    );
  }
  if (candidates.length === 0) {
    return none('Every logged factor was the same at every meal, so there is nothing to compare.');
  }

  const rows: MealRow[] = complete.map(({ episode, v }) => ({
    dayKey: dayOf(episode),
    outcome: onChange ? episode.changeMgdl! : episode.levelMgdl!,
    x: candidates.map((key) => v[key] as number),
  }));
  const fit = fitRidge(rows, lambda);
  if (!fit || fit.ySd === 0) {
    return none('Your glucose after meals did not vary enough to compare factors.');
  }

  const validation = validateChronologically(rows, lambda);
  // Pooled skill alone can come from one lucky stretch, so most blocks must agree.
  const heldUp =
    validation.skill !== null &&
    validation.skill >= MIN_HELD_OUT_SKILL &&
    validation.blocksImproved * 2 > validation.folds.length;
  if (!heldUp) {
    return none(
      `Checked against your later days, the logged factors predicted glucose after meals no better than your own average (${rows.length} meals on ${completeDays} days), so no ranking is shown.`,
    );
  }

  const stability = directionStability(rows, fit.beta, lambda);
  const coefficients: FeatureCoefficient[] = [];
  candidates.forEach((key, i) => {
    const coefficient = fit.beta[i]!;
    if (Math.abs(coefficient) < MIN_ABS_COEFFICIENT) {
      featuresDropped.push({ feature: key, reason: 'the link was too weak to report' });
    } else if (stability[i]! < MIN_DIRECTION_STABILITY) {
      featuresDropped.push({
        feature: key,
        reason: 'its direction changed depending on which days were included',
      });
    } else {
      coefficients.push({
        feature: key,
        label: PREDICTOR_LABELS[key],
        standardizedCoefficient: coefficient,
        directionStability: stability[i]!,
      });
    }
  });
  if (coefficients.length === 0) {
    return none('No single factor kept the same direction when different days were included.');
  }
  coefficients.sort(
    (a, b) => Math.abs(b.standardizedCoefficient) - Math.abs(a.standardizedCoefficient),
  );

  const support = gradeIndependentSupport(rows.length, 'model', completeDays);
  return {
    reason: null,
    result: {
      outcome: onChange
        ? 'change in glucose from before the meal (60-180 min after)'
        : 'post-meal glucose level (60-180 min after a meal)',
      sampleSize: rows.length,
      distinctDays: completeDays,
      evidenceLevel: onChange ? support : capEvidence(support, 'EARLY'),
      featuresUsed: candidates,
      featuresDropped,
      coefficients,
      ridgeLambda: lambda,
      heldOutSkill: validation.skill!,
      heldOutMeals: validation.testMeals,
      warning: `These are associations found in your own logged data, not causes. Coefficients can shift as you log more, and this does not account for factors you have not logged.${
        onChange
          ? ''
          : ' Too few meals had a reading just before eating, so this compares levels rather than changes, and a high starting point can look like a response.'
      }`,
    },
  };
}

export function computeFeatureImportance(
  input: AnalyticsInput,
  options: FeatureImportanceOptions = {},
): FeatureImportanceResult | null {
  return analyzeFeatureImportance(input, options).result;
}
