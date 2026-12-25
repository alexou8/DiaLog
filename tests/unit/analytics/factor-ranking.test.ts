/**
 * What it takes for a factor to be ranked. The model used to be fitted to every
 * CGM reading, scored on its own training data and graded by row count.
 */
import { describe, expect, it } from 'vitest';
import {
  analyzeFeatureImportance,
  computeFeatureImportance,
  validateChronologically,
  type MealRow,
} from '@/lib/analytics/ml/importance';
import { mulberry32 } from '@/lib/analytics/ml/cluster';
import { runAnalytics } from '@/lib/analytics/engine';
import type { AnalyticsInput, GlucosePoint, MealPoint } from '@/lib/analytics/types';
import { DEFAULT_TARGET_RANGE } from '@/lib/domain/thresholds';

const MIN = 60_000;

function gaussian(rng: () => number): number {
  return Math.sqrt(-2 * Math.log(Math.max(rng(), 1e-12))) * Math.cos(2 * Math.PI * rng());
}

/** `days` days of three meals, each with a reading before and `perMeal` after. */
function history(options: {
  days: number;
  seed: number;
  response: (carbs: number, day: number, noise: number) => number;
  carbs?: (rng: () => number) => number;
  perMeal?: number;
}): AnalyticsInput {
  const rng = mulberry32(options.seed);
  const glucose: GlucosePoint[] = [];
  const meals: MealPoint[] = [];
  let id = 0;
  for (let day = 0; day < options.days; day++) {
    for (const hour of [8, 13, 19]) {
      const at = Date.UTC(2026, 0, 1 + day, hour);
      const carbs = options.carbs ? options.carbs(rng) : 15 + Math.floor(rng() * 80);
      const start = 105 + 12 * gaussian(rng);
      const change = options.response(carbs, day, gaussian(rng));
      const push = (t: number, valueMgdl: number) =>
        glucose.push({ id: `g${id++}`, takenAt: new Date(t), valueMgdl, context: 'RANDOM' });
      meals.push({
        id: `m${id++}`,
        takenAt: new Date(at),
        mealType: 'OTHER',
        carbsG: carbs,
        description: '',
      });
      push(at - 5 * MIN, start);
      const n = options.perMeal ?? 1;
      for (let k = 0; k < n; k++) push(at + (60 + (k * 120) / n) * MIN, start + change);
    }
  }
  return {
    glucose,
    meals,
    exercise: [],
    sleep: [],
    medications: [],
    moods: [],
    timezone: 'UTC',
    targetRange: DEFAULT_TARGET_RANGE,
    periodStart: new Date('2026-01-01T00:00:00Z'),
    periodEnd: new Date('2026-04-01T00:00:00Z'),
  };
}

const linear = (carbs: number, _day: number, noise: number) => carbs * 0.8 + 12 * noise;

describe('factor rankings', () => {
  it('cannot be unlocked by hundreds of readings from two meals', () => {
    const input = history({ days: 1, seed: 1, response: linear, perMeal: 100 });
    const { result, reason } = analyzeFeatureImportance(input);
    expect(result).toBeNull();
    expect(reason).toMatch(/You have 3 on 1/);
  });

  it('does not grade higher because a sensor sampled more often', () => {
    const sparse = computeFeatureImportance(history({ days: 24, seed: 2, response: linear }))!;
    const dense = computeFeatureImportance(
      history({ days: 24, seed: 2, response: linear, perMeal: 24 }),
    )!;
    expect(dense.sampleSize).toBe(sparse.sampleSize);
    expect(dense.evidenceLevel).toBe(sparse.evidenceLevel);
  });

  it('caps the grade by separate days', () => {
    // 60 meals would be EARLY on their own; 90 would be EMERGING. 30 days is
    // EMERGING support, 14 days only EARLY.
    const few = computeFeatureImportance(history({ days: 14, seed: 3, response: linear }))!;
    expect(few.distinctDays).toBe(14);
    expect(few.evidenceLevel).toBe('EARLY');
    const more = computeFeatureImportance(history({ days: 30, seed: 3, response: linear }))!;
    expect(more.evidenceLevel).toBe('EMERGING');
  });

  it('recovers a real relationship and reports skill on unseen days', () => {
    const result = computeFeatureImportance(history({ days: 40, seed: 4, response: linear }))!;
    expect(result.coefficients[0]!.feature).toBe('lastMealCarbsG');
    expect(result.coefficients[0]!.standardizedCoefficient).toBeGreaterThan(0.5);
    expect(result.heldOutSkill).toBeGreaterThan(0.3);
    expect(result.outcome).toMatch(/^change/);
  });

  it('withholds a relationship that reverses later on', () => {
    const { result, reason } = analyzeFeatureImportance(
      history({
        days: 40,
        seed: 5,
        response: (carbs, day, noise) => (day < 20 ? carbs : 90 - carbs) * 0.8 + 8 * noise,
      }),
    );
    expect(result).toBeNull();
    expect(reason).toMatch(/later days/);
  });

  it('makes no directional claim from a constant factor or a constant outcome', () => {
    const constantCarbs = history({ days: 40, seed: 6, response: linear, carbs: () => 40 });
    const ranked = computeFeatureImportance(constantCarbs);
    expect(ranked?.coefficients.map((c) => c.feature) ?? []).not.toContain('lastMealCarbsG');

    const flat = history({ days: 40, seed: 7, response: () => 0 });
    flat.glucose.forEach((g) => (g.valueMgdl = 110));
    const outcome = analyzeFeatureImportance(flat);
    expect(outcome.result).toBeNull();
    expect(outcome.reason).toMatch(/did not vary/);
  });

  it('never ranks a zero coefficient', () => {
    for (let seed = 0; seed < 20; seed++) {
      const result = computeFeatureImportance(history({ days: 30, seed, response: linear }));
      for (const c of result?.coefficients ?? []) {
        expect(Math.abs(c.standardizedCoefficient)).toBeGreaterThanOrEqual(0.1);
      }
    }
  });

  it('rarely ranks anything when nothing is related', () => {
    // Pure noise, 300 synthetic people. Each has several factors that could
    // look related by chance; the gates have to hold the total down.
    let ranked = 0;
    const people = 300;
    for (let seed = 0; seed < people; seed++) {
      const input = history({
        days: 30,
        seed: 50000 + seed,
        response: (_c, _d, noise) => 40 + 20 * noise,
      });
      if (computeFeatureImportance(input)) ranked += 1;
    }
    expect(ranked / people).toBeLessThanOrEqual(0.1);
  }, 60_000);

  it('states the specific reason in the skipped analyses', () => {
    const input = history({ days: 4, seed: 8, response: linear });
    const skipped = runAnalytics(input).dataQuality.skippedAnalyses;
    expect(skipped.find((s) => s.analysis === 'feature-importance')?.reason).toMatch(
      /at least 10 separate days/,
    );
  });
});

describe('validateChronologically', () => {
  function rows(): MealRow[] {
    const rng = mulberry32(9);
    return Array.from({ length: 60 }, (_, i) => {
      const x = rng() * 10;
      return {
        dayKey: `2026-01-${String(1 + Math.floor(i / 3)).padStart(2, '0')}`,
        outcome: 3 * x + rng(),
        x: [x, rng()],
      };
    });
  }

  it('never trains on a day it is tested on, or on a later one', () => {
    for (const fold of validateChronologically(rows(), 1).folds) {
      const lastTrain = fold.trainDays[fold.trainDays.length - 1]!;
      for (const day of fold.testDays) expect(day > lastTrain).toBe(true);
    }
  });

  it('fits and scales on earlier days only: changing the future changes no earlier fit', () => {
    const original = rows();
    const { folds } = validateChronologically(original, 1);
    const firstTestDay = folds[0]!.testDays[0]!;
    const altered = original.map((r) =>
      r.dayKey >= firstTestDay ? { ...r, outcome: r.outcome * 50, x: r.x.map((v) => v * 99) } : r,
    );
    expect(validateChronologically(altered, 1).folds[0]!.fit).toEqual(folds[0]!.fit);
  });
});
