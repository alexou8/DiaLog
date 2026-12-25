/**
 * Which readings may speak for which meal.
 *
 * Meal comparisons used to average absolute glucose 1-3 h after eating. That
 * let a different starting level pass as a different response, let one reading
 * support two meals, and credited a walk taken after the reading for the
 * reading it could not have affected.
 */
import { describe, expect, it } from 'vitest';
import {
  postDinnerActivityComparison,
  postMealResponseByCarbBucket,
} from '@/lib/analytics/associations';
import type { AnalyticsInput, ExercisePoint, GlucosePoint, MealPoint } from '@/lib/analytics/types';
import { DEFAULT_TARGET_RANGE } from '@/lib/domain/thresholds';

const MIN = 60_000;

function input(overrides: Partial<AnalyticsInput>): AnalyticsInput {
  return {
    glucose: [],
    meals: [],
    exercise: [],
    sleep: [],
    medications: [],
    moods: [],
    timezone: 'UTC',
    targetRange: DEFAULT_TARGET_RANGE,
    periodStart: new Date('2026-01-01T00:00:00Z'),
    periodEnd: new Date('2026-04-01T00:00:00Z'),
    ...overrides,
  };
}

let seq = 0;
const reading = (at: number, valueMgdl: number): GlucosePoint => ({
  id: `g${seq++}`,
  takenAt: new Date(at),
  valueMgdl,
  context: 'RANDOM',
});
const meal = (at: number, mealType: MealPoint['mealType'], carbsG: number | null): MealPoint => ({
  id: `m${seq++}`,
  takenAt: new Date(at),
  mealType,
  carbsG,
  description: '',
});
const walk = (at: number): ExercisePoint => ({
  id: `e${seq++}`,
  takenAt: new Date(at),
  endedAt: new Date(at + 15 * MIN),
  durationMin: 15,
  activity: 'walk',
  intensity: 'LIGHT',
});
const dinnerAt = (day: number) => Date.UTC(2026, 0, day, 18);

describe('meal comparisons use change from the pre-meal reading', () => {
  it('does not report a difference when only the starting level differs', () => {
    // Every meal rises by about 40. High-carb meals merely start 60 higher.
    const meals: MealPoint[] = [];
    const glucose: GlucosePoint[] = [];
    for (let i = 0; i < 24; i++) {
      const at = Date.UTC(2026, 0, i + 1, 12);
      const high = i % 2 === 0;
      const start = (high ? 160 : 100) + (i % 5);
      meals.push(meal(at, 'LUNCH', high ? 90 : 15));
      glucose.push(reading(at - 10 * MIN, start), reading(at + 90 * MIN, start + 40 + (i % 3)));
    }
    const finding = postMealResponseByCarbBucket(input({ meals, glucose }));
    expect(finding).not.toBeNull();
    // The absolute gap is 60 mg/dL with p far below 0.05; the change is equal.
    expect(finding!.evidenceLevel).toBe('EARLY');
    expect(
      Math.abs(
        (finding!.metrics.highChangeMgdl as number) - (finding!.metrics.lowChangeMgdl as number),
      ),
    ).toBeLessThan(2);
  });

  it('does not let a walk after the reading explain the reading', () => {
    const meals: MealPoint[] = [];
    const glucose: GlucosePoint[] = [];
    const exercise: ExercisePoint[] = [];
    for (let day = 1; day <= 20; day++) {
      const at = dinnerAt(day);
      const active = day % 2 === 0;
      meals.push(meal(at, 'DINNER', 50));
      glucose.push(reading(at - 5 * MIN, 110), reading(at + 90 * MIN, active ? 130 : 170));
      // Two hours after dinner: half an hour after the reading was taken.
      if (active) exercise.push(walk(at + 120 * MIN));
    }
    expect(postDinnerActivityComparison(input({ meals, glucose, exercise }))).toBeNull();
  });

  it('does not let one reading support two meals', () => {
    // Lunch at 12:00, a snack at 13:00, one reading at 14:15. The reading is
    // 135 min after lunch and 75 min after the snack; it can only follow the
    // snack, so lunch has no usable response.
    const meals: MealPoint[] = [];
    const glucose: GlucosePoint[] = [];
    for (let i = 0; i < 12; i++) {
      const at = Date.UTC(2026, 0, i + 1, 12);
      meals.push(meal(at, 'LUNCH', 90), meal(at + 60 * MIN, 'SNACK', 10));
      glucose.push(reading(at + 135 * MIN, 150 + i));
    }
    const finding = postMealResponseByCarbBucket(input({ meals, glucose }));
    expect(finding!.sampleSize).toBe(12);
    expect(finding!.metrics.highN).toBe(0);
  });
});
