/**
 * What a finding may call comparable, how it names a ranked factor's
 * direction, and the size of the smallest group behind it (which decides
 * whether it may leave the deployment, see lib/ai/external-bundle.ts).
 */
import { describe, expect, it } from 'vitest';
import {
  postDinnerActivityComparison,
  postMealResponseByCarbBucket,
} from '@/lib/analytics/associations';
import { describeDirection } from '@/lib/analytics/ml/importance';
import type { AnalyticsInput, ExercisePoint, GlucosePoint, MealPoint } from '@/lib/analytics/types';

const MIN = 60_000;

/** One dinner a day at 18:00 UTC with a reading before and after; odd days have a walk. */
function dinners(days: number, carbs: (day: number) => number | null): AnalyticsInput {
  const meals: MealPoint[] = [];
  const glucose: GlucosePoint[] = [];
  const exercise: ExercisePoint[] = [];
  for (let day = 1; day <= days; day++) {
    const at = Date.UTC(2026, 0, day, 18);
    const walk = day % 2 === 1;
    meals.push({
      id: `m${day}`,
      takenAt: new Date(at),
      mealType: 'DINNER',
      carbsG: carbs(day),
      description: '',
    });
    const reading = (minutes: number, valueMgdl: number) =>
      glucose.push({
        id: `g${day}-${minutes}`,
        takenAt: new Date(at + minutes * MIN),
        valueMgdl,
        context: 'RANDOM',
      });
    reading(-5, 110);
    reading(90, (walk ? 130 : 165) + (day % 4));
    if (walk) {
      exercise.push({
        id: `e${day}`,
        takenAt: new Date(at + 20 * MIN),
        endedAt: null,
        durationMin: 20,
        activity: 'Walk',
        intensity: 'LIGHT',
      });
    }
  }
  return {
    glucose,
    meals,
    exercise,
    medications: [],
    sleep: [],
    moods: [],
    timezone: 'UTC',
    targetRange: { lowMgdl: 70, highMgdl: 180 },
    periodStart: new Date(Date.UTC(2026, 0, 1)),
    periodEnd: new Date(Date.UTC(2026, 1, 28)),
  };
}

describe('dinners with no carb amount', () => {
  it('are never matched as if their carbs were alike', () => {
    const finding = postDinnerActivityComparison(dinners(24, () => null))!;
    expect(finding.metrics.matchedPairs).toBe(0);
    expect(finding.metrics.comparedOn).toBe('level after the meal');
    expect(finding.statement).not.toMatch(/carb/);
  });

  it('are matched by carb range when the amounts are known, and the text says range', () => {
    const finding = postDinnerActivityComparison(dinners(24, (day) => 35 + (day % 5)))!;
    expect(finding.metrics.matchedPairs).toBe(12);
    expect(finding.statement).toContain('the same carb range');
    expect(finding.basis).toContain('the same carb range');
  });
});

describe('the records behind each stated number', () => {
  const stated = (finding: { figures: { label: string; records: number }[] }) =>
    Object.fromEntries(finding.figures.map((f) => [f.label, f.records]));

  it('counts the pairs when meals were matched', () => {
    const finding = postDinnerActivityComparison(dinners(24, () => 45))!;
    expect(stated(finding)).toEqual({ 'change on active days': 12, 'change on other days': 12 });
  });

  it('counts each carb group apart, down to a single meal', () => {
    // Ten low-carb dinners, five high-carb, and a single medium one on the last day.
    const input = dinners(16, (day) => (day === 16 ? 45 : day % 3 === 0 ? 80 : 20));
    input.glucose = input.glucose.filter((g) => !g.id.endsWith('--5'));
    expect(stated(postMealResponseByCarbBucket(input)!)).toEqual({
      'level after low-carb meals': 10,
      'level after medium-carb meals': 1,
      'level after high-carb meals': 5,
    });
  });
});

describe('the direction of a ranked factor', () => {
  it('names a change as a change, and a level as a level', () => {
    const change = 'change in glucose from before the meal (60-180 min after)';
    const level = 'post-meal glucose level (60-180 min after a meal)';
    // 200 to 160 is a lower change than 120 to 100 and a higher finish, so a
    // model of the change must not say where glucose ended.
    expect(describeDirection(change, 0.4)).toBe('a higher change in glucose from before the meal');
    expect(describeDirection(change, -0.4)).toBe('a lower change in glucose from before the meal');
    expect(describeDirection(level, 0.4)).toBe('higher glucose after meals');
    expect(describeDirection(level, -0.4)).toBe('lower glucose after meals');
    expect(describeDirection(change, 0)).toBe('no difference either way');
    expect(describeDirection(level, 0.004)).toBe('no difference either way');
  });
});
