import { describe, expect, it } from 'vitest';
import {
  activityTiming,
  buildMealEpisodes,
  episodeCoverage,
  pairComparable,
  type MealEpisode,
} from '@/lib/analytics/meal-episodes';
import type { ExercisePoint, GlucosePoint, MealPoint } from '@/lib/analytics/types';

const MIN = 60_000;
const T0 = Date.UTC(2026, 0, 10, 18);

let seq = 0;
const g = (at: number, valueMgdl: number): GlucosePoint => ({
  id: `g${seq++}`,
  takenAt: new Date(at),
  valueMgdl,
  context: 'RANDOM',
});
const m = (
  at: number,
  mealType: MealPoint['mealType'] = 'DINNER',
  carbsG: number | null = 50,
): MealPoint => ({ id: `m${seq++}`, takenAt: new Date(at), mealType, carbsG, description: '' });
const walk = (at: number): ExercisePoint => ({
  id: `e${seq++}`,
  takenAt: new Date(at),
  endedAt: null,
  durationMin: 15,
  activity: 'walk',
  intensity: 'LIGHT',
});

/** A smooth post-meal curve: up and back over three hours. */
const curve = (minutes: number, start: number) =>
  start + (minutes <= 0 ? 0 : 60 * Math.sin((Math.PI * Math.min(minutes, 200)) / 200));

describe('buildMealEpisodes', () => {
  it('gives the same change for the same rise from different starting levels', () => {
    const [a] = buildMealEpisodes([m(T0)], [g(T0 - 10 * MIN, 90), g(T0 + 90 * MIN, 130)]);
    const [b] = buildMealEpisodes([m(T0)], [g(T0 - 10 * MIN, 160), g(T0 + 90 * MIN, 200)]);
    expect(a!.changeMgdl).toBe(40);
    expect(b!.changeMgdl).toBe(40);
    expect(b!.levelMgdl! - a!.levelMgdl!).toBe(70);
  });

  it('reports why there is no change instead of inventing one', () => {
    const after = g(T0 + 90 * MIN, 150);
    const [noBaseline] = buildMealEpisodes([m(T0)], [g(T0 - 31 * MIN, 100), after]);
    expect(noBaseline).toMatchObject({
      exclusion: 'no-reading-before',
      changeMgdl: null,
      levelMgdl: 150,
    });
    const [noOutcome] = buildMealEpisodes([m(T0)], [g(T0, 100), g(T0 + 59 * MIN, 150)]);
    expect(noOutcome).toMatchObject({ exclusion: 'no-reading-after', changeMgdl: null });
    const [afterSnack, dinner] = buildMealEpisodes(
      [m(T0 - 40 * MIN, 'SNACK'), m(T0)],
      [g(T0 - 5 * MIN, 140), after],
    );
    expect(afterSnack!.exclusion).toBe('next-meal-too-soon');
    expect(dinner!.exclusion).toBe('recent-earlier-meal');
  });

  it('uses the latest reading before eating, and counts one at the meal itself', () => {
    const [e] = buildMealEpisodes(
      [m(T0)],
      [g(T0 - 25 * MIN, 95), g(T0, 105), g(T0 + 1 * MIN, 300), g(T0 + 120 * MIN, 145)],
    );
    expect(e!.baselineMgdl).toBe(105);
    expect(e!.changeMgdl).toBe(40);
  });

  it('credits a reading to one meal only', () => {
    const second = T0 + 100 * MIN;
    const shared = g(T0 + 170 * MIN, 220);
    const [first, next] = buildMealEpisodes(
      [m(T0), m(second, 'SNACK')],
      [g(T0, 100), g(T0 + 70 * MIN, 140), g(second - 5 * MIN, 130), shared],
    );
    // 170 min after dinner, but 70 min after the snack: the snack's.
    expect(first!.levelMgdl).toBe((140 + 130) / 2);
    expect(first!.lastOutcomeAt!.getTime()).toBeLessThan(second);
    expect(next!.levelMgdl).toBe(220);
  });

  it('is stable when the same curve is sampled at 1, 5 and 15 minutes', () => {
    const changes = [1, 5, 15].map((step) => {
      const glucose: GlucosePoint[] = [];
      for (let t = -30; t <= 200; t += step) glucose.push(g(T0 + t * MIN, curve(t, 100)));
      return buildMealEpisodes([m(T0)], glucose)[0]!.changeMgdl!;
    });
    expect(Math.max(...changes) - Math.min(...changes)).toBeLessThan(2.5);
  });

  it('is not pulled toward a densely sampled stretch', () => {
    // Fifteen readings at 100 in one bin, one at 200 in another.
    const glucose = [g(T0, 100), g(T0 + 150 * MIN, 200)];
    for (let t = 60; t < 75; t++) glucose.push(g(T0 + t * MIN, 100));
    expect(buildMealEpisodes([m(T0)], glucose)[0]!.levelMgdl).toBe(150);
  });

  it('treats entries logged together as one sitting', () => {
    const episodes = buildMealEpisodes(
      [m(T0, 'SNACK', 10), m(T0 + 5 * MIN, 'DINNER', 40), m(T0 + 300 * MIN, 'SNACK', 5)],
      [g(T0, 100), g(T0 + 90 * MIN, 150)],
    );
    expect(episodes).toHaveLength(2);
    expect(episodes[0]).toMatchObject({ mealType: 'DINNER', carbsG: 50, changeMgdl: 50 });
    const [unknown] = buildMealEpisodes([m(T0, 'DINNER', 40), m(T0, 'DINNER', null)], []);
    expect(unknown!.carbsG).toBeNull();
  });

  it('accounts for every meal in its coverage', () => {
    const meals = [m(T0), m(T0 + 24 * 60 * MIN), m(T0 + 48 * 60 * MIN)];
    const coverage = episodeCoverage(
      buildMealEpisodes(meals, [
        g(T0, 100),
        g(T0 + 90 * MIN, 140),
        g(T0 + (24 * 60 + 90) * MIN, 1),
      ]),
    );
    const excluded = Object.values(coverage.excluded).reduce((a, b) => a + b, 0);
    expect(coverage).toMatchObject({ meals: 3, withChange: 1 });
    expect(coverage.withChange + excluded).toBe(coverage.meals);
  });

  it('ignores non-finite readings', () => {
    const [e] = buildMealEpisodes(
      [m(T0)],
      [g(T0 - 5 * MIN, 100), g(T0, NaN), g(T0 + 90 * MIN, 130)],
    );
    expect(e!.changeMgdl).toBe(30);
  });
});

describe('activityTiming', () => {
  const glucose = [g(T0, 100), g(T0 + 70 * MIN, 140), g(T0 + 160 * MIN, 120)];
  const [episode] = buildMealEpisodes([m(T0)], glucose);
  it.each([
    [-10, 'none'],
    [0, 'before-outcome'],
    [69, 'before-outcome'],
    [70, 'during-outcome'],
    [159, 'during-outcome'],
    [160, 'none'],
    [240, 'none'],
  ])('a walk %i min after dinner is %s', (minutes, expected) => {
    expect(activityTiming(episode!, [walk(T0 + minutes * MIN)])).toBe(expected);
  });
});

describe('pairComparable', () => {
  const dayKey = (d: Date) => d.toISOString().slice(0, 10);
  const episode = (day: number, baseline: number, change: number, extra = {}): MealEpisode => ({
    mealId: `p${seq++}`,
    startedAt: new Date(Date.UTC(2026, 0, day, 18)),
    mealType: 'DINNER',
    carbsG: 50,
    baselineMgdl: baseline,
    levelMgdl: baseline + change,
    changeMgdl: change,
    exclusion: null,
    firstOutcomeAt: null,
    lastOutcomeAt: null,
    baselineReadingId: null,
    outcomeReadings: [],
    ...extra,
  });

  it('refuses to compare meals that started from different places or are different meals', () => {
    expect(pairComparable([episode(1, 100, 10)], [episode(2, 119, 30)], { dayKey })).toEqual([]);
    expect(
      pairComparable([episode(1, 100, 10)], [episode(2, 100, 30, { mealType: 'LUNCH' })], {
        dayKey,
      }),
    ).toEqual([]);
  });

  it('spends each day once, so many meals on few days cannot inflate the pairs', () => {
    const a = Array.from({ length: 30 }, (_, i) => episode(1 + (i % 2), 100, 10));
    const b = Array.from({ length: 30 }, (_, i) => episode(3 + (i % 2), 100, 30));
    const pairs = pairComparable(a, b, { dayKey });
    expect(pairs).toHaveLength(2);
    expect(pairs.every((p) => p.difference === -20)).toBe(true);
  });

  it('keeps the sign when the second group is the smaller one', () => {
    const a = [episode(1, 100, 10), episode(2, 100, 10), episode(3, 100, 10)];
    const [pair] = pairComparable(a, [episode(4, 100, 30)], { dayKey });
    expect(pair!.difference).toBe(-20);
  });
});
