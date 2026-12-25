/**
 * Behaviour <-> glucose association analyses.
 *
 * Every function here returns a `Finding` (see lib/domain/evidence.ts) or
 * `null` when there isn't enough data. Statements are strictly
 * observational — "your average X was Y on days you did Z" — never
 * causal ("Z caused Y") and never prescriptive ("you should do Z").
 *
 * A recurring design choice: where an analysis compares groups of *days*
 * (activity, sleep, stress), we aggregate to one value per day before
 * running the test, rather than treating every raw reading as an
 * independent sample. Multiple readings from the same day are correlated
 * with each other (pseudoreplication), and per-day aggregation avoids
 * quietly inflating the apparent sample size / significance.
 *
 * Meal comparisons read from lib/analytics/meal-episodes.ts. Where there are
 * enough comparable meals with a reading before eating, they compare the
 * change from that reading between matched meals. Where there are not, they
 * still describe the levels, but a level cannot separate "started high" from
 * "went up", so a description never grades above an early signal.
 */
import { dayKeyInZone, weekdayInZone } from '@/lib/domain/time';
import { POST_MEAL_WINDOW_MIN } from '@/lib/domain/thresholds';
import {
  capEvidence,
  gradeComparisonEvidence,
  gradeEvidence,
  type EvidenceLevel,
  type Finding,
} from '@/lib/domain/evidence';
import type { AnalyticsInput, GlucosePoint, SleepPoint } from './types';
import { averageOf, differenceOf, stated, type Measured, type StatedFigure } from './figures';
import { formatChange, formatDelta, formatLevel } from './format';
import {
  activityTiming,
  buildMealEpisodes,
  carbBucketOf,
  episodeCoverage,
  glucoseIndex,
  lowerBound,
  pairComparable,
  type CarbBucket,
  type EpisodePair,
  type MealEpisode,
} from './meal-episodes';
import {
  cohensD,
  mean,
  pairedTTest,
  welchTTest,
  type PairedTTestResult,
  type WelchTTestResult,
} from './stats';

function isoDay(d: Date): string {
  return d.toISOString();
}

function periodBounds(input: AnalyticsInput): { periodStart: string; periodEnd: string } {
  return { periodStart: isoDay(input.periodStart), periodEnd: isoDay(input.periodEnd) };
}

/** A finding, with the source of every glucose number its statement quotes. */
export interface SourcedFinding extends Finding {
  figures: StatedFigure[];
}

const single = (id: string, value: number): Measured => ({ value, weights: new Map([[id, 1]]) });
const valuesOf = (items: readonly Measured[]) => items.map((item) => item.value);

/** Mean of readings with startMs <= takenAt <= endMs, or null when there are none. */
function windowMean(
  glucose: readonly GlucosePoint[],
  startMs: number,
  endMs: number,
): Measured | null {
  const { times, values, ids } = glucoseIndex(glucose);
  const inWindow: Measured[] = [];
  for (let i = lowerBound(times, startMs); i < times.length && times[i]! <= endMs; i++) {
    if (Number.isFinite(values[i]!)) inWindow.push(single(ids[i]!, values[i]!));
  }
  return averageOf(inWindow);
}

const levelOf = (episode: MealEpisode): Measured => ({
  value: episode.levelMgdl!,
  weights: new Map(episode.outcomeReadings.map(({ id, weight }) => [id, weight])),
});

/** Only for an episode with a measured change. */
const changeOf = (episode: MealEpisode): Measured =>
  differenceOf(levelOf(episode), single(episode.baselineReadingId!, episode.baselineMgdl!));

/**
 * Test, effect size and evidence grade for one two-group comparison. The
 * grade accounts for the smaller group and for whether the difference is
 * distinguishable from noise (see `gradeComparisonEvidence`).
 */
function compareGroups(
  a: readonly number[],
  b: readonly number[],
  analysis: string,
): { test: WelchTTestResult | null; d: number | null; evidenceLevel: EvidenceLevel } {
  const test = welchTTest(a, b);
  const d = cohensD(a, b);
  const evidenceLevel = gradeComparisonEvidence(
    { nA: a.length, nB: b.length, pValue: test?.pValue ?? null, effectSize: d },
    analysis,
  );
  return { test, d, evidenceLevel };
}

/** The metrics every comparison finding reports about its test. */
function testMetrics(test: WelchTTestResult | null, d: number | null) {
  return {
    welchT: test?.t ?? null,
    welchPValue: test?.pValue ?? null,
    differenceCiLowMgdl: test?.ciLow ?? null,
    differenceCiHighMgdl: test?.ciHigh ?? null,
    cohensD: d,
  };
}

/**
 * Grade a matched comparison. `2 × pairs` is the number of meals behind it, and
 * each pair spends its own days (see `pairComparable`), so that is also a cap
 * on independent support however densely a sensor sampled.
 */
function gradePairs(
  pairs: readonly EpisodePair[],
  analysis: string,
): { test: PairedTTestResult | null; evidenceLevel: EvidenceLevel } {
  const test = pairedTTest(pairs.map((p) => p.difference));
  const evidenceLevel = gradeComparisonEvidence(
    {
      nA: pairs.length,
      nB: pairs.length,
      pValue: test?.pValue ?? null,
      effectSize: test?.effectSize ?? null,
    },
    analysis,
  );
  return { test, evidenceLevel };
}

/** A description of levels can be an early signal at most (see the file header). */
const atMostEarly = (level: EvidenceLevel): EvidenceLevel => capEvidence(level, 'EARLY');

/** How many of these meals could be measured from a starting reading, and why the rest could not. */
function coverageMetrics(episodes: readonly MealEpisode[]) {
  const { meals, withChange, excluded } = episodeCoverage(episodes);
  return {
    mealsConsidered: meals,
    mealsWithMeasuredChange: withChange,
    excludedNoReadingBefore: excluded['no-reading-before'],
    excludedNoReadingAfter: excluded['no-reading-after'],
    excludedEarlierMealTooRecent: excluded['recent-earlier-meal'],
    excludedNextMealTooSoon: excluded['next-meal-too-soon'],
  };
}

function pairMetrics(pairs: readonly EpisodePair[], test: PairedTTestResult | null) {
  return {
    matchedPairs: pairs.length,
    matchedDifferenceMgdl: mean(pairs.map((p) => p.difference)),
    matchedPValue: test?.pValue ?? null,
    matchedEffectSize: test?.effectSize ?? null,
    matchedCiLowMgdl: test?.ciLow ?? null,
    matchedCiHighMgdl: test?.ciHigh ?? null,
  };
}

const LEVEL_ONLY_CAVEAT =
  'This compares levels, not change, because too few comparable meals had a reading in the 30 minutes before eating. A higher level can simply mean starting higher.';

const levelsOf = (episodes: readonly MealEpisode[]) => episodes.map((e) => e.levelMgdl!);
const changesOf = (episodes: readonly MealEpisode[]) =>
  episodes.flatMap((e) => (e.changeMgdl === null ? [] : [e.changeMgdl]));

/**
 * Post-meal glucose response grouped by how many carbs the meal contained.
 * One sample per meal, not one per reading.
 */
export function postMealResponseByCarbBucket(input: AnalyticsInput): SourcedFinding | null {
  const withCarbs = buildMealEpisodes(input.meals, input.glucose).filter((e) => e.carbsG !== null);
  const buckets: Record<CarbBucket, MealEpisode[]> = { low: [], medium: [], high: [] };
  for (const episode of withCarbs) {
    if (episode.levelMgdl !== null) buckets[carbBucketOf(episode.carbsG!)].push(episode);
  }
  const totalN = buckets.low.length + buckets.medium.length + buckets.high.length;
  if (gradeEvidence(totalN, 'association') === 'INSUFFICIENT') return null;
  if (buckets.low.length < 2 && buckets.high.length < 2) return null;

  const lowAvg = mean(levelsOf(buckets.low));
  const medAvg = mean(levelsOf(buckets.medium));
  const highAvg = mean(levelsOf(buckets.high));

  const pairs = pairComparable(buckets.high, buckets.low, {
    dayKey: (d) => dayKey(d, input.timezone),
  });
  const matched = gradePairs(pairs, 'association');
  // The descriptive gate above already passed, so the finding exists; matching
  // only decides whether it can say more than "these were the levels". A
  // too-small matched set falls back to the description rather than returning
  // null: more data must never remove a finding.
  const useMatched = matched.evidenceLevel !== 'INSUFFICIENT';
  const evidenceLevel: EvidenceLevel = useMatched ? matched.evidenceLevel : 'EARLY';
  const { test, d } = compareGroups(levelsOf(buckets.high), levelsOf(buckets.low), 'association');

  const unit = input.displayUnit;
  const figures: StatedFigure[] = [];
  /** Formats a number for the statement and keeps its source, in one step so neither can be forgotten. */
  const quote = (label: string, episodes: readonly MealEpisode[], of: 'level' | 'change') => {
    const measured = averageOf(episodes.map(of === 'level' ? levelOf : changeOf))!;
    const text = (of === 'level' ? formatLevel : formatChange)(measured.value, unit);
    figures.push(stated(label, text, measured, episodes.length));
    return text;
  };

  const lowChange = mean(changesOf(buckets.low));
  const highChange = mean(changesOf(buckets.high));
  let statement: string;
  if (useMatched) {
    const higher = quote(
      'change after higher-carb meals',
      pairs.map((p) => p.a),
      'change',
    );
    const lower = quote(
      'change after lower-carb meals',
      pairs.map((p) => p.b),
      'change',
    );
    statement = `Across ${pairs.length} pairs of comparable meals (same meal type, similar glucose before eating), your glucose changed by ${higher} after higher-carb meals (60g+) and ${lower} after lower-carb meals (<30g), measured from just before eating.`;
  } else {
    const parts = (
      [
        ['low', 'lower-carb meals (<30g', ' 1-3h after eating'],
        ['medium', 'medium-carb meals (30-60g', ''],
        ['high', 'higher-carb meals (60g+', ''],
      ] as const
    ).flatMap(([bucket, name, when]) => {
      const meals = buckets[bucket];
      if (meals.length === 0) return [];
      const level = quote(`level after ${bucket}-carb meals`, meals, 'level');
      return [`${name}, n=${meals.length}) averaged ${level}${when}`];
    });
    statement = `In your logs, ${parts.join('; ')}.`;
  }

  return {
    id: `post-meal-carb-bucket:${periodBounds(input).periodStart}:${periodBounds(input).periodEnd}`,
    kind: 'post-meal-carb-bucket',
    statement,
    sampleSize: useMatched ? pairs.length * 2 : totalN,
    figures,
    evidenceLevel,
    source: 'STATISTICAL',
    metrics: {
      comparedOn: useMatched
        ? 'change from before the meal, matched meals'
        : 'level after the meal',
      ...pairMetrics(pairs, matched.test),
      lowChangeMgdl: lowChange,
      highChangeMgdl: highChange,
      ...coverageMetrics(withCarbs),
      lowAvgMgdl: lowAvg,
      mediumAvgMgdl: medAvg,
      highAvgMgdl: highAvg,
      lowN: buckets.low.length,
      mediumN: buckets.medium.length,
      highN: buckets.high.length,
      ...(useMatched ? {} : testMetrics(test, d)),
    },
    basis: useMatched
      ? `Meals with a logged carb amount and a reading before eating. Each higher-carb meal is matched with a lower-carb meal of the same type that started within 1 mmol/L (18 mg/dL), using each day once. The response is the average ${POST_MEAL_WINDOW_MIN.start}-${POST_MEAL_WINDOW_MIN.end} minutes after eating, up to the next meal, minus the reading before.`
      : `Meals with a logged carb amount, compared against your glucose readings ${POST_MEAL_WINDOW_MIN.start}-${POST_MEAL_WINDOW_MIN.end} minutes afterward and before the next meal, one average per meal.`,
    ...periodBounds(input),
    caveats: [
      ...(useMatched ? [] : [LEVEL_ONLY_CAVEAT]),
      'Carb estimates you log may not exactly match what was eaten.',
      'Other things eaten or done around the same meal were not accounted for.',
    ],
  };
}

/** Local calendar-day key that a Date falls on. */
function dayKey(d: Date, tz: string): string {
  return dayKeyInZone(d, tz);
}

/**
 * Post-dinner glucose on days you logged activity after dinner vs days you
 * did not. Activity counts only if it started before the first reading it is
 * compared against: a walk at 20:30 cannot be credited for a reading at 20:00.
 * When it started part-way through the readings, the dinner is left out of
 * both groups.
 */
export function postDinnerActivityComparison(input: AnalyticsInput): SourcedFinding | null {
  const dinners = new Map<string, MealEpisode>(); // dayKey -> last dinner that day
  for (const episode of buildMealEpisodes(input.meals, input.glucose)) {
    if (episode.mealType !== 'DINNER') continue;
    dinners.set(dayKey(episode.startedAt, input.timezone), episode); // episodes are in time order
  }
  const all = [...dinners.values()];

  const withActivity: MealEpisode[] = [];
  const withoutActivity: MealEpisode[] = [];
  let ambiguous = 0;
  for (const dinner of all) {
    if (dinner.levelMgdl === null) continue;
    const timing = activityTiming(dinner, input.exercise);
    if (timing === 'during-outcome') ambiguous += 1;
    else (timing === 'before-outcome' ? withActivity : withoutActivity).push(dinner);
  }

  // Two dinners with no carb amount are not known to be alike, so neither can
  // be matched. They still count in the description of levels.
  const withCarbs = (e: MealEpisode) => e.carbsG !== null;
  const pairs = pairComparable(withActivity.filter(withCarbs), withoutActivity.filter(withCarbs), {
    dayKey: (d) => dayKey(d, input.timezone),
    band: (e) => carbBucketOf(e.carbsG!),
  });
  const matched = gradePairs(pairs, 'comparison');
  const levels = compareGroups(levelsOf(withoutActivity), levelsOf(withActivity), 'comparison');
  const useMatched = matched.evidenceLevel !== 'INSUFFICIENT';
  if (!useMatched && levels.evidenceLevel === 'INSUFFICIENT') return null;

  const avgWith = mean(levelsOf(withActivity));
  const avgWithout = mean(levelsOf(withoutActivity));
  const n = `n=${withActivity.length} active days vs n=${withoutActivity.length} other days`;

  const unit = input.displayUnit;
  const figures: StatedFigure[] = [];
  let statement: string;
  if (useMatched) {
    const quote = (label: string, episodes: readonly MealEpisode[]) => {
      const change = averageOf(episodes.map(changeOf))!;
      const text = formatChange(change.value, unit);
      figures.push(stated(label, text, change, episodes.length));
      return text;
    };
    const changeWith = quote(
      'change on active days',
      pairs.map((p) => p.a),
    );
    const changeWithout = quote(
      'change on other days',
      pairs.map((p) => p.b),
    );
    statement = `Across ${pairs.length} pairs of comparable dinners (the same carb range and similar glucose before eating), your glucose changed by ${changeWith} on days you logged activity soon after dinner and ${changeWithout} on days you did not, measured from just before eating.`;
  } else {
    // Both groups have dinners here: a comparison with an empty one is INSUFFICIENT.
    const gap = differenceOf(
      averageOf(withoutActivity.map(levelOf))!,
      averageOf(withActivity.map(levelOf))!,
    );
    const text = formatDelta(gap.value, unit);
    const smaller = Math.min(withActivity.length, withoutActivity.length);
    figures.push(stated('difference between active and other days', text, gap, smaller));
    // "0 mg/dL higher" would name a direction the number does not have.
    statement =
      Number.parseFloat(text) === 0
        ? `Your average post-dinner reading was about the same on days you logged activity after dinner as on other days, a difference of ${text} (${n}).`
        : `Your average post-dinner reading was ${text} ${gap.value > 0 ? 'lower' : 'higher'} on days you logged activity after dinner (${n}).`;
  }

  return {
    id: `post-dinner-activity:${periodBounds(input).periodStart}:${periodBounds(input).periodEnd}`,
    kind: 'post-dinner-activity',
    statement,
    sampleSize: useMatched ? pairs.length * 2 : withActivity.length + withoutActivity.length,
    figures,
    evidenceLevel: useMatched ? matched.evidenceLevel : atMostEarly(levels.evidenceLevel),
    source: 'STATISTICAL',
    metrics: {
      comparedOn: useMatched
        ? 'change from before the meal, matched meals'
        : 'level after the meal',
      ...pairMetrics(pairs, matched.test),
      ...coverageMetrics(all),
      excludedActivityDuringReadings: ambiguous,
      avgWithActivityMgdl: avgWith,
      avgWithoutActivityMgdl: avgWithout,
      nWithActivity: withActivity.length,
      nWithoutActivity: withoutActivity.length,
      ...(useMatched ? {} : testMetrics(levels.test, levels.d)),
    },
    basis: useMatched
      ? 'Your last logged dinner each day, with a carb amount and a reading before eating. Each active day is matched with an inactive day in the same carb range (under 30 g, 30 to 60 g, 60 g or more) and with a starting reading within 1 mmol/L (18 mg/dL), using each day once. Activity counts only if it started before the first reading 1 to 3 hours after dinner.'
      : 'Days with a logged dinner, comparing your average post-dinner glucose (60-180 min after) on days with vs without a logged activity that started between dinner and the first of those readings.',
    ...periodBounds(input),
    caveats: [
      ...(useMatched ? [] : [LEVEL_ONLY_CAVEAT]),
      'These days may differ in other ways that were not recorded (what was eaten, sleep, stress).',
      'Only logged activity is counted. Unlogged activity is treated as none.',
    ],
  };
}

const MORNING_MS = 6 * 60 * 60_000;

/**
 * The sleeps to compare, with no reading in the morning of two of them.
 *
 * A nap, or a night an older import stored as several stages, ends near the
 * same readings as the night itself, and counting each would make one reading
 * look like several independent mornings. So: the longest sleep of each waking
 * day, and of those, only ones whose mornings do not meet, longest first. The
 * second step matters around midnight, where two parts of one night can end on
 * different dates.
 */
function separateNights(input: AnalyticsInput): SleepPoint[] {
  const longest = new Map<string, SleepPoint>();
  for (const s of input.sleep) {
    const key = dayKey(s.endedAt, input.timezone);
    if (s.durationMin > (longest.get(key)?.durationMin ?? 0)) longest.set(key, s);
  }
  // At most one sleep per date is left, and mornings are shorter than a day, so
  // only the dates on either side can clash.
  const DAY_MS = 24 * 60 * 60_000;
  const kept = new Map<number, number[]>();
  const nights: SleepPoint[] = [];
  for (const s of [...longest.values()].sort((a, b) => b.durationMin - a.durationMin)) {
    const wake = s.endedAt.getTime();
    const day = Math.floor(wake / DAY_MS);
    const nearby = [day - 1, day, day + 1].flatMap((d) => kept.get(d) ?? []);
    if (nearby.some((other) => Math.abs(other - wake) <= MORNING_MS)) continue;
    kept.set(day, [...(kept.get(day) ?? []), wake]);
    nights.push(s);
  }
  return nights;
}

/** Readings after nights of short (<6h) vs adequate (>=7h) sleep, using the morning glucose average that follows. */
export function sleepDurationComparison(input: AnalyticsInput): SourcedFinding | null {
  const shortDayAverages: Measured[] = [];
  const adequateDayAverages: Measured[] = [];

  for (const s of separateNights(input)) {
    const hours = s.durationMin / 60;
    if (hours >= 6 && hours < 7) continue; // ambiguous middle band, excluded for a cleaner comparison
    const morningStart = s.endedAt.getTime();
    const avg = windowMean(input.glucose, morningStart, morningStart + MORNING_MS);
    if (avg === null) continue;
    (hours < 6 ? shortDayAverages : adequateDayAverages).push(avg);
  }

  const totalN = shortDayAverages.length + adequateDayAverages.length;
  const { test, d, evidenceLevel } = compareGroups(
    valuesOf(shortDayAverages),
    valuesOf(adequateDayAverages),
    'comparison',
  );
  if (evidenceLevel === 'INSUFFICIENT') return null;
  const avgShort = averageOf(shortDayAverages)!;
  const avgAdequate = averageOf(adequateDayAverages)!;
  const textA = formatLevel(avgShort.value, input.displayUnit);
  const textB = formatLevel(avgAdequate.value, input.displayUnit);

  return {
    id: `sleep-duration:${periodBounds(input).periodStart}:${periodBounds(input).periodEnd}`,
    kind: 'sleep-duration',
    statement: `Your average glucose in the morning after under 6 hours of sleep was ${textA} (n=${shortDayAverages.length}), vs ${textB} after 7+ hours (n=${adequateDayAverages.length}).`,
    sampleSize: totalN,
    figures: [
      stated('mornings after under 6 hours of sleep', textA, avgShort, shortDayAverages.length),
      stated('mornings after 7 or more hours', textB, avgAdequate, adequateDayAverages.length),
    ],
    evidenceLevel,
    source: 'STATISTICAL',
    metrics: {
      avgAfterShortSleepMgdl: avgShort.value,
      avgAfterAdequateSleepMgdl: avgAdequate.value,
      nShort: shortDayAverages.length,
      nAdequate: adequateDayAverages.length,
      ...testMetrics(test, d),
    },
    basis:
      'Nights with a logged sleep session, one per morning, comparing your average glucose in the 6 hours after waking on nights under 6h sleep vs nights of 7h or more.',
    ...periodBounds(input),
    caveats: [
      'Sleep duration is self-logged and may not reflect actual sleep quality.',
      'These mornings may differ in other ways that were not recorded.',
    ],
  };
}

/** Fasting-context readings on weekdays vs weekends (local time). */
export function fastingWeekdayVsWeekend(input: AnalyticsInput): SourcedFinding | null {
  const weekday: Measured[] = [];
  const weekend: Measured[] = [];
  for (const g of input.glucose) {
    if (g.context !== 'FASTING') continue;
    const wd = weekdayInZone(g.takenAt, input.timezone);
    (wd === 0 || wd === 6 ? weekend : weekday).push(single(g.id, g.valueMgdl));
  }
  const totalN = weekday.length + weekend.length;
  const { test, d, evidenceLevel } = compareGroups(
    valuesOf(weekend),
    valuesOf(weekday),
    'comparison',
  );
  if (evidenceLevel === 'INSUFFICIENT') return null;
  const avgWeekday = averageOf(weekday)!;
  const avgWeekend = averageOf(weekend)!;
  const textA = formatLevel(avgWeekday.value, input.displayUnit);
  const textB = formatLevel(avgWeekend.value, input.displayUnit);

  return {
    id: `fasting-weekday-weekend:${periodBounds(input).periodStart}:${periodBounds(input).periodEnd}`,
    kind: 'fasting-weekday-weekend',
    statement: `Your average fasting reading was ${textA} on weekdays (n=${weekday.length}) vs ${textB} on weekends (n=${weekend.length}).`,
    sampleSize: totalN,
    figures: [
      stated('fasting on weekdays', textA, avgWeekday, weekday.length),
      stated('fasting on weekends', textB, avgWeekend, weekend.length),
    ],
    evidenceLevel,
    source: 'STATISTICAL',
    metrics: {
      avgWeekdayMgdl: avgWeekday.value,
      avgWeekendMgdl: avgWeekend.value,
      nWeekday: weekday.length,
      nWeekend: weekend.length,
      ...testMetrics(test, d),
    },
    basis:
      'Readings you logged with a "Fasting" context, split by whether the local day was a weekday or weekend day.',
    ...periodBounds(input),
    caveats: [
      'Weekday and weekend routines (meals, sleep timing, activity) commonly differ in ways that were not recorded.',
    ],
  };
}

/** Days classified as high-stress vs low-stress (from logged mood entries) compared on average glucose that day. */
export function stressComparison(input: AnalyticsInput): SourcedFinding | null {
  const stressByDay = new Map<string, number[]>();
  for (const m of input.moods) {
    if (m.stress === null) continue;
    const key = dayKey(m.takenAt, input.timezone);
    const arr = stressByDay.get(key) ?? [];
    arr.push(m.stress);
    stressByDay.set(key, arr);
  }

  const glucoseByDay = new Map<string, Measured[]>();
  for (const g of input.glucose) {
    const key = dayKey(g.takenAt, input.timezone);
    const arr = glucoseByDay.get(key) ?? [];
    arr.push(single(g.id, g.valueMgdl));
    glucoseByDay.set(key, arr);
  }

  const highStressDayAverages: Measured[] = [];
  const lowStressDayAverages: Measured[] = [];
  for (const [key, stressValues] of stressByDay) {
    const avgStress = mean(stressValues);
    if (avgStress === null) continue;
    const glucoseValues = glucoseByDay.get(key);
    const avgGlucose = glucoseValues ? averageOf(glucoseValues) : null;
    if (avgGlucose === null) continue;
    if (avgStress >= 4) highStressDayAverages.push(avgGlucose);
    else if (avgStress <= 2) lowStressDayAverages.push(avgGlucose);
  }

  const totalN = highStressDayAverages.length + lowStressDayAverages.length;
  const { test, d, evidenceLevel } = compareGroups(
    valuesOf(highStressDayAverages),
    valuesOf(lowStressDayAverages),
    'comparison',
  );
  if (evidenceLevel === 'INSUFFICIENT') return null;
  const avgHigh = averageOf(highStressDayAverages)!;
  const avgLow = averageOf(lowStressDayAverages)!;
  const textA = formatLevel(avgHigh.value, input.displayUnit);
  const textB = formatLevel(avgLow.value, input.displayUnit);

  return {
    id: `stress:${periodBounds(input).periodStart}:${periodBounds(input).periodEnd}`,
    kind: 'stress',
    statement: `Your average glucose was ${textA} on days you logged higher stress (n=${highStressDayAverages.length}), vs ${textB} on lower-stress days (n=${lowStressDayAverages.length}).`,
    sampleSize: totalN,
    figures: [
      stated('higher-stress days', textA, avgHigh, highStressDayAverages.length),
      stated('lower-stress days', textB, avgLow, lowStressDayAverages.length),
    ],
    evidenceLevel,
    source: 'STATISTICAL',
    metrics: {
      avgHighStressMgdl: avgHigh.value,
      avgLowStressMgdl: avgLow.value,
      nHighStress: highStressDayAverages.length,
      nLowStress: lowStressDayAverages.length,
      ...testMetrics(test, d),
    },
    basis:
      'Days with a logged mood/stress entry (stress 1-5), comparing your average glucose that day on high-stress days (4-5) vs low-stress days (1-2).',
    ...periodBounds(input),
    caveats: [
      'Stress is self-rated and days may differ in other unrecorded ways (sleep, meals, activity).',
      'Only one stress rating scale (1-5) is used; days with mid-range stress (3) are excluded from this comparison.',
    ],
  };
}

/** Runs every association analysis and returns only the non-null Findings. */
export function runAssociations(input: AnalyticsInput): SourcedFinding[] {
  const findings = [
    postMealResponseByCarbBucket(input),
    postDinnerActivityComparison(input),
    sleepDurationComparison(input),
    fastingWeekdayVsWeekend(input),
    stressComparison(input),
  ];
  return findings.filter((f): f is SourcedFinding => f !== null);
}
