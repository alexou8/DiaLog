/**
 * Meal episodes: what glucose did after each meal, relative to where it
 * started, with an explicit reason whenever that cannot be measured.
 *
 * Every meal-level analysis (associations, factor rankings, personal
 * experiments) reads from here, so they cannot disagree about which reading
 * belongs to which meal. The rules, and the mistake each one closes:
 *
 *   - Change, not level. The response is measured from the last reading in the
 *     30 minutes before eating. Comparing levels let a high starting point
 *     pass for a big response.
 *   - One reading, one meal. The window that follows a meal is cut at the next
 *     meal, so a reading after a second meal is never credited to the first.
 *   - One value per meal however often a sensor samples. Readings are averaged
 *     into fixed 15-minute bins first, then across bins, so a 1-minute CGM and
 *     a 5-minute CGM drawing the same curve give the same answer.
 *   - Cause cannot follow effect. Activity counts only if it started before
 *     the first reading it is being compared against.
 *
 * Pure: no database, no clock.
 */
import { POST_MEAL_WINDOW_MIN } from '@/lib/domain/thresholds';
import type { ExercisePoint, GlucosePoint, MealPoint, MealType } from './types';

const MINUTE_MS = 60_000;

/** The conventions above, in one place so the docs and the UI can quote them. */
export const MEAL_EPISODE_RULES = {
  /** A baseline reading must be at most this long before the meal. */
  baselineMaxAgeMin: 30,
  outcomeStartMin: POST_MEAL_WINDOW_MIN.start,
  outcomeEndMin: POST_MEAL_WINDOW_MIN.end,
  binMin: 15,
  /** Entries this close to the first one are the same sitting (dinner, then dessert). */
  sameSittingMin: 15,
  /**
   * With another meal this recent, the "before" reading is still climbing from
   * that one, so it is not a starting point.
   */
  minGapBeforeMin: 60,
} as const;

export type EpisodeExclusion =
  | 'no-reading-before'
  | 'recent-earlier-meal'
  | 'no-reading-after'
  | 'next-meal-too-soon';

export const EPISODE_EXCLUSION_LABELS: Record<EpisodeExclusion, string> = {
  'no-reading-before': 'no reading in the 30 minutes before eating',
  'recent-earlier-meal': 'another meal in the hour before',
  'no-reading-after': 'no reading 1 to 3 hours after eating',
  'next-meal-too-soon': 'another meal before the first reading afterwards',
};

/**
 * `during` means the activity began after the first outcome reading but before
 * the last. Part of the outcome came before it and part after, so the meal
 * belongs in neither the "active" nor the "not active" group.
 */
export type ActivityTiming = 'before-outcome' | 'during-outcome' | 'none';

export interface MealEpisode {
  /** Id of the first entry in the sitting. */
  mealId: string;
  startedAt: Date;
  mealType: MealType;
  /** Total for the sitting; null when any entry in it has no carb amount. */
  carbsG: number | null;
  baselineMgdl: number | null;
  /** Mean of the 15-minute bins 60-180 min after eating, cut at the next meal. */
  levelMgdl: number | null;
  /** `levelMgdl - baselineMgdl`; null whenever `exclusion` is set. */
  changeMgdl: number | null;
  /** Why there is no change to report, or null when there is one. */
  exclusion: EpisodeExclusion | null;
  /** First and last reading behind `levelMgdl`. */
  firstOutcomeAt: Date | null;
  lastOutcomeAt: Date | null;
  /** The reading behind `baselineMgdl`, and each reading's share of `levelMgdl`. */
  baselineReadingId: string | null;
  outcomeReadings: readonly { id: string; weight: number }[];
}

export interface EpisodeCoverage {
  meals: number;
  /** Meals with a measured change from baseline. */
  withChange: number;
  excluded: Record<EpisodeExclusion, number>;
}

interface GlucoseTimeIndex {
  /** Epoch ms, ascending. */
  times: Float64Array;
  values: Float64Array;
  ids: string[];
}

/**
 * Glucose sorted by time once per input array, so a window lookup is a
 * binary search instead of a scan. The old per-meal `glucose.filter(...)`
 * made the post-meal and sleep analyses O(events × readings): ~9.4M
 * comparisons plus an array allocation per event over 90 days of CGM.
 * Cached by array identity because several analyses ask about the same input.
 */
const glucoseIndexCache = new WeakMap<readonly GlucosePoint[], GlucoseTimeIndex>();

export function glucoseIndex(glucose: readonly GlucosePoint[]): GlucoseTimeIndex {
  const cached = glucoseIndexCache.get(glucose);
  if (cached) return cached;
  let sorted = true;
  for (let i = 1; i < glucose.length; i++) {
    if (glucose[i]!.takenAt.getTime() < glucose[i - 1]!.takenAt.getTime()) {
      sorted = false;
      break;
    }
  }
  // The database returns readings ascending, but other callers may not.
  const ordered = sorted
    ? glucose
    : [...glucose].sort((a, b) => a.takenAt.getTime() - b.takenAt.getTime());
  const index: GlucoseTimeIndex = {
    times: new Float64Array(ordered.length),
    values: new Float64Array(ordered.length),
    ids: ordered.map((g) => g.id),
  };
  ordered.forEach((g, i) => {
    index.times[i] = g.takenAt.getTime();
    index.values[i] = g.valueMgdl;
  });
  glucoseIndexCache.set(glucose, index);
  return index;
}

/** First index whose time is >= `t`. */
export function lowerBound(times: Float64Array, t: number): number {
  let lo = 0;
  let hi = times.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (times[mid]! < t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

interface Sitting {
  first: MealPoint;
  startMs: number;
  mealType: MealType;
  carbsG: number | null;
}

/**
 * Collapse entries logged within a few minutes of each other into one sitting.
 * Quick-log saves "pasta" and "salad" as two meals at the same minute; treated
 * separately, the second would cut the first one's window to nothing.
 */
function toSittings(meals: readonly MealPoint[]): Sitting[] {
  const ordered = [...meals].sort((a, b) => a.takenAt.getTime() - b.takenAt.getTime());
  const sittings: Sitting[] = [];
  for (const meal of ordered) {
    const at = meal.takenAt.getTime();
    const carbs = meal.carbsG !== null && Number.isFinite(meal.carbsG) ? meal.carbsG : null;
    const current = sittings[sittings.length - 1];
    if (current && at - current.startMs <= MEAL_EPISODE_RULES.sameSittingMin * MINUTE_MS) {
      current.carbsG = current.carbsG === null || carbs === null ? null : current.carbsG + carbs;
      // "Snack" next to "Dinner" is part of dinner, whichever was logged first.
      if (current.mealType === 'SNACK' || current.mealType === 'OTHER') {
        current.mealType = meal.mealType;
      }
      continue;
    }
    sittings.push({ first: meal, startMs: at, mealType: meal.mealType, carbsG: carbs });
  }
  return sittings;
}

/** One episode per sitting, in time order. */
export function buildMealEpisodes(
  meals: readonly MealPoint[],
  glucose: readonly GlucosePoint[],
): MealEpisode[] {
  const rules = MEAL_EPISODE_RULES;
  const { times, values, ids } = glucoseIndex(glucose);
  const sittings = toSittings(meals);

  return sittings.map((sitting, i) => {
    const start = sitting.startMs;
    const previous = sittings[i - 1];
    const next = sittings[i + 1];

    // Baseline: the latest usable reading up to and including the first bite.
    let baselineMgdl: number | null = null;
    let baselineReadingId: string | null = null;
    const oldest = start - rules.baselineMaxAgeMin * MINUTE_MS;
    for (let j = lowerBound(times, start + 1) - 1; j >= 0 && times[j]! >= oldest; j--) {
      if (Number.isFinite(values[j]!)) {
        baselineMgdl = values[j]!;
        baselineReadingId = ids[j]!;
        break;
      }
    }

    const windowStart = start + rules.outcomeStartMin * MINUTE_MS;
    const windowEnd = start + rules.outcomeEndMin * MINUTE_MS;
    const bins = Math.round((rules.outcomeEndMin - rules.outcomeStartMin) / rules.binMin);
    const sums = new Array<number>(bins).fill(0);
    const counts = new Array<number>(bins).fill(0);
    const inWindow: { id: string; bin: number }[] = [];
    let firstOutcome: number | null = null;
    let lastOutcome: number | null = null;
    let readingAfterNextMeal = false;
    for (let j = lowerBound(times, windowStart); j < times.length && times[j]! <= windowEnd; j++) {
      const at = times[j]!;
      if (!Number.isFinite(values[j]!)) continue;
      if (next && at >= next.startMs) {
        readingAfterNextMeal = true;
        break;
      }
      // The window is closed at 180 min, so that instant joins the last bin.
      const bin = Math.min(bins - 1, Math.floor((at - windowStart) / (rules.binMin * MINUTE_MS)));
      sums[bin]! += values[j]!;
      counts[bin]! += 1;
      inWindow.push({ id: ids[j]!, bin });
      firstOutcome ??= at;
      lastOutcome = at;
    }
    let total = 0;
    let filled = 0;
    for (let b = 0; b < bins; b++) {
      if (counts[b]! === 0) continue;
      total += sums[b]! / counts[b]!;
      filled += 1;
    }
    const levelMgdl = filled === 0 ? null : total / filled;

    let exclusion: EpisodeExclusion | null = null;
    if (levelMgdl === null) {
      exclusion = readingAfterNextMeal ? 'next-meal-too-soon' : 'no-reading-after';
    } else if (baselineMgdl === null) {
      exclusion = 'no-reading-before';
    } else if (previous && start - previous.startMs < rules.minGapBeforeMin * MINUTE_MS) {
      exclusion = 'recent-earlier-meal';
    }

    return {
      mealId: sitting.first.id,
      startedAt: sitting.first.takenAt,
      mealType: sitting.mealType,
      carbsG: sitting.carbsG,
      baselineMgdl,
      levelMgdl,
      changeMgdl: exclusion === null ? levelMgdl! - baselineMgdl! : null,
      exclusion,
      firstOutcomeAt: firstOutcome === null ? null : new Date(firstOutcome),
      lastOutcomeAt: lastOutcome === null ? null : new Date(lastOutcome),
      baselineReadingId,
      outcomeReadings: inWindow.map(({ id, bin }) => ({ id, weight: 1 / (filled * counts[bin]!) })),
    };
  });
}

export function episodeCoverage(episodes: readonly MealEpisode[]): EpisodeCoverage {
  const excluded: Record<EpisodeExclusion, number> = {
    'no-reading-before': 0,
    'recent-earlier-meal': 0,
    'no-reading-after': 0,
    'next-meal-too-soon': 0,
  };
  for (const e of episodes) if (e.exclusion) excluded[e.exclusion] += 1;
  return {
    meals: episodes.length,
    withChange: episodes.filter((e) => e.changeMgdl !== null).length,
    excluded,
  };
}

/** When activity after this meal began, relative to the readings that measure it. */
export function activityTiming(
  episode: MealEpisode,
  exercise: readonly ExercisePoint[],
): ActivityTiming {
  if (!episode.firstOutcomeAt || !episode.lastOutcomeAt) return 'none';
  const start = episode.startedAt.getTime();
  const first = episode.firstOutcomeAt.getTime();
  const last = episode.lastOutcomeAt.getTime();
  let timing: ActivityTiming = 'none';
  for (const e of exercise) {
    const at = e.takenAt.getTime();
    if (at < start) continue;
    if (at < first) return 'before-outcome';
    if (at < last) timing = 'during-outcome';
  }
  return timing;
}

export type CarbBucket = 'low' | 'medium' | 'high';

export function carbBucketOf(carbsG: number): CarbBucket {
  if (carbsG < 30) return 'low';
  if (carbsG < 60) return 'medium';
  return 'high';
}

/** Two meals started from a similar place when their baselines are this close (1 mmol/L). */
export const COMPARABLE_BASELINE_MGDL = 18;

export interface EpisodePair {
  a: MealEpisode;
  b: MealEpisode;
  /** `a.changeMgdl - b.changeMgdl` */
  difference: number;
}

/**
 * Pair each meal in `groupA` with the most similar unused meal in `groupB`:
 * same meal type, equal `band`, and a baseline within COMPARABLE_BASELINE_MGDL.
 *
 * A calendar day is spent once. Meals on the same day share sleep, stress and
 * sensor drift, so letting one day into several pairs would count it as
 * several independent observations; with days disjoint, a paired test over the
 * differences is already blocked by day. (Both halves of one pair may come
 * from the same day; that is the best match there is.)
 *
 * Greedy and deterministic: the smaller group in time order, nearest baseline
 * first, nearest in time on a tie.
 */
export function pairComparable(
  groupA: readonly MealEpisode[],
  groupB: readonly MealEpisode[],
  options: { dayKey: (d: Date) => string; band?: (e: MealEpisode) => string },
): EpisodePair[] {
  const band = options.band ?? (() => '');
  const usable = (group: readonly MealEpisode[]) =>
    group
      .filter((e) => e.changeMgdl !== null)
      .map((episode) => ({
        episode,
        day: options.dayKey(episode.startedAt),
        band: band(episode),
        at: episode.startedAt.getTime(),
      }))
      .sort((x, y) => x.at - y.at);
  const a = usable(groupA);
  const b = usable(groupB);
  const swap = b.length < a.length;
  const [from, to] = swap ? [b, a] : [a, b];
  const usedDays = new Set<string>();
  const pairs: EpisodePair[] = [];

  for (const candidate of from) {
    if (usedDays.has(candidate.day)) continue;
    let best: (typeof to)[number] | null = null;
    let bestGap = Infinity;
    let bestLag = Infinity;
    for (const other of to) {
      if (usedDays.has(other.day)) continue;
      if (other.episode.mealType !== candidate.episode.mealType) continue;
      if (other.band !== candidate.band) continue;
      const gap = Math.abs(other.episode.baselineMgdl! - candidate.episode.baselineMgdl!);
      if (gap > COMPARABLE_BASELINE_MGDL) continue;
      const lag = Math.abs(other.at - candidate.at);
      if (gap < bestGap || (gap === bestGap && lag < bestLag)) {
        best = other;
        bestGap = gap;
        bestLag = lag;
      }
    }
    if (!best) continue;
    usedDays.add(candidate.day);
    usedDays.add(best.day);
    const [ea, eb] = swap ? [best.episode, candidate.episode] : [candidate.episode, best.episode];
    pairs.push({ a: ea, b: eb, difference: ea.changeMgdl! - eb.changeMgdl! });
  }
  return pairs;
}
