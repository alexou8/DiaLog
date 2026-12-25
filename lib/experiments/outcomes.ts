/**
 * Turns logged meals and readings into one result per planned day, through the
 * same meal-episode rules as the rest of the app. Every planned day gets a
 * row: a day without a usable result carries the reason, never disappears.
 */
import { buildMealEpisodes } from '@/lib/analytics/meal-episodes';
import type { GlucosePoint, MealPoint, MealType } from '@/lib/analytics/types';
import { dayKeyInZone } from '@/lib/domain/time';
import type { Adherence, DayResult, DayStatus } from './analysis';
import { daySettledAt, type ScheduledDay } from './design';

export interface PlannedDay extends ScheduledDay {
  adherence: Adherence | null;
}

export function dayResults(args: {
  days: readonly PlannedDay[];
  mealType: MealType;
  timezone: string;
  meals: readonly MealPoint[];
  glucose: readonly GlucosePoint[];
  now: Date;
  /** Set when the experiment was ended before its last day. */
  endedAt?: Date | null;
}): DayResult[] {
  // The first sitting of the planned meal that day. Fixed in the plan, so a
  // second "dinner" entry later in the evening cannot be picked instead.
  const firstByDay = new Map<string, ReturnType<typeof buildMealEpisodes>[number]>();
  for (const episode of buildMealEpisodes(args.meals, args.glucose)) {
    if (episode.mealType !== args.mealType) continue;
    const key = dayKeyInZone(episode.startedAt, args.timezone);
    if (!firstByDay.has(key)) firstByDay.set(key, episode);
  }

  return [...args.days]
    .sort((a, b) => a.blockIndex - b.blockIndex || a.position - b.position)
    .map((day) => {
      const base = {
        dayKey: day.dayKey,
        blockIndex: day.blockIndex,
        position: day.position,
        arm: day.arm,
        adherence: day.adherence,
      };
      const settledAt = daySettledAt(day.dayKey, args.timezone);
      const without = (status: DayStatus): DayResult => ({ ...base, changeMgdl: null, status });
      if (args.endedAt && settledAt > args.endedAt) return without('not-reached');
      if (settledAt > args.now) return without('pending');
      const episode = firstByDay.get(day.dayKey);
      if (!episode) return without('no-meal');
      if (episode.changeMgdl === null) return without(episode.exclusion ?? 'no-reading-after');
      return { ...base, changeMgdl: episode.changeMgdl, status: 'usable' };
    });
}
