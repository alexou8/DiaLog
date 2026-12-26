/**
 * Where a running experiment stands on a given day, and how its days are named.
 * Pure, so the pages, the home screen and the tests agree on what "today" is.
 */
import { dayKeyInZone } from '@/lib/domain/time';
import { daySettledAt } from './design';
import type { PlannedDay } from './outcomes';

export type ExperimentPhase =
  /** The plan is fixed but its first day has not come. */
  | 'before'
  | 'running'
  /** The last day is over, but its late readings may still be coming in. */
  | 'settling'
  | 'ready';

export interface ExperimentProgress {
  phase: ExperimentPhase;
  /** Today's date in the plan's time zone. */
  todayKey: string;
  today: PlannedDay | null;
  /** Days whose assignment may be shown: today and earlier. */
  revealed: PlannedDay[];
  /**
   * Days still to come, dates only. The assignment is left out so a page
   * cannot show it: knowing tomorrow is a walk day can change today.
   */
  upcoming: { dayKey: string; blockIndex: number }[];
}

export function experimentProgress(
  view: { days: readonly PlannedDay[]; timezone: string; startDay: string; endDay: string },
  now: Date,
): ExperimentProgress {
  const todayKey = dayKeyInZone(now, view.timezone);
  const phase: ExperimentPhase =
    todayKey < view.startDay
      ? 'before'
      : todayKey <= view.endDay
        ? 'running'
        : now < daySettledAt(view.endDay, view.timezone)
          ? 'settling'
          : 'ready';
  return {
    phase,
    todayKey,
    today: view.days.find((d) => d.dayKey === todayKey) ?? null,
    revealed: view.days.filter((d) => d.dayKey <= todayKey),
    upcoming: view.days
      .filter((d) => d.dayKey > todayKey)
      .map(({ dayKey, blockIndex }) => ({ dayKey, blockIndex })),
  };
}

/** The clock time the result opens, "3:00 a.m." on all but two nights a year. */
export function formatOpening(readyAt: Date, timezone: string, locale: string): string {
  return new Intl.DateTimeFormat(locale, { timeZone: timezone, timeStyle: 'short' }).format(
    readyAt,
  );
}

/** "Fri, Dec 26" for a YYYY-MM-DD key. The key is already local, so it is read as UTC. */
export function formatDay(
  dayKey: string,
  locale: string,
  options: Intl.DateTimeFormatOptions = { weekday: 'short', month: 'short', day: 'numeric' },
): string {
  return new Intl.DateTimeFormat(locale, { ...options, timeZone: 'UTC' }).format(
    new Date(`${dayKey}T12:00:00Z`),
  );
}

export const LONG_DAY: Intl.DateTimeFormatOptions = {
  weekday: 'long',
  month: 'long',
  day: 'numeric',
};
