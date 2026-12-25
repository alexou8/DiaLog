import type { DayStatus } from '@/lib/experiments/analysis';
import { DAY_STATUS_LABELS } from '@/lib/experiments/describe';
import type { Habit } from '@/lib/experiments/habits';
import { formatDay } from '@/lib/experiments/progress';
import { cn } from '@/lib/utils';
import { ArmMark } from './ArmMark';

export interface PairDay {
  dayKey: string;
  blockIndex: number;
  /** Null hides the assignment: the day has not come yet. */
  day: {
    arm: 'HABIT' | 'USUAL';
    status: DayStatus;
    adherence: 'FOLLOWED' | 'NOT_FOLLOWED' | null;
  } | null;
}

const ADHERENCE_LABELS = { FOLLOWED: 'As planned', NOT_FOLLOWED: 'Not as planned' } as const;

/**
 * The plan drawn as what it is: pairs of neighbouring days, joined. Every day
 * says in words what it was and whether it was measured, so a missing day is as
 * visible as a measured one. No measured value appears here.
 */
export function PlanPairs({
  days,
  habit,
  locale,
  todayKey,
}: {
  days: readonly PairDay[];
  habit: Habit;
  locale: string;
  todayKey?: string;
}) {
  const pairs = new Map<number, PairDay[]>();
  for (const d of days) pairs.set(d.blockIndex, [...(pairs.get(d.blockIndex) ?? []), d]);

  return (
    <ol className="grid gap-x-6 gap-y-4 xl:grid-cols-2">
      {[...pairs].map(([index, pair]) => (
        <li key={index}>
          <p className="dl-meta mb-1 font-medium">Pair {index + 1}</p>
          <ul className="grid grid-cols-2 divide-x divide-line overflow-hidden rounded-[var(--radius-control)] border border-line-strong bg-surface">
            {pair.map(({ dayKey, day }) => {
              const isToday = dayKey === todayKey;
              return (
                <li
                  key={dayKey}
                  aria-current={isToday ? 'date' : undefined}
                  className={cn(
                    'min-w-0 px-3 py-2.5 text-sm',
                    isToday && 'bg-brand-soft',
                    !day && 'bg-surface-sunken text-ink-muted',
                  )}
                >
                  <p className="dl-meta">
                    {formatDay(dayKey, locale)}
                    {isToday ? <strong className="text-ink"> · today</strong> : null}
                  </p>
                  {day ? (
                    <>
                      <p className="mt-0.5 flex items-start gap-1.5 font-semibold">
                        <ArmMark arm={day.arm} className="mt-1.5" />
                        <span>{day.arm === 'HABIT' ? habit.habitDay : habit.usualDay}</span>
                      </p>
                      <p className="mt-0.5 text-ink-muted">
                        {DAY_STATUS_LABELS[day.status]}
                        {day.adherence ? `. ${ADHERENCE_LABELS[day.adherence]}` : ''}
                      </p>
                    </>
                  ) : (
                    <p className="mt-0.5">Shown that morning</p>
                  )}
                </li>
              );
            })}
          </ul>
        </li>
      ))}
    </ol>
  );
}
