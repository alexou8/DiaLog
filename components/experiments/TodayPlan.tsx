import type { ExperimentView } from '@/lib/services/experiment-service';
import { experimentProgress, formatDay, LONG_DAY } from '@/lib/experiments/progress';
import { ButtonLink } from '@/components/ui';
import { ArmMark } from './ArmMark';

/** The running experiment in one line and one link, for the home and list pages. */
export function TodayPlan({
  view,
  locale,
  now,
}: {
  view: ExperimentView;
  locale: string;
  now: Date;
}) {
  const { phase, today } = experimentProgress(view, now);
  const { habit } = view;
  const heading =
    phase === 'before'
      ? `Your experiment starts on ${formatDay(view.startDay, locale, LONG_DAY)}`
      : today
        ? `Today is a ${(today.arm === 'HABIT' ? habit.habitDay : habit.usualDay).toLowerCase()}`
        : phase === 'ready'
          ? 'Your experiment has finished'
          : 'The last day of your experiment is over';
  const detail =
    phase === 'ready'
      ? 'The result is ready when you are.'
      : today
        ? today.arm === 'HABIT'
          ? habit.habitInstruction
          : habit.usualInstruction
        : phase === 'before'
          ? `${habit.title}, ${view.blocks} pairs of days.`
          : 'The result opens once the last readings are in.';

  return (
    <section
      aria-label="Your running experiment"
      className="flex flex-wrap items-center justify-between gap-4 rounded-[var(--radius-card)] border border-line-strong bg-surface p-5"
    >
      <div className="min-w-0 flex-1 basis-64">
        <p className="dl-meta">Experiment: {habit.title.toLowerCase()}</p>
        <p className="mt-1 flex items-center gap-2 text-lg font-semibold">
          {today ? <ArmMark arm={today.arm} /> : null}
          {heading}
        </p>
        <p className="mt-1 text-ink-muted">{detail}</p>
      </div>
      <ButtonLink href={`/app/experiments/${view.id}`} variant="secondary">
        Open the experiment
      </ButtonLink>
    </section>
  );
}
