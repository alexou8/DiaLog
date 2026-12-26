import type { Metadata } from 'next';
import { requireOnboardedUser } from '@/lib/auth/current-user';
import {
  activeExperiment,
  experimentReadiness,
  type Readiness,
} from '@/lib/services/experiment-service';
import {
  addDays,
  ALPHA,
  BLOCK_OPTIONS,
  DEFAULT_BLOCKS,
  firstPlanDay,
  MIN_BLOCKS_TO_ANSWER,
  WORTHWHILE_DIFFERENCE_MGDL,
} from '@/lib/experiments/design';
import { describeDesignLimit } from '@/lib/experiments/describe';
import { HABIT_IDS, HABITS, isHabitId, type Habit } from '@/lib/experiments/habits';
import { formatDay, LONG_DAY } from '@/lib/experiments/progress';
import { formatDelta } from '@/lib/analytics/format';
import { ButtonLink, EmptyState, PageHeader } from '@/components/ui';
import { SetupForm } from './SetupForm';

export const metadata: Metadata = { title: 'Plan an experiment' };
export const dynamic = 'force-dynamic';

/** Said before anyone commits two weeks to a meal they rarely measure. */
function describeReadiness(habit: Habit, { mealsLogged, mealsMeasured }: Readiness): string {
  if (mealsLogged === 0) return `You logged no ${habit.mealName} in the last 30 days.`;
  return `In the last 30 days you logged ${habit.mealName} on ${mealsLogged} ${mealsLogged === 1 ? 'day' : 'days'}, and ${mealsMeasured === mealsLogged ? 'all' : mealsMeasured} of them had the readings an experiment needs.`;
}

export default async function NewExperimentPage({
  searchParams,
}: {
  searchParams: Promise<{ habit?: string | string[] }>;
}) {
  const user = await requireOnboardedUser();
  const { timezone, locale, glucoseUnit } = user.profile;

  const active = await activeExperiment(user.id);
  if (active) {
    return (
      <div className="space-y-6">
        <PageHeader title="Plan an experiment" />
        <EmptyState
          title="You already have an experiment running"
          icon="experiments"
          action={<ButtonLink href={`/app/experiments/${active.id}`}>Open it</ButtonLink>}
        >
          <p>
            Two at once would blur each other. You can plan the next one when this one is finished.
          </p>
        </EmptyState>
      </div>
    );
  }

  const { habit: requested } = await searchParams;
  const readiness = await experimentReadiness(user.id, timezone);
  const startDay = firstPlanDay(new Date(), timezone);

  const habits = HABIT_IDS.map((id) => ({
    value: id,
    label: HABITS[id].title,
    description: `${HABITS[id].question} ${HABITS[id].suitedTo} ${describeReadiness(HABITS[id], readiness[id])}`,
  }));
  const sizes = BLOCK_OPTIONS.map((blocks) => ({
    value: String(blocks),
    label: `${blocks} pairs, ${blocks * 2} days`,
    description: `Ends ${formatDay(addDays(startDay, blocks * 2 - 1), locale)}. ${describeDesignLimit(blocks)}`,
  }));

  return (
    <div className="mx-auto max-w-3xl">
      <PageHeader
        title="Plan an experiment"
        description={`It would start tomorrow, ${formatDay(startDay, locale, LONG_DAY)}. Once you start, the plan cannot be changed, only ended.`}
      />
      <SetupForm
        habits={habits}
        sizes={sizes}
        defaultHabit={typeof requested === 'string' && isHabitId(requested) ? requested : undefined}
        defaultSize={String(DEFAULT_BLOCKS)}
      >
        <section aria-labelledby="fixed" className="mb-6 border-y border-line py-5">
          <h2 id="fixed" className="text-lg font-semibold">
            What is fixed when you start
          </h2>
          <dl className="mt-3 grid gap-x-6 gap-y-3 sm:grid-cols-[10rem_1fr]">
            <dt className="font-semibold">The order of days</dt>
            <dd className="text-ink-muted">
              Drawn at random for each pair. You see each day&apos;s plan on the day itself.
            </dd>
            <dt className="font-semibold">What is measured</dt>
            <dd className="text-ink-muted">
              How far your glucose moves after the meal: your readings 1 to 3 hours after eating,
              compared with your last reading in the 30 minutes before.
            </dd>
            <dt className="font-semibold">When it answers</dt>
            <dd className="text-ink-muted">
              Only if about two thirds of the pairs, and at least {MIN_BLOCKS_TO_ANSWER}, have
              readings on both days. Below that it says inconclusive.
            </dd>
            <dt className="font-semibold">What counts</dt>
            <dd className="text-ink-muted">
              Supported means a smaller rise that chance would produce no more than{' '}
              {Math.round(ALPHA * 100)} times in 100. The plan is sized around a difference of{' '}
              {formatDelta(WORTHWHILE_DIFFERENCE_MGDL, glucoseUnit)}, because home meters can be off
              by nearly that much.
            </dd>
            <dt className="font-semibold">No early look</dt>
            <dd className="text-ink-muted">
              No running score is shown until the last day is over. If you end it early, the result
              is labelled that way and counts as inconclusive.
            </dd>
          </dl>
        </section>
      </SetupForm>
    </div>
  );
}
