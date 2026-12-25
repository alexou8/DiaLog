import type { Metadata } from 'next';
import { notFound, redirect } from 'next/navigation';
import { requireOnboardedUser } from '@/lib/auth/current-user';
import { dayStatuses, getExperiment } from '@/lib/services/experiment-service';
import { CARE_TEAM_PROMPT, SKIP_DAY_NOTE } from '@/lib/experiments/habits';
import { experimentProgress, formatDay, formatOpening, LONG_DAY } from '@/lib/experiments/progress';
import { ButtonLink, Callout, Card, PageHeader, Section } from '@/components/ui';
import {
  AdherenceForm,
  EndEarlyButton,
  ShowResultForm,
} from '@/components/experiments/ExperimentActions';
import { ArmMark } from '@/components/experiments/ArmMark';
import { PlanDetails } from '@/components/experiments/PlanDetails';
import { PlanPairs } from '@/components/experiments/PlanPairs';

export const metadata: Metadata = { title: 'Your experiment' };
// No loading.tsx in app/app/experiments, on purpose. In a production build of
// Next 15.5 its Suspense boundary, sitting above this route, left the answer
// buttons below pending for ever: the action was saved and the refreshed page
// arrived, but was never shown. tests/e2e/experiments.spec.ts covers it.
export const dynamic = 'force-dynamic';

export default async function ExperimentPage({ params }: { params: Promise<{ id: string }> }) {
  const user = await requireOnboardedUser();
  const { id } = await params;
  const view = await getExperiment(user.id, id);
  if (!view) notFound();
  if (view.status !== 'ACTIVE') redirect(`/app/experiments/${view.id}/result`);

  const now = new Date();
  const { locale } = user.profile;
  const { habit } = view;
  const { phase, todayKey, today, revealed, upcoming } = experimentProgress(view, now);
  const statuses = new Map((await dayStatuses(user.id, view, now)).map((d) => [d.dayKey, d]));
  const armLabel = (arm: 'HABIT' | 'USUAL') => (arm === 'HABIT' ? habit.habitDay : habit.usualDay);
  const answerLabel = (day: (typeof revealed)[number]) =>
    `${formatDay(day.dayKey, locale, LONG_DAY)}, ${armLabel(day.arm).toLowerCase()},`;

  const earlier = revealed.filter((d) => d.dayKey !== todayKey);
  const unanswered = earlier.filter((d) => d.adherence === null);
  const answered = earlier.filter((d) => d.adherence !== null);

  return (
    <div className="space-y-10">
      <PageHeader
        title={habit.title}
        description={`${habit.question} ${view.blocks} pairs of days, ${formatDay(view.startDay, locale)} to ${formatDay(view.endDay, locale)}.`}
      />

      {phase === 'before' ? (
        <Card>
          <h2 className="text-xl font-semibold">
            It starts on {formatDay(view.startDay, locale, LONG_DAY)}
          </h2>
          <p className="dl-measure mt-2 text-ink-muted">
            Come back that morning to see which kind of day it is. The order was drawn when you
            fixed the plan.
          </p>
        </Card>
      ) : null}

      {today ? (
        <Card>
          <p className="dl-meta">
            {formatDay(today.dayKey, locale, LONG_DAY)}, pair {today.blockIndex + 1} of{' '}
            {view.blocks}
          </p>
          <h2 className="mt-1 flex items-center gap-3 text-2xl font-semibold tracking-tight sm:text-3xl">
            <ArmMark arm={today.arm} className="size-5" />
            Today is a {armLabel(today.arm).toLowerCase()}
          </h2>
          <p className="dl-measure mt-3 text-lg">
            {today.arm === 'HABIT' ? habit.habitInstruction : habit.usualInstruction}
          </p>

          <h3 className="mt-6 font-semibold">So the day can be measured</h3>
          <ul className="dl-measure mt-1 list-disc space-y-1 pl-5 text-ink-muted">
            <li>Take a reading in the 30 minutes before {habit.mealName}.</li>
            <li>
              Log {habit.mealName} when you eat, and log snacks too. One in the hour before{' '}
              {habit.mealName} means the day cannot be measured.
            </li>
            <li>Take at least one reading 1 to 3 hours after, before you eat anything else.</li>
            <li>
              If you need food, for a low or for any other reason, have it. The day is left out and
              the reason is shown. Nothing else is affected.
            </li>
            <li>
              If it is easy, eat much the same {habit.mealName} on both days of a pair. Different
              food adds noise that can hide a difference.
            </li>
          </ul>
          <div className="mt-4 flex flex-wrap gap-3">
            <ButtonLink href="/app/glucose/new">Add a reading</ButtonLink>
            <ButtonLink href="/app/meals/new" variant="secondary">
              Log a meal
            </ButtonLink>
          </div>

          <div className="mt-6 border-t border-line pt-5">
            <h3 className="mb-1 font-semibold">Did today go to plan?</h3>
            <p className="mb-3 text-sm text-ink-muted">
              Answer once the evening is over. Either answer is useful, and both kinds of day count.
            </p>
            <AdherenceForm
              experimentId={view.id}
              dayKey={today.dayKey}
              dayLabel={answerLabel(today)}
              current={today.adherence}
            />
          </div>
          <p className="dl-measure mt-5 text-sm text-ink-muted">{SKIP_DAY_NOTE}</p>
        </Card>
      ) : null}

      {phase === 'settling' ? (
        <Card>
          <h2 className="text-xl font-semibold">The last day is over</h2>
          <p className="dl-measure mt-2 text-ink-muted">
            The result opens at {formatOpening(view.readyAt, view.timezone, locale)}, once the
            readings after your last {habit.mealName} are in.
          </p>
        </Card>
      ) : null}

      {phase === 'ready' ? (
        <Card>
          <h2 className="text-xl font-semibold">Your result is ready</h2>
          <p className="dl-measure mt-2 text-ink-muted">
            Check the days below first. If a reading or a meal is missing, add or import it now:
            opening the result stores it for good, and readings added afterwards do not change it.
          </p>
          <div className="mt-4">
            <ShowResultForm experimentId={view.id} />
          </div>
        </Card>
      ) : null}

      {unanswered.length > 0 ? (
        <Section
          id="unanswered"
          title="Days waiting for an answer"
          description="Did the day go to plan? A day left without an answer still counts and is reported as unmarked."
        >
          <ul className="border-t border-line">
            {unanswered.map((day) => (
              <li
                key={day.dayKey}
                className="flex flex-wrap items-center justify-between gap-3 border-b border-line py-3"
              >
                <span>
                  {formatDay(day.dayKey, locale)}, {armLabel(day.arm).toLowerCase()}
                </span>
                <AdherenceForm
                  experimentId={view.id}
                  dayKey={day.dayKey}
                  dayLabel={answerLabel(day)}
                  current={null}
                />
              </li>
            ))}
          </ul>
        </Section>
      ) : null}

      <Section
        id="days"
        title="Your days"
        description="What was measured is not shown as a score until the end, so that how it looks so far cannot sway you."
      >
        <PlanPairs
          habit={habit}
          locale={locale}
          todayKey={todayKey}
          days={[
            ...revealed.map((d) => ({
              dayKey: d.dayKey,
              blockIndex: d.blockIndex,
              day: {
                arm: d.arm,
                adherence: d.adherence,
                status: statuses.get(d.dayKey)!.status,
              },
            })),
            ...upcoming.map((d) => ({ ...d, day: null })),
          ]}
        />
        {answered.length > 0 ? (
          <details className="mt-5">
            <summary className="cursor-pointer font-semibold text-brand-ink">
              Correct an earlier answer
            </summary>
            <ul className="mt-2 border-t border-line">
              {answered.map((day) => (
                <li
                  key={day.dayKey}
                  className="flex flex-wrap items-center justify-between gap-3 border-b border-line py-3"
                >
                  <span>
                    {formatDay(day.dayKey, locale)}, {armLabel(day.arm).toLowerCase()}
                  </span>
                  <AdherenceForm
                    experimentId={view.id}
                    dayKey={day.dayKey}
                    dayLabel={answerLabel(day)}
                    current={day.adherence}
                  />
                </li>
              ))}
            </ul>
          </details>
        ) : null}
      </Section>

      <Callout tone="caution" icon="caution" title="Your care comes first">
        {CARE_TEAM_PROMPT}
      </Callout>

      <div className="space-y-4">
        <PlanDetails view={view} locale={locale} unit={user.profile.glucoseUnit} />
        {phase === 'ready' ? null : <EndEarlyButton experimentId={view.id} />}
      </div>
    </div>
  );
}
