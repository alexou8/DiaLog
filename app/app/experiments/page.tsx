import type { Metadata } from 'next';
import Link from 'next/link';
import { requireOnboardedUser } from '@/lib/auth/current-user';
import { listExperiments } from '@/lib/services/experiment-service';
import { formatDay } from '@/lib/experiments/progress';
import { ButtonLink, PageHeader, Section } from '@/components/ui';
import { TodayPlan } from '@/components/experiments/TodayPlan';
import { VerdictBadge } from '@/components/experiments/VerdictBadge';

export const metadata: Metadata = { title: 'Experiments' };
export const dynamic = 'force-dynamic';

const STEPS = [
  {
    title: 'You pick one habit',
    text: 'An everyday one, such as a short walk after dinner. Everything else stays as it is.',
  },
  {
    title: 'A random draw picks the days',
    text: 'Days come in pairs: one with the habit, one as usual. Chance decides which comes first, so neither you nor your week can.',
  },
  {
    title: 'You get one answer, at the end',
    text: 'Supported, not supported or inconclusive, with the range of doubt. The rule for each is fixed before the first day.',
  },
];

export default async function ExperimentsPage() {
  const user = await requireOnboardedUser();
  const { locale } = user.profile;
  const experiments = await listExperiments(user.id);
  const active = experiments.find((e) => e.status === 'ACTIVE');
  const finished = experiments.filter((e) => e.status !== 'ACTIVE');

  return (
    <div className="space-y-10">
      <PageHeader
        title="Experiments"
        description="Insights can show that two things go together. An experiment on your own days can show whether one of them makes a difference for you, and how sure you can be."
        action={
          active ? undefined : (
            <ButtonLink href="/app/experiments/new">Plan an experiment</ButtonLink>
          )
        }
      />

      {active ? <TodayPlan view={active} locale={locale} now={new Date()} /> : null}

      {finished.length > 0 ? (
        <Section title="Finished experiments" id="finished">
          <ul className="border-t border-line">
            {finished.map((e) => (
              <li
                key={e.id}
                className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-line py-4"
              >
                <div className="min-w-0">
                  <Link
                    href={`/app/experiments/${e.id}/result`}
                    className="dl-target text-lg font-semibold text-brand-ink underline underline-offset-4"
                  >
                    {e.habit.title}
                  </Link>
                  <p className="text-sm text-ink-muted">
                    {formatDay(e.startDay, locale, {
                      month: 'short',
                      day: 'numeric',
                      year: 'numeric',
                    })}
                    , {e.blocks} pairs of days planned
                    {e.status === 'ENDED_EARLY' ? ', ended early' : ''}
                  </p>
                </div>
                {e.result ? <VerdictBadge verdict={e.result.analysis.verdict} /> : null}
              </li>
            ))}
          </ul>
        </Section>
      ) : null}

      <Section title="How an experiment works" id="how">
        <ol className="grid gap-x-8 gap-y-5 md:grid-cols-3">
          {STEPS.map((step, i) => (
            <li key={step.title} className="border-t-2 border-brand pt-3">
              <h3 className="font-semibold">
                {i + 1}. {step.title}
              </h3>
              <p className="mt-1 text-ink-muted">{step.text}</p>
            </li>
          ))}
        </ol>
        <p className="dl-measure mt-6 text-sm text-ink-muted">
          Only everyday habits are offered. DiaLog does not run experiments with medicines, insulin,
          doses or fasting: those are decisions for you and your care team.
        </p>
      </Section>
    </div>
  );
}
