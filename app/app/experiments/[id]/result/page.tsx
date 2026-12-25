import type { Metadata } from 'next';
import Link from 'next/link';
import { notFound, redirect } from 'next/navigation';
import { requireOnboardedUser } from '@/lib/auth/current-user';
import { getExperiment } from '@/lib/services/experiment-service';
import { describeResult } from '@/lib/experiments/describe';
import { NOT_ADVICE_NOTE } from '@/lib/experiments/habits';
import { formatDay } from '@/lib/experiments/progress';
import { Badge, Callout, PageHeader, Section } from '@/components/ui';
import { DeleteExperimentButton } from '@/components/experiments/ExperimentActions';
import { PlanDetails } from '@/components/experiments/PlanDetails';
import { PlanPairs } from '@/components/experiments/PlanPairs';
import { DifferenceChart, PairedDaysChart } from '@/components/experiments/ResultCharts';

export const metadata: Metadata = { title: 'Experiment result' };
export const dynamic = 'force-dynamic';

export default async function ExperimentResultPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const user = await requireOnboardedUser();
  const { id } = await params;
  const view = await getExperiment(user.id, id);
  if (!view) notFound();
  if (view.status === 'ACTIVE' || !view.result) redirect(`/app/experiments/${view.id}`);

  const { locale, glucoseUnit: unit } = user.profile;
  const { habit, plan } = view;
  const { days, analysis } = view.result;
  const text = describeResult(habit, analysis, days, plan.worthwhileDifferenceMgdl, unit);

  return (
    <div className="space-y-10">
      <PageHeader
        title={habit.title}
        description={`${habit.question} ${view.blocks} pairs of days, ${formatDay(view.startDay, locale)} to ${formatDay(view.endDay, locale)}.`}
      />

      <section aria-labelledby="verdict">
        {analysis.endedEarly ? (
          <Badge tone="notice" icon="caution">
            Ended early
          </Badge>
        ) : null}
        <h2
          id="verdict"
          className="mt-2 max-w-[34ch] text-2xl font-semibold tracking-tight sm:text-3xl"
        >
          {text.headline}
        </h2>
        <p className="dl-measure mt-4 text-lg">{text.finding}</p>
        <p className="dl-measure mt-3 text-ink-muted">{text.meaning}</p>
      </section>

      <Section id="pairs" title="Pair by pair">
        {days.some((d) => d.changeMgdl !== null) ? (
          <PairedDaysChart days={days} habit={habit} unit={unit} locale={locale} />
        ) : (
          <p className="text-ink-muted">No day was measured, so there is nothing to draw.</p>
        )}
      </Section>

      {analysis.interval ? (
        <Section id="difference" title="How big, and how sure">
          <DifferenceChart
            analysis={analysis}
            worthwhileMgdl={plan.worthwhileDifferenceMgdl}
            habit={habit}
            unit={unit}
          />
        </Section>
      ) : null}

      <Section id="days" title="Every planned day" description={text.days}>
        <PlanPairs
          habit={habit}
          locale={locale}
          days={days.map((d) => ({
            dayKey: d.dayKey,
            blockIndex: d.blockIndex,
            day: { arm: d.arm, adherence: d.adherence, status: d.status },
          }))}
        />
      </Section>

      <Callout tone="neutral" icon="info">
        {NOT_ADVICE_NOTE}
      </Callout>

      <div className="space-y-4">
        <PlanDetails view={view} locale={locale} unit={unit} />
        <div className="flex flex-wrap items-center gap-4">
          <DeleteExperimentButton experimentId={view.id} title={habit.title} />
          <Link
            href="/app/experiments"
            className="dl-target text-brand-ink underline underline-offset-4"
          >
            All experiments
          </Link>
        </div>
      </div>
    </div>
  );
}
