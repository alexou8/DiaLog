import { DifferenceChart } from '@/components/experiments/ResultCharts';
import { formatDelta } from '@/lib/analytics/format';
import { DEMO_HABIT, DEMO_OPENING, runDemoExperiment } from '@/lib/demo/experiment-demo';
import { WORTHWHILE_DIFFERENCE_MGDL } from '@/lib/experiments/design';

/**
 * The landing page's one piece of product imagery: a real result.
 *
 * It used to be a drawing of an insight, with numbers someone typed in. This is
 * the experiment the demo opens on, run when the page is built by the code the
 * app uses, so it cannot show an answer the product would not give. The days
 * are invented and the card says so first.
 */
export function HeroResult() {
  const { effect, blocks, run } = DEMO_OPENING;
  const { days, analysis, text } = runDemoExperiment(effect, blocks, run);
  const measured = days.filter((day) => day.changeMgdl !== null).length;

  return (
    <div className="rounded-[var(--radius-card)] border border-line bg-surface p-5 sm:p-6">
      <p className="dl-meta">Example result, from invented data</p>
      {/* A <p>, not a heading: it is the content of an example, not a section. */}
      <p className="mt-2 text-xl font-semibold tracking-tight">{text.headline}</p>
      <p className="mb-5 mt-2 text-sm text-ink-muted">
        {measured} of {days.length} planned evenings measured. In this example the walk was set to
        help by {formatDelta(effect, 'MMOLL')}. The analysis was not told.
      </p>
      <DifferenceChart
        analysis={analysis}
        worthwhileMgdl={WORTHWHILE_DIFFERENCE_MGDL}
        habit={DEMO_HABIT}
        unit="MMOLL"
      />
    </div>
  );
}
