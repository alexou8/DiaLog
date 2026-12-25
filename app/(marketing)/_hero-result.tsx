import { DifferenceChart } from '@/components/experiments/ResultCharts';
import { Estimate } from '@/components/experiments/Estimate';
import { formatDelta } from '@/lib/analytics/format';
import {
  DEMO_EFFECT_NAMES,
  DEMO_EFFECT_PARAM,
  DEMO_EFFECTS,
  DEMO_HABIT,
  DEMO_OPENING,
  runDemoExperiment,
  type DemoEffect,
} from '@/lib/demo/experiment-demo';
import { WORTHWHILE_DIFFERENCE_MGDL } from '@/lib/experiments/design';
import { HeroSwitch } from './_hero-switch';

const LABELS: Record<DemoEffect, string> = { 0: 'No effect', 18: 'Modest', 36: 'Strong' };

/**
 * The landing page's one piece of product imagery: a real result, for each of
 * three things the walk might really do.
 *
 * These are the experiments the demo opens on, run when the page is built by
 * the code the app uses, so they cannot show an answer the product would not
 * give. Only the finished results reach the browser, not the analysis code.
 * The days are invented and the card says so first.
 */
export function HeroResult() {
  const { blocks, run, effect: opening } = DEMO_OPENING;
  const method = `The same ${blocks * 2} evenings each time. Only what the walk does changes: a smaller rise of ${formatDelta(18, 'MMOLL')} is modest and ${formatDelta(36, 'MMOLL')} is strong. The analysis is not told which.`;
  const options = DEMO_EFFECTS.map((effect) => {
    const { analysis, text } = runDemoExperiment(effect, blocks, run);
    return {
      label: LABELS[effect],
      href: `/demo?${DEMO_EFFECT_PARAM}=${DEMO_EFFECT_NAMES[effect]}#experiment`,
      headline: text.headline,
      estimate: <Estimate text={text} habit={DEMO_HABIT} />,
      chart: (
        <DifferenceChart
          analysis={analysis}
          worthwhileMgdl={WORTHWHILE_DIFFERENCE_MGDL}
          habit={DEMO_HABIT}
          unit="MMOLL"
          method={method}
        />
      ),
    };
  });

  return <HeroSwitch options={options} opening={DEMO_EFFECTS.indexOf(opening)} />;
}
