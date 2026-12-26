'use client';

import { useId, useMemo, useState } from 'react';
import { Estimate } from '@/components/experiments/Estimate';
import { DifferenceChart, PairedDaysChart } from '@/components/experiments/ResultCharts';
import { Button } from '@/components/ui';
import { formatDelta } from '@/lib/analytics/format';
import {
  DEMO_BLOCKS,
  DEMO_EFFECTS,
  DEMO_HABIT,
  DEMO_OPENING,
  DEMO_REPEATS,
  runDemoExperiment,
  type DemoBlocks,
  type DemoEffect,
  type DemoTally,
} from '@/lib/demo/experiment-demo';
import type { Verdict } from '@/lib/experiments/analysis';
import { smallestPValue, WORTHWHILE_DIFFERENCE_MGDL } from '@/lib/experiments/design';
import { formatP, VERDICT_LABELS } from '@/lib/experiments/describe';

const VERDICTS: readonly Verdict[] = ['supported', 'not-supported', 'inconclusive'];

function effectLabel(effect: DemoEffect): string {
  return effect === 0 ? 'Nothing at all' : `${formatDelta(effect, 'MMOLL')} smaller rise`;
}

/**
 * The visitor sets the truth, the experiment tries to find it. Changing either
 * setting keeps the run number, so what changes on screen is the setting and
 * not a new draw of luck; "Run it again" is the button for luck.
 */
export function ExperimentDemo({
  tally,
  opening = DEMO_OPENING.effect,
}: {
  tally: DemoTally;
  opening?: DemoEffect;
}) {
  const [effect, setEffect] = useState<DemoEffect>(opening);
  const [blocks, setBlocks] = useState<DemoBlocks>(DEMO_OPENING.blocks);
  const [run, setRun] = useState<number>(DEMO_OPENING.run);
  const { days, analysis, text } = useMemo(
    () => runDemoExperiment(effect, blocks, run),
    [effect, blocks, run],
  );
  const counts = tally[`${effect}-${blocks}`];

  return (
    <section aria-labelledby="experiment" className="mt-6 sm:mt-10">
      <h2 id="experiment" className="text-xl font-bold sm:text-2xl">
        Run an experiment on {blocks * 2} invented evenings
      </h2>
      <p className="dl-measure mt-3 text-ink-muted">
        You decide the truth. The analysis is not told.
      </p>

      <div className="mt-4 grid gap-5 rounded-[var(--radius-card)] border border-line bg-surface p-5 sm:p-6 md:grid-cols-[1fr_auto_auto] md:items-end">
        <Choice
          legend="What a walk after dinner really does"
          options={DEMO_EFFECTS}
          value={effect}
          label={effectLabel}
          onChange={setEffect}
        />
        <Choice
          legend="Pairs of days"
          options={DEMO_BLOCKS}
          value={blocks}
          label={String}
          onChange={setBlocks}
        />
        <Button
          variant="secondary"
          onClick={() => setRun((current) => (current % DEMO_REPEATS) + 1)}
        >
          Run it again
        </Button>
      </div>
      <p className="dl-measure mt-3 text-sm text-ink-muted">
        Days come in pairs, one with the walk and one without, in an order drawn at random before
        the first day.
      </p>

      <div className="mt-8 grid gap-10 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
        <div>
          {/* All of it is announced: a second run can keep the verdict and
              still give a different number. */}
          <div role="status">
            <p className="dl-meta">
              Experiment {run} of {DEMO_REPEATS}. What DiaLog would say:
            </p>
            <h3 className="mb-4 mt-1 text-xl font-semibold tracking-tight">{text.headline}</h3>
            <Estimate text={text} habit={DEMO_HABIT} />
          </div>
          {/* One run can be lucky, so how often it goes this way sits beside it. */}
          <p className="mt-3 text-sm">
            In {DEMO_REPEATS} repeats: supported {counts.supported}, inconclusive{' '}
            {counts.inconclusive}, not supported {counts['not-supported']}.
          </p>
          <details className="mt-5 border-y border-line">
            <summary className="dl-target cursor-pointer py-3 font-semibold">
              How DiaLog reached that
            </summary>
            <div className="space-y-3 pb-4 text-sm text-ink-muted">
              <p>{text.finding}</p>
              <p>{text.meaning}</p>
              <p>{text.days}</p>
            </div>
          </details>
        </div>
        <div className="grid content-start gap-10">
          <PairedDaysChart days={days} habit={DEMO_HABIT} unit="MMOLL" locale="en-CA" />
          <DifferenceChart
            analysis={analysis}
            worthwhileMgdl={WORTHWHILE_DIFFERENCE_MGDL}
            habit={DEMO_HABIT}
            unit="MMOLL"
          />
        </div>
      </div>

      <div className="mt-10 border-t border-line pt-6">
        <h3 className="font-semibold">The same settings, {DEMO_REPEATS} times over</h3>
        <dl className="mt-3 grid max-w-xl grid-cols-3 gap-4">
          {VERDICTS.map((verdict) => (
            <div key={verdict}>
              <dt className="text-sm text-ink-muted">{VERDICT_LABELS[verdict]}</dt>
              <dd className="dl-numeric text-3xl font-semibold">{counts[verdict]}</dd>
            </div>
          ))}
        </dl>
        <p className="dl-measure mt-3 text-sm text-ink-muted">
          {describeTally(effect, blocks, counts)}
        </p>
      </div>
    </section>
  );
}

function describeTally(
  effect: DemoEffect,
  blocks: DemoBlocks,
  counts: Record<Verdict, number>,
): string {
  if (blocks === 4) {
    return `Four pairs can never settle it. Even if every pair agreed, the p-value could not go below ${formatP(smallestPValue(4))}, and the line is 0.05. The app says this before you start.`;
  }
  if (effect === 0) {
    return `The walk does nothing here, so every "supported" would be a mistake: ${counts.supported} of ${DEMO_REPEATS} were. The method is built to keep that at 5% or less.`;
  }
  const missed = counts['not-supported'];
  return (
    `The walk does work here, and the experiment found that ${counts.supported} times in ${DEMO_REPEATS}. ` +
    `${counts.inconclusive} times it said it could not tell` +
    (missed > 0 ? `, and ${missed} times it wrongly ruled the difference out.` : '.')
  );
}

function Choice<T extends number>({
  legend,
  options,
  value,
  label,
  onChange,
}: {
  legend: string;
  options: readonly T[];
  value: T;
  label: (option: T) => string;
  onChange: (option: T) => void;
}) {
  const name = useId();
  return (
    <fieldset>
      <legend className="mb-2 font-semibold">{legend}</legend>
      <div className="flex flex-wrap gap-2">
        {options.map((option) => (
          <label
            key={option}
            className="flex min-h-11 cursor-pointer items-center gap-2 rounded-[var(--radius-control)] border border-line-strong px-3 text-sm font-semibold has-[:checked]:border-brand has-[:checked]:bg-brand-soft has-[:focus-visible]:outline has-[:focus-visible]:outline-3 has-[:focus-visible]:outline-brand"
          >
            <input
              type="radio"
              name={name}
              checked={value === option}
              onChange={() => onChange(option)}
              className="size-4 accent-[var(--color-brand)]"
            />
            {label(option)}
          </label>
        ))}
      </div>
    </fieldset>
  );
}
