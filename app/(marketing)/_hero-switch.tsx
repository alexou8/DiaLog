'use client';

import Link from 'next/link';
import { useId, useState, type ReactNode } from 'react';

interface HeroOption {
  label: string;
  /** The demo, opened on this option. */
  href: string;
  headline: string;
  estimate: ReactNode;
  chart: ReactNode;
}

/** Set what the walk really does, and see what the experiment concludes. */
export function HeroSwitch({
  options,
  opening,
}: {
  options: readonly HeroOption[];
  opening: number;
}) {
  const [chosen, setChosen] = useState(opening);
  const name = useId();
  const shown = options[chosen] ?? options[0]!;

  return (
    <div className="rounded-[var(--radius-card)] border border-line bg-surface p-4 sm:p-6">
      <p className="dl-meta">Example, from invented data</p>
      <fieldset className="mt-2">
        <legend className="mb-2 font-semibold">What the walk really does</legend>
        <div className="grid grid-cols-3 gap-1.5">
          {options.map(({ label }, index) => (
            <label
              key={label}
              className="flex min-h-11 cursor-pointer items-center justify-center gap-1.5 rounded-[var(--radius-control)] border border-line-strong px-1.5 text-sm font-semibold has-[:checked]:border-brand has-[:checked]:bg-brand-soft has-[:focus-visible]:outline has-[:focus-visible]:outline-3 has-[:focus-visible]:outline-brand"
            >
              <input
                type="radio"
                name={name}
                checked={chosen === index}
                onChange={() => setChosen(index)}
                className="size-4 shrink-0 accent-[var(--color-brand)]"
              />
              {label}
            </label>
          ))}
        </div>
      </fieldset>
      <div role="status" className="mt-4">
        {/* A <p>, not a heading: it is the content of an example, not a
            section. Room for two lines, so switching does not move the page. */}
        <p className="min-h-14 text-lg font-semibold leading-7 tracking-tight">{shown.headline}</p>
        <div className="mt-2">{shown.estimate}</div>
      </div>
      <div className="mt-5">{shown.chart}</div>
      <p className="mt-4 border-t border-line pt-3 text-sm text-ink-muted">
        <Link href={shown.href} className="underline underline-offset-4">
          Open this experiment in the demo
        </Link>{' '}
        to change the number of days and run it again.
      </p>
    </div>
  );
}
