'use client';

import { useSearchParams } from 'next/navigation';
import { DEMO_EFFECT_PARAM, demoEffectFrom, type DemoTally } from '@/lib/demo/experiment-demo';
import { ExperimentDemo } from './ExperimentDemo';

/**
 * Opens the experiment on the effect chosen on the landing page. Apart from the
 * scene itself because reading the address happens in the browser: the page
 * stays prerendered, with the default experiment as the fallback.
 */
export function LinkedExperimentDemo({ tally }: { tally: DemoTally }) {
  const effect = demoEffectFrom(useSearchParams().get(DEMO_EFFECT_PARAM));
  return <ExperimentDemo key={effect} tally={tally} opening={effect} />;
}
