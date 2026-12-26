import type { Metadata } from 'next';
import Link from 'next/link';
import { Suspense } from 'react';
import { ButtonLink } from '@/components/ui';
import { analyseDemoDays, buildGradeTimeline } from '@/lib/demo/evidence-demo';
import { runDemoImport } from '@/lib/demo/import-demo';
import { buildDemoTally } from '@/lib/demo/experiment-demo';
import { EvidenceDemo } from './EvidenceDemo';
import { ExperimentDemo } from './ExperimentDemo';
import { ImportDemo } from './ImportDemo';
import { LinkedExperimentDemo } from './LinkedExperimentDemo';

export const metadata: Metadata = {
  title: 'Live demo',
  description:
    'Run a personal experiment on invented evenings and see when it can answer and when it cannot, then watch findings firm up as history grows. Synthetic data, no account, nothing saved.',
};

// Prerendered: the engine and the import pipeline run while the site is built,
// so this page needs no database, no session and no per-request work.
export const dynamic = 'error';

/** The p-value the engine gave one comparison at one length of history. */
function pValueAt(days: number, kind: string): string {
  const p = analyseDemoDays(days).rows.find((row) => row.kind === kind)?.pValue;
  return p == null ? 'no test' : p.toFixed(2);
}

export default async function DemoPage() {
  const timeline = buildGradeTimeline();
  const demoImport = await runDemoImport();
  const tally = buildDemoTally();

  return (
    <div className="mx-auto max-w-5xl px-5 py-10 sm:py-14">
      <header>
        <h1 className="max-w-3xl text-3xl font-bold tracking-tight sm:text-4xl">
          Does this habit work for me, and how sure can I be?
        </h1>
        <p className="dl-measure mt-4 text-lg text-ink-muted">
          DiaLog answers with an experiment on your own days, and says so when it cannot tell. Set
          how much an evening walk really matters, and see whether the experiment finds out.
        </p>
        <p className="dl-measure mt-3 text-sm text-ink-muted">
          <strong className="font-semibold text-ink">The data is synthetic.</strong> No person
          logged it and it has no clinical meaning. Nothing you do here is saved or sent anywhere.
        </p>
      </header>

      <Suspense fallback={<ExperimentDemo tally={tally} />}>
        <LinkedExperimentDemo tally={tally} />
      </Suspense>

      <EvidenceDemo timeline={timeline} />

      <section aria-labelledby="retracted" className="dl-rule mt-14 pt-10">
        <h2 id="retracted" className="text-xl font-bold sm:text-2xl">
          The finding that went away
        </h2>
        <p className="dl-measure mt-3 text-ink-muted">
          At 14 days, weekend mornings look lower than weekday mornings, with a p-value of{' '}
          {pValueAt(14, 'fasting-weekday-weekend')}. Stop there and it reads as a discovery. DiaLog
          had four weekend mornings to go on, so it called it an early signal and no more. At 45
          days the p-value is {pValueAt(45, 'fasting-weekday-weekend')}: the difference has gone,
          and DiaLog never called it a pattern.
        </p>
        <p className="dl-measure mt-3 text-ink-muted">
          The history was not arranged to produce this. It comes from the same generator, with the
          same seed, as the demo account in the repository.
        </p>
      </section>

      <ImportDemo data={demoImport} />

      <section aria-labelledby="how" className="dl-rule mt-14 pt-10">
        <h2 id="how" className="text-xl font-bold sm:text-2xl">
          What is real here
        </h2>
        <ul className="dl-measure mt-4 list-disc space-y-2 pl-6 text-ink-muted">
          <li>
            The experiment&apos;s evenings are invented, with one missed reading in twenty and one
            skipped walk in ten. The draw of the days, the test, the range and the wording are the
            app&apos;s own code, and none of it is given the setting you chose.
          </li>
          <li>
            Each time you move the days control, your browser runs the analytics engine the
            signed-in app uses, over the last <em>n</em> days of the synthetic record. The grade
            steps were computed by the same engine when this page was built.
          </li>
          <li>
            The import results come from the app&apos;s own file pipeline, run on the sample file
            when this page was built. You can{' '}
            <a
              href="/demo/synthetic-libreview-export.csv"
              download
              className="font-semibold underline underline-offset-4"
            >
              download the file
            </a>{' '}
            and import it into an account of your own.
          </li>
          <li>No AI model is involved in any of it. Grades are sample sizes and arithmetic.</li>
        </ul>
        <div className="mt-7 flex flex-wrap gap-3">
          <ButtonLink href="/sign-up">Create your account</ButtonLink>
          <ButtonLink href="https://github.com/alexou8/DiaLog" variant="secondary">
            Read the source
          </ButtonLink>
        </div>
        <p className="mt-5 text-sm text-ink-muted">
          More on how grading works:{' '}
          <Link href="/about" className="underline underline-offset-4">
            about DiaLog
          </Link>
          .
        </p>
      </section>
    </div>
  );
}
