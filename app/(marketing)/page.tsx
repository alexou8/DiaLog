import type { Metadata } from 'next';
import Link from 'next/link';
import { ButtonLink, Card, Icon, Logo } from '@/components/ui';
import { Suspense } from 'react';
import { HeroResult } from './_hero-result';
import { DeletedNotice } from './_deleted-notice';

export const metadata: Metadata = {
  // Absolute: the root layout's template would otherwise append " · DiaLog"
  // and print the brand twice in the tab and in search results.
  title: { absolute: 'DiaLog: does this habit work for me?' },
  description:
    'Test an everyday habit, such as a short walk after dinner, on your own glucose readings. DiaLog draws the days at random, then says what changed and how sure you can be.',
};

/** The three answers an experiment can give, as lib/experiments/analysis.ts decides them. */
const VERDICT_MEANINGS = [
  {
    term: 'Supported',
    meaning: 'Your glucose rose less with the habit, by more than the luck of the draw explains.',
  },
  {
    term: 'Not supported',
    meaning:
      'Your glucose rose more with the habit, or a drop as large as the plan set out to find is unlikely.',
  },
  {
    term: 'Inconclusive',
    meaning: 'Your days varied too much, or too many were missed, to say either way.',
  },
];

const WHAT_IT_DOES = [
  {
    icon: 'import' as const,
    title: 'Get your readings in without retyping them',
    body: 'Import the CSV, Excel, JSON or XML files your meter software already exports, or add readings by hand in about ten seconds. Every import tells you exactly what was added, what was skipped as a duplicate, and what could not be read.',
  },
  {
    icon: 'search' as const,
    title: 'See patterns, not just numbers',
    body: 'DiaLog compares your readings against your own history (weekdays against weekends, days you walked against days you did not) and only says something when there is enough of your data to back it up. A pattern worth testing can become an experiment.',
  },
  {
    icon: 'assistant' as const,
    title: 'Ask questions in your own words',
    body: 'Ask "why was my glucose higher this week?" and get an answer built from your own numbers, with the evidence behind it shown alongside. When the data cannot answer, DiaLog says so.',
  },
  {
    icon: 'reports' as const,
    title: 'Bring something useful to your appointment',
    body: 'Weekly and monthly summaries written in plain language, including questions worth raising with your healthcare professional.',
  },
];

export default function LandingPage() {
  return (
    <>
      <section className="mx-auto max-w-5xl px-5 py-14 sm:py-20">
        {/* Suspense because the notice reads the query string on the client;
            that keeps this page static instead of rendering it per request
            just to look for `?deleted=1`. */}
        <Suspense fallback={null}>
          <DeletedNotice />
        </Suspense>
        {/* The one place the full lockup appears. Everywhere else the mark
            sits beside the word "DiaLog" in a header, where the descriptor
            would be too small to read. */}
        <Logo className="mb-8" />
        <div className="grid items-center gap-10 lg:grid-cols-[minmax(0,1fr)_24rem] lg:gap-12">
          <div>
            <p className="mb-3 inline-block rounded-full border border-brand/30 bg-brand-soft px-3 py-1 text-sm font-semibold text-brand-ink">
              For prediabetes, type 2 diabetes, and anyone tracking their glucose
            </p>
            <h1 className="max-w-3xl text-4xl font-bold tracking-tight sm:text-5xl">
              Does this habit work for me, and how sure can I be?
            </h1>
            <p className="mt-5 max-w-2xl text-lg text-ink-muted sm:text-xl">
              Pick one everyday habit, such as a short walk after dinner. DiaLog draws at random
              which of your days have it, compares your own glucose on the days with and without,
              and tells you in plain words what changed and how much doubt is left.
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              <ButtonLink href="/demo" className="text-lg">
                Try the live demo, no account
              </ButtonLink>
              <ButtonLink href="/sign-up" variant="secondary" className="text-lg">
                Create your account
              </ButtonLink>
            </div>
            <p className="mt-5 text-sm text-ink-muted">
              <Link href="/about" className="underline underline-offset-4">
                See how it works
              </Link>
              . Free and open source. Works in mmol/L or mg/dL. Installs to your phone&apos;s home
              screen.
            </p>
          </div>
          <div>
            <HeroResult />
            <p className="dl-meta mt-3 text-ink-muted">
              <Link href="/demo#experiment" className="underline underline-offset-4">
                Open this experiment in the demo
              </Link>{' '}
              and change what the walk really does.
            </p>
          </div>
        </div>
      </section>

      <section aria-labelledby="experiments" className="border-y border-line bg-surface">
        <div className="mx-auto grid max-w-5xl items-start gap-8 px-5 py-14 md:grid-cols-2 md:gap-12">
          <div>
            <h2 id="experiments" className="text-2xl font-bold sm:text-3xl">
              A fair test, on your own days
            </h2>
            <p className="mt-4 text-ink-muted">
              Noticing that two things go together is not the same as knowing one of them matters.
              Perhaps you walk on the evenings you eat lighter. So a random draw decides which days
              have the habit, and the plan is fixed before the first one.
            </p>
            <p className="mt-3 text-ink-muted">
              There is no score along the way, because a result you can watch is a result you can
              talk yourself into. At the end you get one of three answers, with the range of doubt
              around it.
            </p>
          </div>
          <dl className="divide-y divide-line border-y border-line">
            {VERDICT_MEANINGS.map(({ term, meaning }) => (
              <div key={term} className="py-4">
                <dt className="text-lg font-semibold">{term}</dt>
                <dd className="mt-1 text-ink-muted">{meaning}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>

      <section aria-labelledby="what">
        <div className="mx-auto max-w-5xl px-5 pt-14">
          <h2 id="what" className="text-2xl font-bold sm:text-3xl">
            Everything it needs, in one place
          </h2>
          <ul className="mt-8 grid gap-5 sm:grid-cols-2">
            {WHAT_IT_DOES.map((item) => (
              <Card as="li" key={item.title}>
                <span className="inline-flex h-9 w-9 items-center justify-center rounded-[var(--radius-control)] border border-line bg-canvas text-brand-ink">
                  <Icon name={item.icon} size="1.25rem" />
                </span>
                <h3 className="mt-4 text-lg font-semibold tracking-tight">{item.title}</h3>
                <p className="dl-measure mt-2 text-ink-muted">{item.body}</p>
              </Card>
            ))}
          </ul>
        </div>
      </section>

      <section aria-labelledby="honest" className="mx-auto max-w-5xl px-5 py-14">
        <h2 id="honest" className="text-2xl font-bold sm:text-3xl">
          What DiaLog will never do
        </h2>
        <div className="mt-6 grid gap-5 sm:grid-cols-3">
          <Card>
            <h3 className="font-semibold">It won&apos;t practise medicine</h3>
            <p className="mt-2 text-ink-muted">
              No diagnoses, no dose calculations, no instructions about your medication. DiaLog
              describes your data and helps you take good questions to your healthcare professional.
            </p>
          </Card>
          <Card>
            <h3 className="font-semibold">It won&apos;t guess</h3>
            <p className="mt-2 text-ink-muted">
              Every observation carries how many of your records it is based on. When there is not
              enough, DiaLog says &ldquo;not enough data yet&rdquo; instead of inventing a pattern.
            </p>
          </Card>
          <Card>
            <h3 className="font-semibold">It won&apos;t alarm you</h3>
            <p className="mt-2 text-ink-muted">
              One unusual reading is not an emergency. DiaLog explains context calmly and reserves
              stronger wording for the few situations that genuinely warrant it.
            </p>
          </Card>
        </div>
      </section>

      <div className="border-t border-line bg-surface-sunken">
        <div className="mx-auto grid max-w-5xl gap-8 px-5 py-14 sm:grid-cols-2">
          <section aria-labelledby="access">
            <h2 id="access" className="text-2xl font-bold sm:text-3xl">
              Built to be readable
            </h2>
            <p className="mt-4 text-ink-muted">
              Large type, generous spacing, big buttons and short forms. Full keyboard and screen
              reader support, and every chart comes with the same information as text and as a
              table. Status is never shown by colour alone. There is always a label and an icon too.
            </p>
            <p className="mt-4">
              <Link href="/accessibility" className="font-semibold underline underline-offset-4">
                Read our accessibility commitment
              </Link>
            </p>
          </section>
          <section aria-labelledby="privacy">
            <h2 id="privacy" className="text-2xl font-bold sm:text-3xl">
              Your data stays yours
            </h2>
            <p className="mt-4 text-ink-muted">
              Health records are stored in your own account and never sold or used for advertising.
              The assistant runs on a local, no-network explanation engine by default. If you
              consent to an external AI provider, it receives findings that cover at least five of
              your records and what you type to the assistant, but not your stored readings.
            </p>
            <p className="mt-4">
              <Link href="/privacy" className="font-semibold underline underline-offset-4">
                Read the privacy notice
              </Link>
            </p>
          </section>
        </div>
      </div>

      <section aria-labelledby="start" className="mx-auto max-w-5xl px-5 py-14 text-center">
        <h2 id="start" className="text-2xl font-bold sm:text-3xl">
          Start with the readings you already have
        </h2>
        <p className="dl-measure mx-auto mt-4 text-ink-muted">
          Import an export from your meter software, or add a handful of readings by hand. DiaLog
          will tell you honestly when it does not yet have enough to say anything useful.
        </p>
        <div className="mt-7 flex flex-wrap justify-center gap-3">
          <ButtonLink href="/sign-up" className="text-lg">
            Create your account
          </ButtonLink>
          <ButtonLink href="/help" variant="secondary" className="text-lg">
            Read the help guide
          </ButtonLink>
        </div>
      </section>
    </>
  );
}
