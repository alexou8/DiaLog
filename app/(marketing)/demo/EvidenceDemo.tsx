'use client';

import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { EVIDENCE_TONE } from '@/components/InsightCardView';
import { Badge, Button } from '@/components/ui';
import {
  Table,
  TableBody,
  TableCaption,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table';
import {
  analyseDemoDays,
  DEMO_MAX_DAYS,
  DEMO_PRESETS,
  type DemoAnalysis,
  type DemoRow,
  gradeSteps,
  type GradeTimeline,
} from '@/lib/demo/evidence-demo';
import { EVIDENCE_LABELS, type EvidenceLevel } from '@/lib/domain/evidence';

const START_DAYS = 14;
const LEVELS: readonly EvidenceLevel[] = ['INSUFFICIENT', 'EARLY', 'EMERGING', 'CONSISTENT'];

function gradeLabel(level: EvidenceLevel): string {
  return EVIDENCE_LABELS[level].label;
}

function dayCount(days: number): string {
  return `${days} ${days === 1 ? 'day' : 'days'}`;
}

/** "2 emerging patterns, 3 early signals, 1 without enough data" */
function tally(analysis: DemoAnalysis): string {
  const count = (level: EvidenceLevel) => analysis.rows.filter((r) => r.level === level).length;
  const noun = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;
  const parts = [
    count('CONSISTENT') ? noun(count('CONSISTENT'), 'consistent pattern') : null,
    count('EMERGING') ? noun(count('EMERGING'), 'emerging pattern') : null,
    count('EARLY') ? noun(count('EARLY'), 'early signal') : null,
    count('INSUFFICIENT') ? `${count('INSUFFICIENT')} without enough data` : null,
  ];
  return parts.filter(Boolean).join(', ');
}

export function EvidenceDemo({ timeline }: { timeline: GradeTimeline }) {
  const sliderId = useId();
  const [days, setDays] = useState(START_DAYS);
  // Where the visitor came from, so a row can say what its grade used to be.
  // While dragging that is the start of the drag, not the previous pixel.
  const [previousDays, setPreviousDays] = useState(START_DAYS);
  const dragStart = useRef<number | null>(null);

  const analysis = useMemo(() => analyseDemoDays(days), [days]);

  function goTo(next: number) {
    if (next === days) return;
    setPreviousDays(dragStart.current ?? days);
    setDays(next);
  }

  const nextChange = useMemo(() => {
    const changeDays = Object.values(timeline).flatMap((levels) =>
      gradeSteps(levels).map((s) => s.day),
    );
    const later = changeDays.filter((day) => day > days);
    return later.length > 0 ? Math.min(...later) : null;
  }, [timeline, days]);

  const summary = `${analysis.counts.glucose} readings and ${analysis.counts.meals} meals: ${tally(analysis)}.`;

  // Announced once the control settles. A live region updated on every step of
  // a drag would queue ninety sentences.
  const [announcement, setAnnouncement] = useState('');
  useEffect(() => {
    if (days === previousDays) return;
    const timer = setTimeout(
      () => setAnnouncement(`${dayCount(days)} of history. ${summary}`),
      500,
    );
    return () => clearTimeout(timer);
  }, [days, previousDays, summary]);

  return (
    <section aria-labelledby="evidence" className="dl-rule mt-14 pt-10">
      <h2 id="evidence" className="text-xl font-bold sm:text-2xl">
        Before any experiment: what your records can say
      </h2>
      <p className="dl-measure mt-3 mb-6 text-ink-muted">
        Give DiaLog three days of readings and it declines to answer. Give it two months and some
        answers firm up, some stay hints, and one never comes. Move the control and see which.
      </p>

      <div className="sticky top-0 z-10 [@media(max-height:32rem)]:static -mx-5 border-y border-line bg-surface px-5 py-3 sm:mx-0 sm:rounded-[var(--radius-card)] sm:border sm:px-6 sm:py-4">
        <div className="flex items-baseline justify-between gap-4">
          <label htmlFor={sliderId} className="flex items-baseline gap-2 font-semibold">
            {/* Not an <output>: that is a live region, and would announce every
                step of a drag. The debounced status below speaks instead. */}
            <span className="dl-numeric min-w-[2ch] text-right text-4xl leading-none sm:text-5xl">
              {days}
            </span>
            <span>{days === 1 ? 'day' : 'days'} of history</span>
          </label>
          <Button
            variant="secondary"
            size="sm"
            aria-disabled={nextChange === null}
            className="aria-disabled:opacity-60"
            onClick={() => {
              if (nextChange !== null) goTo(nextChange);
            }}
          >
            {nextChange === null ? 'No more changes' : 'Next grade change'}
          </Button>
        </div>
        <input
          id={sliderId}
          type="range"
          min={1}
          max={DEMO_MAX_DAYS}
          value={days}
          // A fixed name: the visible label carries the current value, which
          // would otherwise be read twice and change under the reader.
          aria-label="Days of history"
          aria-valuetext={`${dayCount(days)} of history`}
          onPointerDown={() => {
            dragStart.current = days;
          }}
          onPointerUp={() => {
            dragStart.current = null;
          }}
          onPointerCancel={() => {
            dragStart.current = null;
          }}
          onChange={(event) => goTo(Number(event.target.value))}
          className="mt-1 block h-11 w-full cursor-pointer accent-brand"
        />
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
          <div
            role="group"
            aria-label="Jump to a length of history"
            className="flex flex-wrap gap-1"
          >
            {DEMO_PRESETS.map((preset) => (
              <Button
                key={preset}
                variant="ghost"
                size="sm"
                aria-pressed={days === preset}
                aria-label={dayCount(preset)}
                className="min-w-11 px-2 aria-pressed:bg-brand-soft aria-pressed:text-brand-ink"
                onClick={() => goTo(preset)}
              >
                {preset}
              </Button>
            ))}
          </div>
          <p className="hidden text-sm text-ink-muted sm:block">{summary}</p>
        </div>
        <p className="sr-only" role="status">
          {announcement}
        </p>
      </div>

      <ul className="mt-2">
        {analysis.rows.map((row) => (
          <EvidenceRow
            key={row.kind}
            row={row}
            days={days}
            levels={timeline[row.kind]!}
            previousDays={previousDays}
          />
        ))}
      </ul>

      <details className="mt-4">
        {/* Clears the sticky control when tabbing backwards onto it. */}
        <summary className="scroll-mt-52 cursor-pointer font-semibold text-brand-ink">
          View the grade steps as a table
        </summary>
        <div className="mt-3 rounded-[var(--radius-control)] border border-line">
          <Table className="text-sm">
            <TableCaption className="sr-only">
              The first day of history at which each question reaches each grade
            </TableCaption>
            <TableHeader className="bg-surface-sunken">
              <TableRow>
                <TableHead scope="col">Question</TableHead>
                {LEVELS.slice(1).map((level) => (
                  <TableHead key={level} scope="col">
                    {gradeLabel(level)}
                  </TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {analysis.rows.map(({ kind, question }) => (
                <TableRow key={kind}>
                  <TableHead scope="row" className="font-normal whitespace-normal">
                    {question}
                  </TableHead>
                  {LEVELS.slice(1).map((level) => {
                    const step = gradeSteps(timeline[kind]!).find((s) => s.level === level);
                    return (
                      <TableCell key={level}>{step ? `Day ${step.day}` : 'Not reached'}</TableCell>
                    );
                  })}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </details>
    </section>
  );
}

function EvidenceRow({
  row,
  days,
  levels,
  previousDays,
}: {
  row: DemoRow;
  days: number;
  levels: readonly EvidenceLevel[];
  previousDays: number;
}) {
  const before = levels[previousDays - 1]!;
  const changed = previousDays !== days && before !== row.level;

  return (
    <li className="grid gap-x-10 gap-y-4 border-b border-line py-6 md:grid-cols-[minmax(0,1fr)_19rem]">
      <div>
        <h3 className="text-lg font-semibold">{row.question}</h3>
        <p className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1">
          <Badge tone={EVIDENCE_TONE[row.level]}>{gradeLabel(row.level)}</Badge>
          {changed ? (
            <span className="text-sm text-ink-muted">
              was &ldquo;{gradeLabel(before)}&rdquo; at {dayCount(previousDays)}
            </span>
          ) : null}
        </p>
        <p className="dl-measure mt-3">
          {row.answer ?? <span className="text-ink-muted">DiaLog makes no statement.</span>}
        </p>
        <p className="dl-measure mt-2 text-sm text-ink-muted">
          <strong className="font-semibold text-ink">Why this grade:</strong> {row.why}
        </p>
      </div>
      <div className="space-y-4">
        <GradeStairs levels={levels} days={days} />
        {row.meter ? <ThresholdMeter meter={row.meter} /> : null}
      </div>
    </li>
  );
}

const STAIR_H = 40;
const STAIR_TOP = 4;
const STAIR_BASE = 36;

function stairY(level: EvidenceLevel): number {
  return STAIR_BASE - (LEVELS.indexOf(level) / 3) * (STAIR_BASE - STAIR_TOP);
}

/**
 * The grade at every length of history, as a staircase: height is the grade,
 * so it reads without colour. The part beyond the chosen day is dashed.
 */
function GradeStairs({ levels, days }: { levels: readonly EvidenceLevel[]; days: number }) {
  const clip = useId();
  const steps = gradeSteps(levels);
  const line = levels
    .map((level, i) => `${i === 0 ? 'M' : 'L'}${i} ${stairY(level)} H${i + 1}`)
    .join(' ');
  const label = `Grade by days of history: ${steps
    .map((s) => `${gradeLabel(s.level).toLowerCase()} from day ${s.day}`)
    .join(', ')}.`;

  return (
    <div>
      <svg
        viewBox={`0 0 ${levels.length} ${STAIR_H}`}
        preserveAspectRatio="none"
        role="img"
        aria-label={label}
        className="block h-14 w-full"
      >
        <defs>
          <clipPath id={clip}>
            <rect x="0" y="0" width={days} height={STAIR_H} />
          </clipPath>
        </defs>
        <path
          d={`${line} V${STAIR_H} H0 Z`}
          clipPath={`url(#${clip})`}
          fill="color-mix(in oklab, var(--color-brand) 16%, var(--color-surface))"
        />
        <path
          d={line}
          fill="none"
          stroke="var(--color-line-strong)"
          strokeWidth="1.5"
          strokeDasharray="3 3"
          vectorEffect="non-scaling-stroke"
        />
        <path
          d={line}
          clipPath={`url(#${clip})`}
          fill="none"
          stroke="var(--color-brand)"
          strokeWidth="2.5"
          vectorEffect="non-scaling-stroke"
        />
        <line
          x1={days}
          x2={days}
          y1="0"
          y2={STAIR_H}
          stroke="var(--color-ink)"
          strokeWidth="1.5"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
      <p className="dl-meta mt-1 flex justify-between" aria-hidden="true">
        <span>Day 1</span>
        <span>Grade by day</span>
        <span>{levels.length}</span>
      </p>
    </div>
  );
}

/** The graded count on a track, with a tick at each threshold it has to reach. */
function ThresholdMeter({ meter }: { meter: NonNullable<DemoRow['meter']> }) {
  const { n, marks } = meter;
  const top = marks[marks.length - 1]!.at * 1.15;
  const position = (value: number) => `${Math.min(100, (value / top) * 100)}%`;

  // Hidden from assistive technology: "Why this grade" beside it says the same
  // thing in a sentence.
  return (
    <div aria-hidden="true">
      <p className="dl-meta mb-2">
        Count being graded:{' '}
        <span className="dl-numeric font-semibold text-ink">
          {n === null ? `under ${marks[0]!.at}` : n}
        </span>
      </p>
      <div className="relative h-3 rounded-full border border-line-strong bg-surface-sunken">
        <div
          className="h-full rounded-full bg-brand transition-[width] duration-300"
          style={{ width: n === null ? 0 : position(n) }}
        />
        {marks.map((mark) => (
          <span
            key={mark.level}
            className="absolute -top-1 -bottom-1 w-0.5 bg-ink"
            style={{ left: position(mark.at) }}
          />
        ))}
      </div>
      <div className="dl-meta relative mt-2 h-4">
        {marks.map((mark) => (
          <span
            key={mark.level}
            className="absolute -translate-x-1/2"
            style={{ left: position(mark.at) }}
          >
            {mark.at}
          </span>
        ))}
      </div>
    </div>
  );
}
