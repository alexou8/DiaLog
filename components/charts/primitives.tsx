/**
 * Chart primitives.
 *
 * Charts are hand-built SVG rather than a charting library so that we control
 * the accessibility contract completely: every chart is `role="img"` with a
 * descriptive label, and every chart ships a real <table> alternative that
 * screen-reader and keyboard users can read. Charts never encode meaning in
 * colour alone — the target band is drawn as a labelled region and out-of-range
 * points use a different shape as well as a different colour.
 */
import type { ReactNode } from 'react';

import {
  Table,
  TableBody,
  TableCaption,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table';

export interface Scale {
  (value: number): number;
}

export function linearScale(domain: [number, number], range: [number, number]): Scale {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const span = d1 - d0 || 1;
  return (value: number) => r0 + ((value - d0) / span) * (r1 - r0);
}

/** Rounded "nice" tick values for an axis. */
export function ticks(min: number, max: number, count = 4): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max) || min === max) return [min];
  const raw = (max - min) / count;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((s) => s >= raw) ?? magnitude * 10;
  const out: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step)
    out.push(Number(v.toFixed(6)));
  return out;
}

/** A position in viewBox units as a percentage of the box, for HTML overlays. */
export function pct(value: number, total: number): string {
  return `${((value / total) * 100).toFixed(3)}%`;
}

/**
 * Why chart text is HTML laid over the SVG rather than SVG <text>.
 *
 * Every chart draws in a fixed 720-unit viewBox scaled to its container. On a
 * 343px phone that scale is 0.48, so `fontSize="12"` rendered at about 5.7px,
 * and because SVG user units ignore the root font size, the larger-text
 * setting did nothing to it. HTML labels positioned by percentage sit at the
 * same coordinates (the SVG keeps its aspect ratio, so x/W and y/H map
 * exactly), stay at `text-xs` (12px, more with larger text) on every screen,
 * and reach axe's contrast check like any other text. Only marks, lines and
 * fills stay in the SVG.
 */
export function AxisLabel({
  x,
  y,
  align = 'center',
  vAlign = 'middle',
  className,
  children,
}: {
  /** Percentage strings from `pct`, or omitted to pin to that edge. */
  x?: string;
  y?: string;
  align?: 'start' | 'center' | 'end';
  vAlign?: 'top' | 'middle';
  className?: string;
  children: ReactNode;
}) {
  const translateX = align === 'center' ? '-50%' : align === 'end' ? '-100%' : '0';
  const translateY = vAlign === 'middle' ? '-50%' : '0';
  return (
    <span
      className={`absolute whitespace-nowrap leading-none ${className ?? ''}`}
      style={{ left: x, top: y, transform: `translate(${translateX}, ${translateY})` }}
    >
      {children}
    </span>
  );
}

/**
 * Wrapper providing the accessible contract shared by every chart: a caption,
 * a text summary announced to assistive technology, and a collapsible data
 * table containing the same numbers the chart draws.
 */
export function ChartFrame({
  title,
  summary,
  children,
  table,
  footer,
  method,
}: {
  title: string;
  /** One or two sentences describing what the chart shows, in plain language. */
  summary: string;
  children: ReactNode;
  table: { caption: string; head: string[]; rows: (string | number)[][] };
  footer?: ReactNode;
  /**
   * For a chart shown where space is short: how it was made. The summary then
   * moves into the disclosure with it. The chart's own label still has it.
   */
  method?: ReactNode;
}) {
  return (
    <figure className="m-0">
      <figcaption className="sr-only">{title}</figcaption>
      <div role="img" aria-label={`${title}. ${summary}`} className="w-full">
        {children}
      </div>
      {method ? null : <p className="mt-2 text-sm text-ink-muted">{summary}</p>}
      {footer}
      <details className="mt-2">
        <summary className="cursor-pointer text-sm font-semibold text-brand-ink">
          {method ? 'How to read this, and how it was made' : 'View this chart as a table'}
        </summary>
        {method ? (
          <div className="mt-2 space-y-2 text-sm text-ink-muted">
            <p>{summary}</p>
            <p>{method}</p>
          </div>
        ) : null}
        {/* One scroller, and one the keyboard can reach. The table brings its own
            horizontal scroller, which no key could move on a narrow screen. */}
        <div
          role="region"
          aria-label={table.caption}
          // Scrollable content has to take focus for arrow keys to move it (axe:
          // scrollable-region-focusable), which this lint rule cannot know.
          // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex
          tabIndex={0}
          className="mt-2 max-h-80 overflow-auto rounded-[var(--radius-control)] border border-line [&>[data-slot=table-container]]:overflow-visible"
        >
          <Table className="text-sm">
            <TableCaption className="sr-only">{table.caption}</TableCaption>
            <TableHeader className="sticky top-0 bg-surface-sunken">
              <TableRow>
                {table.head.map((h) => (
                  <TableHead key={h} scope="col" className="font-semibold text-ink">
                    {h}
                  </TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {table.rows.map((row, i) => (
                <TableRow key={i}>
                  {row.map((cell, j) => (
                    <TableCell key={j}>{cell}</TableCell>
                  ))}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </details>
    </figure>
  );
}
