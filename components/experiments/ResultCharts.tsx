import type { GlucoseUnit } from '@prisma/client';
import type { DayResult, ExperimentAnalysis } from '@/lib/experiments/analysis';
import { DAY_STATUS_LABELS } from '@/lib/experiments/describe';
import type { Habit } from '@/lib/experiments/habits';
import { formatDay } from '@/lib/experiments/progress';
import { formatChange, formatDelta } from '@/lib/analytics/format';
import { fromMgdl, maxOf, minOf, toMgdl, unitLabel } from '@/lib/domain/units';
import { ChartFrame, linearScale, ticks } from '@/components/charts/primitives';
import { ArmMark } from './ArmMark';

/**
 * Two charts, because they answer different questions on different axes: what
 * each day measured, and how big the difference is with how much doubt.
 *
 * Positions are percentages of an HTML row rather than SVG units. Each pair is
 * a row with its own label, and rows have to stay readable on a phone with
 * larger text, where a scaled-down SVG would squeeze twelve of them together.
 */
interface Axis {
  at: (mgdl: number) => string;
  ticks: { mgdl: number; label: string }[];
}

function buildAxis(values: number[], unit: GlucoseUnit): Axis {
  const low = Math.min(0, minOf(values) ?? 0);
  const high = Math.max(0, maxOf(values) ?? 0);
  const pad = Math.max(6, (high - low) * 0.08);
  const scale = linearScale([low - pad, high + pad], [0, 100]);
  // Round numbers in the unit the person reads, not in the stored one.
  const steps = ticks(fromMgdl(low - pad, unit), fromMgdl(high + pad, unit), 4);
  return {
    at: (mgdl) => `${scale(mgdl).toFixed(2)}%`,
    ticks: steps.map((value) => ({
      mgdl: toMgdl(value, unit),
      label: value > 0 ? `+${value}` : String(value),
    })),
  };
}

function Gridlines({ axis }: { axis: Axis }) {
  return (
    <>
      {axis.ticks.map((t) => (
        <span
          key={t.mgdl}
          className={`absolute inset-y-0 w-px ${t.mgdl === 0 ? 'bg-ink-muted' : 'bg-line'}`}
          style={{ left: axis.at(t.mgdl) }}
        />
      ))}
    </>
  );
}

function AxisRow({ axis, label }: { axis: Axis; label: string }) {
  return (
    <>
      <div className="relative mt-1 h-5 text-xs text-ink-muted">
        {axis.ticks.map((t) => (
          <span
            key={t.mgdl}
            className="dl-numeric absolute -translate-x-1/2"
            style={{ left: axis.at(t.mgdl) }}
          >
            {t.label}
          </span>
        ))}
      </div>
      <p className="text-center text-xs text-ink-muted">{label}</p>
    </>
  );
}

const ROW = 'grid grid-cols-[4.75rem_minmax(0,1fr)] items-center gap-2 sm:grid-cols-[8rem_1fr]';

/** One row per pair, both days on one scale, joined by a line. */
export function PairedDaysChart({
  days,
  habit,
  unit,
  locale,
}: {
  days: readonly DayResult[];
  habit: Habit;
  unit: GlucoseUnit;
  locale: string;
}) {
  const measured = days.flatMap((d) => (d.changeMgdl === null ? [] : [d.changeMgdl]));
  if (measured.length === 0) return null;
  const axis = buildAxis(measured, unit);
  const pairs = [...new Set(days.map((d) => d.blockIndex))].map((index) => {
    const pair = days.filter((d) => d.blockIndex === index);
    return {
      index,
      first: pair.find((d) => d.position === 0)!,
      habitDay: pair.find((d) => d.arm === 'HABIT')!,
      usualDay: pair.find((d) => d.arm === 'USUAL')!,
    };
  });
  const complete = pairs.filter(
    (p) => p.habitDay.changeMgdl !== null && p.usualDay.changeMgdl !== null,
  );
  const lower = complete.filter((p) => p.habitDay.changeMgdl! < p.usualDay.changeMgdl!).length;
  const cell = (d: DayResult) =>
    d.changeMgdl === null ? DAY_STATUS_LABELS[d.status] : formatChange(d.changeMgdl, unit);

  return (
    <ChartFrame
      title={`Change in glucose after ${habit.mealName}, pair by pair`}
      summary={
        complete.length === 0
          ? 'No pair has both days measured. Each mark is one day.'
          : `In ${lower} of the ${complete.length} complete pairs, the change was lower on the ${habit.habitDay.toLowerCase()}. Each row is one pair of neighbouring days.`
      }
      table={{
        caption: `Each pair of days with the change in glucose after ${habit.mealName} on both, or why it was not measured.`,
        head: ['Pair', 'First day', habit.habitDay, habit.usualDay, 'Difference'],
        rows: pairs.map((p) => [
          p.index + 1,
          formatDay(p.first.dayKey, locale),
          cell(p.habitDay),
          cell(p.usualDay),
          p.habitDay.changeMgdl === null || p.usualDay.changeMgdl === null
            ? 'Pair not complete'
            : formatChange(p.habitDay.changeMgdl - p.usualDay.changeMgdl, unit),
        ]),
      }}
    >
      <div className="mb-3 flex flex-wrap gap-x-5 gap-y-1 text-sm">
        <span className="flex items-center gap-2">
          <ArmMark arm="HABIT" /> {habit.habitDay}
        </span>
        <span className="flex items-center gap-2">
          <ArmMark arm="USUAL" /> {habit.usualDay}
        </span>
      </div>
      {pairs.map(({ index, first, habitDay, usualDay }) => {
        const both = habitDay.changeMgdl !== null && usualDay.changeMgdl !== null;
        const missing = habitDay.changeMgdl === null && usualDay.changeMgdl === null;
        return (
          <div key={index} className={ROW}>
            <span className="text-xs leading-tight text-ink-muted">
              {formatDay(first.dayKey, locale, { month: 'short', day: 'numeric' })}
              {both ? null : (
                <span className="block font-medium text-ink">
                  {missing ? 'Not measured' : 'One day only'}
                </span>
              )}
            </span>
            <div className="relative h-9">
              <Gridlines axis={axis} />
              {both ? (
                <span
                  className="absolute top-1/2 h-0.5 -translate-y-1/2 bg-line-strong"
                  style={{
                    left: axis.at(Math.min(habitDay.changeMgdl!, usualDay.changeMgdl!)),
                    right: `calc(100% - ${axis.at(Math.max(habitDay.changeMgdl!, usualDay.changeMgdl!))})`,
                  }}
                />
              ) : null}
              {[usualDay, habitDay].map((d) =>
                d.changeMgdl === null ? null : (
                  <span
                    key={d.arm}
                    title={`${d.arm === 'HABIT' ? habit.habitDay : habit.usualDay}, ${formatDay(d.dayKey, locale)}: ${formatChange(d.changeMgdl, unit)}`}
                    className="absolute top-0 flex h-9 w-6 -translate-x-1/2 items-center justify-center"
                    style={{ left: axis.at(d.changeMgdl) }}
                  >
                    <ArmMark arm={d.arm} className="ring-2 ring-surface" />
                  </span>
                ),
              )}
            </div>
          </div>
        );
      })}
      <div className={ROW}>
        <span />
        <div>
          <AxisRow
            axis={axis}
            label={`Change from before ${habit.mealName} (${unitLabel(unit)})`}
          />
        </div>
      </div>
    </ChartFrame>
  );
}

/** The average difference with its interval, against zero and the size the plan looked for. */
export function DifferenceChart({
  analysis,
  worthwhileMgdl,
  habit,
  unit,
  method,
}: {
  analysis: ExperimentAnalysis;
  worthwhileMgdl: number;
  habit: Habit;
  unit: GlucoseUnit;
  /** See `ChartFrame`. */
  method?: string;
}) {
  const { differenceMgdl, interval } = analysis;
  if (differenceMgdl === null || interval === null) return null;
  const axis = buildAxis([interval.low, interval.high, differenceMgdl, -worthwhileMgdl], unit);
  const worthwhile = formatDelta(worthwhileMgdl, unit);

  return (
    <ChartFrame
      method={method}
      title={`Average difference, ${habit.habitDays} minus ${habit.usualDays}`}
      summary={`The mark is the average difference and the bar is its plausible range (95% interval). Left of zero means a lower change on ${habit.habitDays}. The dashed line is ${worthwhile} less, the size this plan set out to find.`}
      table={{
        caption: `Average difference in glucose change, ${habit.habitDays} minus ${habit.usualDays}, with its 95% interval.`,
        head: ['Measure', 'Value'],
        rows: [
          ['Average difference', formatChange(differenceMgdl, unit)],
          ['Low end of the 95% interval', formatChange(interval.low, unit)],
          ['High end of the 95% interval', formatChange(interval.high, unit)],
          ['Size the plan set out to find', formatChange(-worthwhileMgdl, unit)],
        ],
      }}
    >
      <div className="px-3">
        <div className="relative h-16">
          <Gridlines axis={axis} />
          <span
            className="absolute inset-y-0 border-l-2 border-dashed border-ink-muted"
            style={{ left: axis.at(-worthwhileMgdl) }}
          />
          <span
            className="absolute top-1/2 h-2.5 -translate-y-1/2 rounded-full border border-brand bg-brand-soft"
            style={{
              left: axis.at(interval.low),
              right: `calc(100% - ${axis.at(interval.high)})`,
            }}
          />
          <span
            title={`Average difference: ${formatChange(differenceMgdl, unit)}`}
            className="absolute top-1/2 size-4 -translate-x-1/2 -translate-y-1/2 rotate-45 bg-brand ring-2 ring-surface"
            style={{ left: axis.at(differenceMgdl) }}
          />
        </div>
        <AxisRow axis={axis} label={`Difference (${unitLabel(unit)})`} />
      </div>
    </ChartFrame>
  );
}
