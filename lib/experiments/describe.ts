/**
 * Plain-language wording for plans, days and results.
 *
 * Every sentence an experiment shows is built here from fixed templates, and
 * tests/unit/experiments/wording.test.ts runs all of them through the same
 * medical-safety filter the assistant's answers pass (lib/ai/guardrails.ts).
 * Results also pass it at run time, because they contain computed values.
 * The wording says what the days showed. It never says what to do about it.
 */
import type { GlucoseUnit } from '@prisma/client';
import { checkTextsSafety } from '@/lib/ai/guardrails';
import { formatChange, formatDelta } from '@/lib/analytics/format';
import type { DayResult, DayStatus, ExperimentAnalysis, Verdict } from './analysis';
import { canAnswer, MIN_BLOCKS_TO_ANSWER, requiredBlocks, smallestPValue } from './design';
import type { Habit } from './habits';

export const VERDICT_LABELS: Record<Verdict, string> = {
  supported: 'Supported',
  'not-supported': 'Not supported',
  inconclusive: 'Inconclusive',
};

export const DAY_STATUS_LABELS: Record<DayStatus, string> = {
  usable: 'Measured',
  'no-meal': 'Meal not logged',
  'no-reading-before': 'No reading in the 30 minutes before eating',
  'no-reading-after': 'No reading 1 to 3 hours after eating',
  'recent-earlier-meal': 'Another meal in the hour before',
  'next-meal-too-soon': 'Another meal before the first reading afterwards',
  pending: 'Waiting for the day to finish',
  'not-reached': 'Not reached',
};

/** 0.0078125 -> "0.008", 0.125 -> "0.125", 0.03125 -> "0.031". */
export function formatP(p: number): string {
  if (p >= 0.9995) return '1';
  if (p < 0.001) return 'less than 0.001';
  return p.toFixed(3);
}

/** What a design of this size can and cannot show, before anyone commits to it. */
export function describeDesignLimit(blocks: number): string {
  const p = formatP(smallestPValue(blocks));
  if (!canAnswer(blocks)) {
    return `Too small to answer. Even if every pair of days agreed, chance alone could still produce that 1 time in ${2 ** (blocks - 1)} (p = ${p}, and the plan needs 0.05 or less). It takes at least ${MIN_BLOCKS_TO_ANSWER} pairs. Good only as a practice run.`;
  }
  const spare = blocks - requiredBlocks(blocks);
  const slack =
    spare === 0
      ? 'Every single day has to be measured: one missed reading and it cannot answer.'
      : `Can lose up to ${spare} pairs to missed readings and still answer.`;
  return `${slack} Smallest possible p-value ${p}.`;
}

function listCounts(entries: [string, number][]): string {
  return entries.map(([label, n]) => `${label} (${n})`).join(', ');
}

export interface DayAccount {
  planned: number;
  measured: number;
  /** One entry per reason, most common first. */
  missing: { status: DayStatus; count: number }[];
  followed: number;
  notFollowed: number;
  notRecorded: number;
}

/** Every planned day, accounted for. */
export function accountForDays(days: readonly DayResult[]): DayAccount {
  const missing = new Map<DayStatus, number>();
  for (const d of days) {
    if (d.status !== 'usable') missing.set(d.status, (missing.get(d.status) ?? 0) + 1);
  }
  // A day the experiment never got to has no plan to follow.
  const reached = days.filter((d) => d.status !== 'not-reached');
  return {
    planned: days.length,
    measured: days.filter((d) => d.status === 'usable').length,
    missing: [...missing]
      .map(([status, count]) => ({ status, count }))
      .sort((a, b) => b.count - a.count),
    followed: reached.filter((d) => d.adherence === 'FOLLOWED').length,
    notFollowed: reached.filter((d) => d.adherence === 'NOT_FOLLOWED').length,
    notRecorded: reached.filter((d) => d.adherence === null).length,
  };
}

export interface ResultText {
  headline: string;
  /** The difference on its own: "1.7 mmol/L lower". */
  estimate: string;
  /** Its 95% interval in words, or why there is none. */
  range: string;
  /** What was measured, with the uncertainty. */
  finding: string;
  /** Why that adds up to this verdict. */
  meaning: string;
  /** Missing and not-followed days. Always present. */
  days: string;
}

const SAFE_FALLBACK: ResultText = {
  headline: 'Your result is in the chart and table below.',
  estimate: 'See the chart below',
  range: 'See the chart below',
  finding: 'Each planned day is listed with what was measured.',
  meaning: 'Please talk your results through with your care team.',
  days: 'Days without a measurement are listed with the reason.',
};

/** "A to B lower", "A lower to B higher", or "A to B higher". */
function describeInterval(low: number, high: number, unit: GlucoseUnit): string {
  const size = (v: number) => formatDelta(v, unit);
  const number = (v: number) => size(v).split(' ')[0];
  // An end that rounds to zero reads oddly as "between 0.0 and 2.0 smaller".
  const nil = (v: number) => Number.parseFloat(size(v)) === 0;
  if (nil(low) && nil(high)) return 'almost no difference either way';
  if (nil(high) && low < 0) return `anywhere from almost no difference to ${size(low)} lower`;
  if (nil(low) && high > 0) return `anywhere from almost no difference to ${size(high)} higher`;
  if (high <= 0) return `between ${number(high)} and ${size(low)} lower`;
  if (low >= 0) return `between ${number(low)} and ${size(high)} higher`;
  return `anywhere from ${size(low)} lower to ${size(high)} higher`;
}

export function describeResult(
  habit: Habit,
  analysis: ExperimentAnalysis,
  days: readonly DayResult[],
  worthwhileMgdl: number,
  unit: GlucoseUnit,
): ResultText {
  const { completeBlocks, requiredBlocks: needed, plannedBlocks, interval } = analysis;
  const worthwhile = formatDelta(worthwhileMgdl, unit);
  const pairs = (n: number) => `${n} ${n === 1 ? 'pair' : 'pairs'} of days`;

  // The test asked whether a drop of the planned size can be ruled out. It says
  // nothing about how large a rise might be, so when the habit days came out
  // higher that is said, with its size, rather than folded into "small".
  const gap = analysis.differenceMgdl === null ? '' : formatDelta(analysis.differenceMgdl, unit);
  // Too small to show in this unit, so it is given no direction anywhere.
  const same = Number.parseFloat(gap) === 0;
  const higherBy = (analysis.differenceMgdl ?? 0) > 0 && !same ? gap : null;

  // The measurement is a signed change, so "rose more" is true only when both
  // kinds of day went up. Otherwise the change itself is called lower or
  // higher, never where glucose finished: 200 to 160 is a lower change than 120
  // to 100, and finishes higher.
  const { habitMeanMgdl, usualMeanMgdl } = analysis;
  const rose = (habitMeanMgdl ?? 0) > 0 && (usualMeanMgdl ?? 0) > 0;
  const worthwhileDrop = rose
    ? `a drop of ${worthwhile} or more`
    : `a change ${worthwhile} or more lower`;
  const compared = (whenRising: string, otherwise: string) =>
    rose
      ? `your glucose rose ${whenRising} after ${habit.mealName} on ${habit.habitDays}`
      : `your glucose change after ${habit.mealName} was ${otherwise} on ${habit.habitDays}, measured from before eating`;
  const aboutTheSame = `the change after ${habit.mealName} was about the same on ${habit.habitDays} and ${habit.usualDays}`;
  const headlines: Record<ExperimentAnalysis['reason'], string> = {
    'smaller-rise': same
      ? `Supported, but too small to show: ${aboutTheSame}.`
      : interval && interval.low > -worthwhileMgdl
        ? `Supported, but the difference is small: ${compared('less', 'lower')}.`
        : `Supported: ${compared('less', 'lower')}.`,
    'larger-rise': same
      ? `Not supported: ${aboutTheSame}.`
      : `Not supported: ${compared('more, not less,', 'higher, not lower,')}.`,
    'no-worthwhile-drop': higherBy
      ? `Not supported: ${compared(`${higherBy} more`, `${higherBy} higher`)}, and ${worthwhileDrop} is unlikely.`
      : `Not supported: ${worthwhileDrop} is unlikely.`,
    'interval-too-wide': 'Inconclusive: your days varied too much to tell the two apart.',
    'too-few-blocks': 'Inconclusive: too few complete pairs of days to judge.',
    'ended-early': 'Inconclusive: this experiment was ended before its last day.',
  };

  let finding: string;
  let estimate = 'Nothing to compare';
  const range = interval
    ? describeInterval(interval.low, interval.high, unit)
    : 'too few complete pairs of days for a range';
  if (analysis.differenceMgdl === null) {
    finding = 'No pair of days was measured on both sides, so there is no difference to report.';
  } else {
    const direction = analysis.differenceMgdl < 0 ? 'lower' : 'higher';
    estimate = same ? 'Almost none' : `${gap} ${direction}`;
    finding =
      `Across ${pairs(completeBlocks)}, the average change from before ${habit.mealName} was ${formatChange(analysis.habitMeanMgdl!, unit)} on ${habit.habitDays} and ${formatChange(analysis.usualMeanMgdl!, unit)} on ${habit.usualDays}: ` +
      (same ? 'no difference to speak of.' : `${gap} ${direction}.`) +
      (interval
        ? ` The plausible range (95% interval) is ${range}.`
        : ' With this few pairs there is no meaningful range to give.');
  }

  const p = analysis.pValue === null ? '' : formatP(analysis.pValue);
  const meanings: Record<ExperimentAnalysis['reason'], string> = {
    'smaller-rise':
      `If the habit made no difference, drawing the days in a random order would give a gap at least this large, in either direction, with probability ${p}. The plan set 0.05 as the line before the first day.` +
      (interval && interval.low > -worthwhileMgdl
        ? ` The difference passes that line but is small: under ${worthwhile}, the size this plan set out to find.`
        : ''),
    'larger-rise': `${same ? 'The difference is too small to show here' : 'The difference went the other way from the question'}, and a random order of days would give a gap at least this large, in either direction, with probability ${p}.`,
    'no-worthwhile-drop':
      `The range leaves out ${worthwhileDrop}, the size this plan set out to find.` +
      (interval && interval.low < 0 && Number.parseFloat(formatDelta(interval.low, unit)) > 0
        ? ` The change on ${habit.habitDays} may still be a little lower.`
        : '') +
      (higherBy && interval
        ? ` The change may be higher still: the range reaches ${formatDelta(interval.high, unit)} higher, and chance alone could give a gap at least this large, in either direction, with probability ${p}.`
        : ''),
    'interval-too-wide': `The range still includes both no difference and ${worthwhileDrop}, so these days fit either answer (p = ${p}). That is not the same as showing the habit does nothing.`,
    'too-few-blocks': `The plan needed ${needed} complete pairs out of ${plannedBlocks} before it would answer, and ${completeBlocks} had a usable reading on both days. That minimum was fixed before the first day.`,
    'ended-early': `Stopping part-way can make a lucky run look like a result, so an experiment ended early is never marked supported or not supported. The numbers describe the ${pairs(completeBlocks)} that were measured, nothing more.`,
  };

  const account = accountForDays(days);
  const missing = account.planned - account.measured;
  const daysText =
    `${account.measured} of ${account.planned} planned days were measured.` +
    (missing > 0
      ? ` Not measured: ${listCounts(account.missing.map((r) => [DAY_STATUS_LABELS[r.status].toLowerCase(), r.count]))}.`
      : '') +
    ` You marked ${account.followed} ${account.followed === 1 ? 'day' : 'days'} as followed and ${account.notFollowed} as not followed` +
    (account.notRecorded > 0 ? `, and left ${account.notRecorded} unmarked.` : '.') +
    ' Days are compared by what was planned, followed or not, because leaving out the days that did not go to plan would tilt the comparison.';

  const text: ResultText = {
    headline: headlines[analysis.reason],
    estimate,
    range,
    finding,
    meaning: meanings[analysis.reason],
    days: daysText,
  };
  return checkTextsSafety(Object.values(text)).safe ? text : SAFE_FALLBACK;
}
