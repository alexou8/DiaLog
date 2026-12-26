/**
 * Apple Health sleep rows into nights.
 *
 * Health stores sleep as many short category samples: one per stage, one per
 * waking, one for time in bed, and a full set from every phone, watch and app
 * that recorded the night. Each sample is an interval, not a night, so storing
 * them one by one turned a single night into a dozen sessions, counted lying
 * awake as sleep, and counted a night seen by two devices twice.
 *
 * The rules, in order:
 *   - asleep intervals are merged by union, so overlap is counted once;
 *   - time any source marked awake is taken out, even if another source has a
 *     longer unbroken block over it;
 *   - asleep and awake intervals less than NIGHT_GAP apart are one night;
 *   - time in bed is never counted as sleep and never joins two nights. A night
 *     with nothing else becomes a visible issue: its sleep length is unknown.
 */
import { pushIfStorable } from '../normalize';
import type { NormalizedRecord, RowIssue } from '../types';

export type SleepState = 'asleep' | 'awake' | 'inBed';

export interface SleepSegment {
  state: SleepState;
  start: number;
  end: number;
  rowNumber: number;
  raw: Record<string, unknown>;
  rawRow: string;
}

const CATEGORY_PREFIX = 'HKCategoryValueSleepAnalysis';

/**
 * A gap this long between recorded sleep starts a new session. Long enough to
 * bridge an unrecorded waking in the night, short enough to leave an afternoon
 * nap on its own. The gap itself is never counted as sleep.
 */
const NIGHT_GAP_MS = 2 * 60 * 60_000;

/** Reads the category value; null when it is one this importer does not know. */
export function sleepState(value: string | undefined): SleepState | null {
  const name = value?.trim().replace(CATEGORY_PREFIX, '');
  switch (name) {
    case 'InBed':
      return 'inBed';
    case 'Awake':
      return 'awake';
    // `Asleep` is the name used before iOS 16 split sleep into stages.
    case 'Asleep':
    case 'AsleepUnspecified':
    case 'AsleepCore':
    case 'AsleepDeep':
    case 'AsleepREM':
      return 'asleep';
    default:
      return null;
  }
}

interface Interval {
  start: number;
  end: number;
}

/** Sorted, non-overlapping intervals covering the same time as the input. */
function union(intervals: readonly Interval[]): Interval[] {
  const merged: Interval[] = [];
  for (const { start, end } of [...intervals].sort((a, b) => a.start - b.start)) {
    const last = merged[merged.length - 1];
    if (last && start <= last.end) last.end = Math.max(last.end, end);
    else merged.push({ start, end });
  }
  return merged;
}

/** `from` with `cut` removed. Both must be sorted and non-overlapping. */
function subtract(from: readonly Interval[], cut: readonly Interval[]): Interval[] {
  const left: Interval[] = [];
  for (const interval of from) {
    let start = interval.start;
    for (const c of cut) {
      if (c.end <= start || c.start >= interval.end) continue;
      if (c.start > start) left.push({ start, end: c.start });
      start = c.end;
    }
    if (start < interval.end) left.push({ start, end: interval.end });
  }
  return left;
}

/** Groups asleep and awake segments into sessions, earliest first. */
function groupSessions(segments: readonly SleepSegment[]): SleepSegment[][] {
  const sessions: SleepSegment[][] = [];
  let end = Number.NEGATIVE_INFINITY;
  for (const segment of [...segments].sort((a, b) => a.start - b.start)) {
    const current = sessions[sessions.length - 1];
    if (current && segment.start - end < NIGHT_GAP_MS) current.push(segment);
    else sessions.push([segment]);
    end = Math.max(end, segment.end);
  }
  return sessions;
}

/**
 * Turns every usable sleep row into nights, pushed onto `records`. A row that
 * ends up in no night is pushed onto `issues`. Returns the note to show the
 * person when rows were combined, or null.
 */
export function pushNights(
  segments: readonly SleepSegment[],
  records: NormalizedRecord[],
  issues: RowIssue[],
): string | null {
  const sessions = groupSessions(segments.filter((s) => s.state !== 'inBed'));
  const inBed = new Set(segments.filter((s) => s.state === 'inBed'));
  let nights = 0;
  let rowsUsed = 0;

  for (const session of sessions) {
    const asleep = subtract(
      union(session.filter((s) => s.state === 'asleep')),
      union(session.filter((s) => s.state === 'awake')),
    );
    const first = asleep[0];
    const last = asleep[asleep.length - 1];
    const durationMin = Math.round(
      asleep.reduce((total, { start, end }) => total + end - start, 0) / 60_000,
    );
    if (!first || !last || durationMin <= 0) {
      for (const row of session) {
        issues.push({
          rowNumber: row.rowNumber,
          code: 'MISSING_VALUE',
          message: 'Only time awake was recorded here, so there is no sleep to add.',
          rawRow: row.rawRow,
        });
      }
      continue;
    }

    const covering = [...inBed].filter((b) => b.start < last.end && b.end > first.start);
    for (const row of covering) inBed.delete(row);
    const rows = [...session, ...covering].sort((a, b) => a.rowNumber - b.rowNumber);
    const before = records.length;
    pushIfStorable(
      records,
      issues,
      {
        kind: 'sleep',
        takenAt: new Date(first.start),
        endedAt: new Date(last.end),
        durationMin,
        raw: { segments: rows.map((row) => row.raw) },
      },
      rows[0]!.rowNumber,
      rows[0]!.rawRow,
    );
    if (records.length > before) {
      nights += 1;
      rowsUsed += rows.length;
    }
  }

  for (const row of inBed) {
    issues.push({
      rowNumber: row.rowNumber,
      code: 'MISSING_VALUE',
      message: 'Only time in bed was recorded here, so the length of sleep is not known.',
      rawRow: row.rawRow,
    });
  }

  if (rowsUsed <= nights) return null;
  return `Apple Health splits sleep into many short rows. ${rowsUsed} sleep rows were combined into ${nights} ${nights === 1 ? 'night or nap' : 'nights or naps'}, counting overlapping records once and leaving out time marked awake.`;
}
