/**
 * Import-time duplicate detection.
 *
 * Pure function: the caller (which has database access) supplies the set of
 * dedupeKeys already stored for the user, and this module tells them which
 * incoming records are fresh vs. duplicates — both against that existing set
 * and against each other within the same file (re-uploading the same export
 * twice, or a file that overlaps a previous one, must not double-import).
 */
import { dedupeKey } from '@/lib/domain/dedupe';
import type { NormalizedRecord } from './types';

export interface KeyedRecord<T extends NormalizedRecord = NormalizedRecord> {
  record: T;
  dedupeKey: string;
}

export interface DedupeResult {
  fresh: KeyedRecord[];
  /** Duplicates, each paired with the key that already "claimed" this dedupeKey. */
  duplicates: KeyedRecord[];
  /** How many of `duplicates` are sleep that overlaps a stored sleep. */
  overlapping?: number;
  /** How many of `duplicates` are sleep that overlaps a longer sleep in the same file. */
  overlappingInFile?: number;
  /** How many of `duplicates` hold a detail the record they match does not. */
  withUnstoredDetails?: number;
}

/**
 * What a record carries besides the fields its key is made of. Two records
 * with one key are the same event, but the second can still know more about it:
 * a blood pressure typed in without the pulse, then imported with it.
 */
export const DETAIL_FIELDS = {
  glucose: ['note'],
  meal: ['mealType', 'carbsG', 'proteinG', 'fatG', 'fiberG', 'calories'],
  medication: ['dose'],
  exercise: ['intensity', 'distanceKm', 'steps'],
  // The key holds how long was slept, not when it ended: a night with an hour
  // awake in the middle ends later than its duration says.
  sleep: ['quality', 'endedAt'],
  weight: [],
  bloodPressure: ['pulse'],
  note: [],
} as const satisfies Record<NormalizedRecord['kind'], readonly string[]>;

export type RecordDetails = Readonly<Record<string, unknown>>;

/** The details present in a record, under the names their columns have. */
export function detailsOf(record: NormalizedRecord): RecordDetails {
  const fields = record as unknown as RecordDetails;
  return Object.fromEntries(
    DETAIL_FIELDS[record.kind].flatMap((name) => {
      const value = fields[name];
      // OTHER is what an importer says when the file does not name the meal.
      const absent = value === undefined || value === null || value === '' || value === 'OTHER';
      return absent ? [] : [[name, value]];
    }),
  );
}

/** Dates are compared by the moment they stand for, not as objects. */
const comparable = (value: unknown): unknown => (value instanceof Date ? value.getTime() : value);

function hasUnstoredDetails(record: NormalizedRecord, stored: RecordDetails): boolean {
  return Object.entries(detailsOf(record)).some(
    ([name, value]) => comparable(stored[name]) !== comparable(value),
  );
}

/**
 * Counts the duplicates that would lose something by being skipped. `stored`
 * holds the details of saved records by key; a record repeated within the file
 * is compared with the one that is kept.
 */
export function countUnstoredDetails(
  { fresh, duplicates }: DedupeResult,
  stored: ReadonlyMap<string, RecordDetails>,
): number {
  const known = new Map(stored);
  for (const { record, dedupeKey } of fresh) known.set(dedupeKey, detailsOf(record));
  return duplicates.filter(({ record, dedupeKey }) => {
    const match = known.get(dedupeKey);
    return match !== undefined && hasUnstoredDetails(record, match);
  }).length;
}

/** When a stored sleep started and ended. */
export interface SleepSpan {
  takenAt: Date;
  endedAt: Date;
}

function valueFor(record: NormalizedRecord): number | null {
  switch (record.kind) {
    case 'glucose':
      return record.valueMgdl;
    case 'weight':
      return record.weightKg;
    case 'exercise':
      return record.durationMin;
    case 'sleep':
      return record.durationMin;
    case 'bloodPressure':
      return record.systolic;
    default:
      return null;
  }
}

function discriminatorFor(record: NormalizedRecord): string | null {
  switch (record.kind) {
    case 'glucose':
      return record.context;
    case 'meal':
      return record.description;
    case 'medication':
      return record.name;
    case 'exercise':
      return record.activity;
    case 'note':
      return record.text;
    case 'bloodPressure':
      return String(record.diastolic);
    default:
      return null;
  }
}

function externalIdFor(record: NormalizedRecord): string | null {
  return 'externalId' in record ? (record.externalId ?? null) : null;
}

/**
 * The type label hashed into the key. It must match what manual entry uses
 * (lib/actions/records.ts), or a reading typed in by hand and then imported
 * from the device would be stored twice.
 */
function keyTypeFor(record: NormalizedRecord): string {
  return record.kind === 'bloodPressure' ? 'bp' : record.kind;
}

/** Computes the stable dedupeKey for a single normalized record. */
export function keyRecord(record: NormalizedRecord): KeyedRecord {
  const key = dedupeKey({
    type: keyTypeFor(record),
    takenAt: record.takenAt,
    value: valueFor(record),
    discriminator: discriminatorFor(record),
    externalId: externalIdFor(record),
  });
  return { record, dedupeKey: key };
}

/**
 * Splits `records` into `fresh` and `duplicates`, checking both against
 * `existingKeys` (already persisted for this user) and against earlier
 * records in the same batch (first occurrence wins, later ones are
 * duplicates of it).
 */
export function dedupeRecords(
  records: readonly NormalizedRecord[],
  existingKeys: ReadonlySet<string> | Iterable<string> = [],
): DedupeResult {
  return dedupeKeyedRecords(records.map(keyRecord), existingKeys);
}

/**
 * Same as `dedupeRecords` for records whose keys were already computed — the
 * import service keys a file once, uses the keys to look up only the matching
 * stored rows, then splits without hashing every record a second time.
 */
export function dedupeKeyedRecords(
  keyedRecords: readonly KeyedRecord[],
  existingKeys: ReadonlySet<string> | Iterable<string> = [],
): DedupeResult {
  const seen = new Set<string>(existingKeys);
  const fresh: KeyedRecord[] = [];
  const duplicates: KeyedRecord[] = [];

  for (const keyed of keyedRecords) {
    if (seen.has(keyed.dedupeKey)) {
      duplicates.push(keyed);
    } else {
      seen.add(keyed.dedupeKey);
      fresh.push(keyed);
    }
  }

  return { fresh, duplicates };
}

/** Non-overlapping stretches of time in order, so an overlap is a binary search. */
class OccupiedTime {
  private readonly spans: { start: number; end: number }[] = [];

  constructor(initial: readonly SleepSpan[] = []) {
    // Stored sleep may overlap itself (typed in by hand), so it is merged.
    const sorted = [...initial].sort((a, b) => a.takenAt.getTime() - b.takenAt.getTime());
    for (const { takenAt, endedAt } of sorted) {
      const start = takenAt.getTime();
      const end = endedAt.getTime();
      const last = this.spans.at(-1);
      if (last && start < last.end) last.end = Math.max(last.end, end);
      else this.spans.push({ start, end });
    }
  }

  /** Index of the first span that ends after `time`. */
  private firstEndingAfter(time: number): number {
    let low = 0;
    let high = this.spans.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (this.spans[middle]!.end > time) high = middle;
      else low = middle + 1;
    }
    return low;
  }

  overlaps({ takenAt, endedAt }: SleepSpan): boolean {
    const next = this.spans[this.firstEndingAfter(takenAt.getTime())];
    return next !== undefined && next.start < endedAt.getTime();
  }

  /** Only for a span that overlaps nothing here. */
  add({ takenAt, endedAt }: SleepSpan): void {
    const start = takenAt.getTime();
    this.spans.splice(this.firstEndingAfter(start), 0, { start, end: endedAt.getTime() });
  }
}

/**
 * Nobody sleeps twice at once, so a night that overlaps another is the same
 * night, whatever its key says. Keys match on the start and length, and two
 * records of one night can disagree on both: a watch and a phone both kept it,
 * or the first export was made before the watch had finished syncing.
 *
 * A stored night is kept, never replaced. Replacing it would change a record
 * the person already has without asking, and undoing the newer import could not
 * bring it back. Between two nights in the file nothing is stored yet, so the
 * longer one is kept: it is the fuller record. The summary says what was left
 * out and, for stored sleep, how to swap them.
 */
export function setAsideOverlappingSleep(
  dedupe: DedupeResult,
  storedSleep: readonly SleepSpan[],
): DedupeResult {
  const stored = new OccupiedTime(storedSleep);
  const overlapping: KeyedRecord[] = [];
  const candidates: { entry: KeyedRecord; span: SleepSpan }[] = [];
  for (const entry of dedupe.fresh) {
    if (entry.record.kind !== 'sleep') continue;
    if (stored.overlaps(entry.record)) overlapping.push(entry);
    else candidates.push({ entry, span: entry.record });
  }

  const length = (span: SleepSpan) => span.endedAt.getTime() - span.takenAt.getTime();
  candidates.sort((a, b) => length(b.span) - length(a.span));
  const accepted = new OccupiedTime();
  const overlappingInFile: KeyedRecord[] = [];
  for (const { entry, span } of candidates) {
    if (accepted.overlaps(span)) overlappingInFile.push(entry);
    else accepted.add(span);
  }

  const setAside = new Set([...overlapping, ...overlappingInFile]);
  return {
    fresh: dedupe.fresh.filter((entry) => !setAside.has(entry)),
    duplicates: [...dedupe.duplicates, ...setAside],
    overlapping: overlapping.length,
    overlappingInFile: overlappingInFile.length,
  };
}
