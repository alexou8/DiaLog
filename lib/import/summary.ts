/**
 * Builds the user-facing summary of an import run: totals, per-issue-code
 * breakdown with plain-language explanations, and the assumptions (unit,
 * date order) the parser made along the way.
 */
import type { DedupeResult } from './dedupe';
import type { GlucoseUnit, ParseResult, RowIssue, RowIssueCode } from './types';

export interface IssueGroup {
  code: RowIssueCode;
  /** True when these rows were saved, without the value the issue is about. */
  partial: boolean;
  count: number;
  explanation: string;
  /** A handful of representative rows, capped so the summary stays readable. */
  examples: RowIssue[];
}

export interface ImportSummary {
  rowsTotal: number;
  rowsImported: number;
  /** Includes `rowsOverlapping`, and records repeated within the file. */
  rowsDuplicate: number;
  /** Of `rowsDuplicate`: those with a detail the matching record does not have. */
  rowsWithUnstoredDetails: number;
  /** Sleep left out because it overlaps a stored night without being identical to it. */
  rowsOverlapping: number;
  rowsRejected: number;
  /** Rows that gave a record, but without a value that could not be used. */
  rowsPartial: number;
  detectedUnit: GlucoseUnit | null;
  warnings: string[];
  issueGroups: IssueGroup[];
}

const ISSUE_EXPLANATIONS: Record<RowIssueCode, string> = {
  MISSING_TIMESTAMP:
    'These rows had no date/time value, so we could not place them on your timeline.',
  INVALID_TIMESTAMP: "These rows had a date/time value we couldn't understand.",
  INVALID_VALUE: "These rows had a value that wasn't a valid number.",
  OUT_OF_RANGE: 'These rows had a value outside what a real reading could plausibly be.',
  UNKNOWN_UNIT: "We couldn't tell whether these values were in mg/dL or mmol/L.",
  MISSING_VALUE: 'These rows were missing a required value.',
  UNSUPPORTED_ROW: "These rows didn't match a kind of record this importer understands.",
  FUTURE_TIMESTAMP:
    'These rows have a date/time more than 24 hours in the future, which usually means a device clock error.',
  PARSE_ERROR: 'These rows could not be parsed at all.',
};

const MAX_EXAMPLES_PER_CODE = 5;

export interface NothingToAdd {
  tone: 'info' | 'notice';
  title: string;
  message: string;
}

/**
 * What to tell the person when a checked file adds nothing, or null when it
 * adds something. "Every record is already in DiaLog" is claimed only when
 * nothing in the file would be lost: a rejected row, a value left out of a row,
 * or a detail the stored record does not have is not saved anywhere, and saying
 * otherwise could cost someone their only copy.
 */
export function nothingToAdd({
  rowsImported,
  rowsDuplicate,
  rowsRejected,
  rowsOverlapping = 0,
  rowsPartial = 0,
  rowsWithUnstoredDetails = 0,
}: Pick<ImportSummary, 'rowsImported' | 'rowsDuplicate' | 'rowsRejected'> &
  Partial<
    Pick<ImportSummary, 'rowsOverlapping' | 'rowsPartial' | 'rowsWithUnstoredDetails'>
  >): NothingToAdd | null {
  if (rowsImported > 0) return null;
  if (rowsOverlapping > 0) {
    // Not the same record, so not "already in DiaLog": this file may hold the
    // fuller version of the night.
    return {
      tone: 'notice',
      title: 'Nothing new to add',
      message:
        'Some of the sleep in this file covers a night that is already in DiaLog, so it was left out. Keep the file until you have read the note above.',
    };
  }
  const lost = rowsRejected + rowsPartial + rowsWithUnstoredDetails;
  if (rowsDuplicate > 0 && lost === 0) {
    return {
      tone: 'info',
      title: 'Nothing new to add',
      message:
        'Every record in this file is already in DiaLog, so there is nothing to import. Your existing records have been left exactly as they were.',
    };
  }
  if (rowsDuplicate > 0) {
    const stored = rowsDuplicate === 1 ? '1 record is' : `${rowsDuplicate} records are`;
    const rejected = rowsRejected === 1 ? '1 other row' : `${rowsRejected} other rows`;
    const partial =
      rowsPartial === 1
        ? '1 row has a value that could not be used, so that value is not saved.'
        : `${rowsPartial} rows have a value that could not be used, so those values are not saved.`;
    return {
      tone: 'notice',
      title: 'Nothing new to add',
      message: [
        `${stored} already in DiaLog.`,
        ...(rowsWithUnstoredDetails > 0
          ? [
              `${rowsWithUnstoredDetails} of them ${rowsWithUnstoredDetails === 1 ? 'has a detail' : 'have details'} in this file that the stored record lacks or has differently, and that is not saved.`,
            ]
          : []),
        ...(rowsRejected > 0 ? [`${rejected} could not be read and will not be saved.`] : []),
        ...(rowsPartial > 0 ? [partial] : []),
        'See the details above.',
      ].join(' '),
    };
  }
  if (rowsRejected > 0) {
    return {
      tone: 'notice',
      title: 'Nothing could be imported',
      message:
        'The rows in this file could not be read, so none of this file is in DiaLog. Keep the file. The list above gives the reason for each row.',
    };
  }
  return {
    tone: 'notice',
    title: 'No records found',
    message:
      'DiaLog found no records it can store in this file. Check that you exported your readings, not only a summary or a report.',
  };
}

/**
 * Groups issues by code and by whether the row was still saved, sorted by
 * descending frequency, each with a bounded example list.
 */
export function groupIssues(issues: readonly RowIssue[]): IssueGroup[] {
  const groups = new Map<string, [RowIssue, ...RowIssue[]]>();
  for (const issue of issues) {
    const key = `${issue.code}:${issue.partial ?? false}`;
    const list = groups.get(key);
    if (list) list.push(issue);
    else groups.set(key, [issue]);
  }
  return [...groups.values()]
    .map((list) => ({
      code: list[0].code,
      partial: list[0].partial ?? false,
      count: list.length,
      explanation: ISSUE_EXPLANATIONS[list[0].code],
      examples: list.slice(0, MAX_EXAMPLES_PER_CODE),
    }))
    .sort((a, b) => b.count - a.count);
}

/**
 * How many rows these issues are about. A row with two unusable values is one
 * row. Row 0 means "row unknown" (see `enforceStorageConstraints`), so each of
 * those counts.
 */
function countRows(issues: readonly RowIssue[]): number {
  const known = issues.filter((issue) => issue.rowNumber > 0);
  return new Set(known.map((issue) => issue.rowNumber)).size + (issues.length - known.length);
}

function overlapNote(count: number): string {
  const what =
    count === 1
      ? '1 night or nap in this file overlaps'
      : `${count} nights or naps in this file overlap`;
  return `${what} sleep that is already in DiaLog, so ${count === 1 ? 'it was' : 'they were'} left out and the stored sleep was kept. To use this file instead, undo the earlier import or delete that sleep entry, then import this file again.`;
}

function inFileOverlapNote(count: number): string {
  const what =
    count === 1
      ? '1 night or nap in this file overlaps a longer one'
      : `${count} nights or naps in this file overlap longer ones`;
  return `${what} in the same file. You can only sleep once at a time, so the longer record was kept and the other left out.`;
}

function unstoredDetailsNote(count: number): string {
  const what =
    count === 1
      ? '1 record in this file matches one that is already in DiaLog or earlier in the file, but has details that differ or that it lacks'
      : `${count} records in this file match ones that are already in DiaLog or earlier in the file, but have details that differ or that those lack`;
  return `${what}, such as a pulse, an amount of carbs or a wake time. DiaLog never changes a stored record, so ${count === 1 ? 'it was' : 'they were'} left out. Replacing a stored entry means deleting it and importing this file again, which also loses anything only that entry has, such as a note you wrote.`;
}

/**
 * Combines a connector's ParseResult with the dedupe pass into the final
 * summary shown to the user (and stored on ImportBatch).
 */
export function buildImportSummary(parseResult: ParseResult, dedupe: DedupeResult): ImportSummary {
  const overlapping = dedupe.overlapping ?? 0;
  const overlappingInFile = dedupe.overlappingInFile ?? 0;
  const unstoredDetails = dedupe.withUnstoredDetails ?? 0;
  return {
    rowsTotal: parseResult.rowsTotal,
    rowsImported: dedupe.fresh.length,
    rowsDuplicate: dedupe.duplicates.length,
    rowsWithUnstoredDetails: unstoredDetails,
    rowsOverlapping: overlapping,
    rowsRejected: countRows(parseResult.issues.filter((issue) => !issue.partial)),
    rowsPartial: countRows(parseResult.issues.filter((issue) => issue.partial)),
    detectedUnit: parseResult.detectedUnit,
    warnings: [
      ...parseResult.warnings,
      ...(overlapping > 0 ? [overlapNote(overlapping)] : []),
      ...(overlappingInFile > 0 ? [inFileOverlapNote(overlappingInFile)] : []),
      ...(unstoredDetails > 0 ? [unstoredDetailsNote(unstoredDetails)] : []),
    ],
    issueGroups: groupIssues(parseResult.issues),
  };
}
