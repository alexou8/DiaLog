import { describe, expect, it } from 'vitest';
import { buildImportSummary, groupIssues, nothingToAdd } from '@/lib/import/summary';
import { genericCsvConnector } from '@/lib/import/connectors/generic-csv';
import { omronConnector } from '@/lib/import/connectors/omron';
import type { DedupeResult } from '@/lib/import/dedupe';
import type { DeviceConnector, ParseResult, RowIssue } from '@/lib/import/types';

describe('groupIssues', () => {
  it('groups by code and sorts by descending frequency', () => {
    const issues: RowIssue[] = [
      { rowNumber: 1, code: 'MISSING_VALUE', message: 'a' },
      { rowNumber: 2, code: 'INVALID_TIMESTAMP', message: 'b' },
      { rowNumber: 3, code: 'MISSING_VALUE', message: 'c' },
      { rowNumber: 4, code: 'MISSING_VALUE', message: 'd' },
    ];
    const groups = groupIssues(issues);
    expect(groups[0]?.code).toBe('MISSING_VALUE');
    expect(groups[0]?.count).toBe(3);
    expect(groups[1]?.code).toBe('INVALID_TIMESTAMP');
    expect(groups[1]?.count).toBe(1);
  });

  it('caps the number of examples per code', () => {
    const issues: RowIssue[] = Array.from({ length: 20 }, (_, i) => ({
      rowNumber: i + 1,
      code: 'OUT_OF_RANGE' as const,
      message: 'x',
    }));
    const groups = groupIssues(issues);
    expect(groups[0]?.count).toBe(20);
    expect(groups[0]?.examples.length).toBeLessThanOrEqual(5);
  });

  it('returns an empty array when there are no issues', () => {
    expect(groupIssues([])).toEqual([]);
  });

  it('attaches a plain-language explanation to every group', () => {
    const groups = groupIssues([{ rowNumber: 1, code: 'FUTURE_TIMESTAMP', message: 'x' }]);
    expect(groups[0]?.explanation.length).toBeGreaterThan(0);
  });
});

describe('buildImportSummary', () => {
  it('combines parse and dedupe results into totals', () => {
    const parseResult: ParseResult = {
      records: [],
      issues: [{ rowNumber: 1, code: 'MISSING_VALUE', message: 'x' }],
      rowsTotal: 5,
      detectedUnit: 'MGDL',
      warnings: ['assumed something'],
    };
    const dedupe: DedupeResult = {
      fresh: [
        // @ts-expect-error minimal stub for count purposes
        {},
        // @ts-expect-error minimal stub for count purposes
        {},
      ],
      // @ts-expect-error minimal stub for count purposes
      duplicates: [{}],
    };
    const summary = buildImportSummary(parseResult, dedupe);
    expect(summary.rowsTotal).toBe(5);
    expect(summary.rowsImported).toBe(2);
    expect(summary.rowsDuplicate).toBe(1);
    expect(summary.rowsRejected).toBe(1);
    expect(summary.detectedUnit).toBe('MGDL');
    expect(summary.warnings).toEqual(['assumed something']);
    expect(summary.issueGroups).toHaveLength(1);
  });
});

describe('a row that was saved without one of its values', () => {
  const NOTHING_KNOWN = { fresh: [], duplicates: [] };
  const summarise = async (connector: DeviceConnector, rows: string[][]) =>
    buildImportSummary(
      await connector.parse({ filename: 'f.csv', mimeType: 'text/csv', rows }, {}),
      NOTHING_KNOWN,
    );
  const OMRON = [
    'Date',
    'Time',
    'Systolic (mmHg)',
    'Diastolic (mmHg)',
    'Pulse (bpm)',
    'Weight (kg)',
  ];

  it('is not counted as rejected, and its problem is listed apart', async () => {
    const summary = await summarise(omronConnector, [
      OMRON,
      ['2026-01-05', '08:00', '120', '80', '999', ''], // pressure saved, pulse not
      ['2026-01-06', '08:00', '122', '81', '66', 'heavy'], // pressure saved, weight not
      ['2026-01-07', '08:00', '80', '120', '66', ''], // nothing saved
    ]);
    expect(summary.rowsRejected).toBe(1);
    expect(summary.rowsPartial).toBe(2);
    expect(summary.issueGroups.filter((g) => g.partial).map((g) => g.count)).toEqual([1, 1]);
    expect(summary.issueGroups.filter((g) => !g.partial).map((g) => g.count)).toEqual([1]);
  });

  it('counts a row with two unusable values once', async () => {
    const summary = await summarise(omronConnector, [
      OMRON,
      ['2026-01-05', '08:00', '80', '120', '66', 'heavy'],
    ]);
    expect(summary.rowsTotal).toBe(1);
    expect(summary.rowsRejected).toBe(1);
  });

  it('holds for a spreadsheet row whose carbs were saved without its glucose', async () => {
    const summary = await summarise(genericCsvConnector, [
      ['timestamp', 'glucose', 'carbs'],
      ['2026-01-05T08:00:00Z', '110', '30'],
      ['2026-01-05T12:00:00Z', '', '45'],
      ['2026-01-05T18:00:00Z', '', ''],
    ]);
    expect(summary.rowsRejected).toBe(1);
  });
});

describe('nothingToAdd', () => {
  const counts = (rowsImported: number, rowsDuplicate: number, rowsRejected: number) => ({
    rowsImported,
    rowsDuplicate,
    rowsRejected,
  });

  it('is silent while there is something to import', () => {
    expect(nothingToAdd(counts(1, 4, 2))).toBeNull();
  });

  it('says everything is already stored only when that is true', () => {
    expect(nothingToAdd(counts(0, 5, 0))?.message).toMatch(/every record .* already in DiaLog/i);
  });

  // A file whose every row was rejected used to be described as "Every record
  // in this file is already in DiaLog", so someone could delete their only
  // copy believing it was saved.
  it('never calls rejected rows already imported', () => {
    const allRejected = nothingToAdd(counts(0, 0, 5));
    expect(allRejected?.message).toMatch(/could not be read/i);
    expect(allRejected?.message).toMatch(/none of this file is in DiaLog/i);
    expect(`${allRejected?.title} ${allRejected?.message}`).not.toMatch(/already/i);
  });

  it('separates the stored rows from the rejected ones in a mixed file', () => {
    const mixed = nothingToAdd(counts(0, 3, 1));
    expect(mixed?.message).toMatch(/3 records .*already in DiaLog/i);
    expect(mixed?.message).toMatch(/1 other row could not be read/i);
    expect(mixed?.message).not.toMatch(/every record/i);
  });

  it('does not call a night that only overlaps a stored one "already in DiaLog"', () => {
    const overlap = nothingToAdd({ ...counts(0, 3, 0), rowsOverlapping: 1 });
    expect(overlap?.message).not.toMatch(/every record/i);
    expect(overlap?.message).toMatch(/keep the file/i);
  });

  // A stored blood pressure whose row also had an unusable pulse: the pulse is
  // nowhere, so "every record is already in DiaLog" could cost the only copy.
  it('mentions values that were left out of rows already stored', () => {
    const partial = nothingToAdd({ ...counts(0, 2, 0), rowsPartial: 1 });
    expect(partial?.tone).toBe('notice');
    expect(partial?.message).not.toMatch(/every record/i);
    expect(partial?.message).toMatch(/1 row .* value .* not saved/i);
  });

  it('mentions details a stored record does not have', () => {
    const extra = nothingToAdd({ ...counts(0, 2, 0), rowsWithUnstoredDetails: 1 });
    expect(extra?.tone).toBe('notice');
    expect(extra?.message).not.toMatch(/every record/i);
    expect(extra?.message).toMatch(/1 of them has a detail .* not saved/i);
  });

  it('says when a file holds no records at all', () => {
    const empty = nothingToAdd(counts(0, 0, 0));
    expect(empty?.message).toMatch(/no records/i);
    expect(empty?.message).not.toMatch(/already/i);
  });
});
