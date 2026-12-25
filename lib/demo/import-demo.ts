/**
 * The import half of the public demo: the product's pipeline
 * (`lib/import/pipeline.ts`) run twice over a bundled synthetic file.
 *
 * Server-only (the pipeline needs `node:crypto` and the XLSX reader) and
 * called while /demo is prerendered, so nothing runs per request and no
 * visitor's file is ever accepted. The second pass is given what the first
 * pass would have stored, which is exactly what the database lookup returns
 * after a real import.
 */
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { detailsOf } from '@/lib/import/dedupe';
import { planImport, readImportFile, type PreparedImport } from '@/lib/import/pipeline';
import { previewDetail } from '@/lib/import/preview';
import type { NormalizedRecord } from '@/lib/import/types';
import { DEMO_END } from './evidence-demo';
import { SYNTHETIC_TIMEZONE } from './synthetic-history';

export const DEMO_IMPORT_PATH = '/demo/synthetic-libreview-export.csv';

export interface DemoImportRow {
  rowNumber: number;
  raw: string;
  /** Outcome on the first pass, against an empty record. */
  first: DemoOutcome;
  /** Outcome when the identical file is imported again. */
  second: DemoOutcome;
}

export interface DemoOutcome {
  status: 'new' | 'duplicate' | 'issue';
  text: string;
}

type Totals = Pick<
  PreparedImport['summary'],
  'rowsTotal' | 'rowsImported' | 'rowsDuplicate' | 'rowsRejected'
>;

export interface DemoImport {
  filename: string;
  connectorName: string;
  /** Lines above the first data row: title, export date, column names. */
  headerLines: number;
  rows: DemoImportRow[];
  first: Totals;
  second: Totals;
}

function describe(record: NormalizedRecord): string {
  const detail = previewDetail(record, 'MMOLL', 'en-CA');
  return record.kind === 'glucose' ? `Reading, ${detail}` : `Meal, ${detail}`;
}

function totals({ summary }: PreparedImport): Totals {
  const { rowsTotal, rowsImported, rowsDuplicate, rowsRejected } = summary;
  return { rowsTotal, rowsImported, rowsDuplicate, rowsRejected };
}

export async function runDemoImport(): Promise<DemoImport> {
  const file = await readFile(path.join(process.cwd(), 'public', DEMO_IMPORT_PATH));
  const filename = path.basename(DEMO_IMPORT_PATH);
  const read = await readImportFile({
    filename,
    mimeType: 'text/csv',
    bytes: new Uint8Array(file).buffer,
    timezone: SYNTHETIC_TIMEZONE,
    now: DEMO_END,
  });

  const firstPass = planImport(read, new Map());
  const stored = new Map(
    firstPass.fresh.map(({ dedupeKey, record }) => [dedupeKey, detailsOf(record)]),
  );
  const secondPass = planImport(read, stored);
  const firstFresh = new Set(firstPass.fresh);
  const secondFresh = new Set(secondPass.fresh);

  const lines = file.toString('utf8').trimEnd().split(/\r?\n/);
  const issues = new Map(read.parseResult.issues.map((issue) => [issue.rowNumber, issue]));
  const headerLines = lines.length - read.parseResult.rowsTotal;

  // The connector reports a row number for every rejected row but not for the
  // records it produced. In this file each remaining row makes exactly one
  // record, in order; the check below fails the build if that stops being true.
  const records = read.keyed.values();
  const rows = lines.slice(headerLines).map((raw, i): DemoImportRow => {
    const rowNumber = headerLines + i + 1;
    const issue = issues.get(rowNumber);
    if (issue) {
      const outcome: DemoOutcome = { status: 'issue', text: issue.message };
      return { rowNumber, raw, first: outcome, second: outcome };
    }
    const entry = records.next().value;
    if (!entry) throw new Error(`Demo import: row ${rowNumber} has neither a record nor an issue`);
    return {
      rowNumber,
      raw,
      first: firstFresh.has(entry)
        ? { status: 'new', text: describe(entry.record) }
        : { status: 'duplicate', text: 'Same reading as a row above' },
      second: secondFresh.has(entry)
        ? { status: 'new', text: describe(entry.record) }
        : { status: 'duplicate', text: 'Already imported' },
    };
  });
  if (!records.next().done) throw new Error('Demo import: more records than rows');

  return {
    filename,
    connectorName: read.connectorName,
    headerLines,
    rows,
    first: totals(firstPass),
    second: totals(secondPass),
  };
}
