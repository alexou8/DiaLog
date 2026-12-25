import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { parseCsv } from '@/lib/import/parse';
import { omronConnector } from '@/lib/import/connectors/omron';
import type { BloodPressureRecord, ParsedFile } from '@/lib/import/types';

const NOW = new Date('2026-08-24T12:00:00Z');

function loadFixture(): ParsedFile {
  const text = readFileSync(path.join(process.cwd(), 'tests/fixtures/import/omron.csv'), 'utf8');
  return { filename: 'omron.csv', mimeType: 'text/csv', text, rows: parseCsv(text) };
}

describe('omronConnector', () => {
  it('detects a blood-pressure export', () => {
    expect(omronConnector.detect(loadFixture())).toBeGreaterThan(0);
  });

  it('does not detect an unrelated CSV', () => {
    const file: ParsedFile = {
      filename: 'x.csv',
      mimeType: 'text/csv',
      rows: [
        ['a', 'b'],
        ['1', '2'],
      ],
    };
    expect(omronConnector.detect(file)).toBe(0);
  });

  it('parses systolic/diastolic/pulse into a blood pressure record', async () => {
    const result = await omronConnector.parse(loadFixture(), { now: NOW, dateOrder: 'DMY' });
    expect(result.issues).toHaveLength(0);
    expect(result.records).toHaveLength(2);
    // These used to be saved as notes reading "Blood pressure 120/80 mmHg", so
    // they never reached the blood pressure history, charts or export.
    const reading = result.records[0] as BloodPressureRecord;
    expect(reading).toMatchObject({
      kind: 'bloodPressure',
      systolic: 120,
      diastolic: 80,
      pulse: 65,
    });
  });

  function parseRows(...rows: string[]) {
    const text = ['Date,Time,SYS(mmHg),DIA(mmHg),Pulse(bpm)', ...rows].join('\n');
    const file: ParsedFile = {
      filename: 'omron.csv',
      mimeType: 'text/csv',
      text,
      rows: parseCsv(text),
    };
    return omronConnector.parse(file, { now: NOW, dateOrder: 'DMY' });
  }

  it('leaves pulse empty when the monitor did not record one', async () => {
    const result = await parseRows('20/01/2026,08:00,120,80,');
    expect(result.issues).toEqual([]);
    expect(result.records[0]).toMatchObject({ systolic: 120, diastolic: 80, pulse: null });
  });

  it('applies the same limits as blood pressure entered by hand, one issue per row', async () => {
    const result = await parseRows(
      '20/01/2026,08:00,820,80,65',
      '21/01/2026,08:00,80,120,65',
      '22/01/2026,08:00,120.5,80,65',
      '23/01/2026,08:00,120,,65',
      '24/01/2026,08:00,abc,80,65',
    );
    expect(result.records).toEqual([]);
    expect(result.issues.map((i) => [i.rowNumber, i.code])).toEqual([
      [2, 'OUT_OF_RANGE'],
      [3, 'OUT_OF_RANGE'],
      [4, 'INVALID_VALUE'],
      [5, 'MISSING_VALUE'],
      [6, 'INVALID_VALUE'],
    ]);
  });

  it('keeps the reading and reports the pulse when only the pulse is unusable', async () => {
    const result = await parseRows('20/01/2026,08:00,120,80,6500');
    expect(result.records[0]).toMatchObject({ systolic: 120, diastolic: 80, pulse: null });
    expect(result.issues.map((i) => i.code)).toEqual(['OUT_OF_RANGE']);
  });

  it('parses a weight column into a weight record', async () => {
    const file: ParsedFile = {
      filename: 'weight.csv',
      mimeType: 'text/csv',
      rows: parseCsv('Date,Time,Weight (kg)\n20/01/2026,08:00,72.4\n'),
    };
    const result = await omronConnector.parse(file, { now: NOW, dateOrder: 'DMY' });
    expect(result.records).toHaveLength(1);
    expect(result.records[0]?.kind).toBe('weight');
  });

  it('flags an unparseable timestamp', async () => {
    const file: ParsedFile = {
      filename: 'x.csv',
      mimeType: 'text/csv',
      rows: parseCsv('Date,Time,SYS(mmHg),DIA(mmHg)\nnot-a-date,08:00,120,80\n'),
    };
    const result = await omronConnector.parse(file, { now: NOW });
    expect(result.issues[0]?.code).toBe('INVALID_TIMESTAMP');
  });
});
