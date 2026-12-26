/**
 * Apple Health writes one <Record> per sleep stage, per source. Importing each
 * as its own session gave a watch wearer a dozen "nights" a night, counted
 * lying awake as sleep, and counted a phone and a watch twice.
 */
import { describe, expect, it } from 'vitest';
import { parseXmlText } from '@/lib/import/parse';
import { appleHealthConnector } from '@/lib/import/connectors/apple-health';
import type { ParseResult, SleepRecord } from '@/lib/import/types';

const NOW = new Date('2026-08-24T12:00:00Z');

type Stage =
  | 'InBed'
  | 'Asleep'
  | 'AsleepUnspecified'
  | 'AsleepCore'
  | 'AsleepDeep'
  | 'AsleepREM'
  | 'Awake';

/** Times are `DD HH:mm` in January 2026, in New York standard time. */
function segment(stage: Stage | string, from: string, to: string, source = 'Watch'): string {
  const at = (t: string) => `2026-01-${t}:00 -0500`;
  return `<Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="${source}" startDate="${at(from)}" endDate="${at(to)}" value="HKCategoryValueSleepAnalysis${stage}"/>`;
}

async function parse(...segments: string[]): Promise<ParseResult> {
  const text = `<HealthData locale="en_CA">${segments.join('')}</HealthData>`;
  return appleHealthConnector.parse(
    { filename: 'export.xml', mimeType: 'application/xml', text, xml: parseXmlText(text) },
    { now: NOW },
  );
}

const nights = (result: ParseResult) =>
  result.records.filter((r): r is SleepRecord => r.kind === 'sleep');

describe('Apple Health sleep', () => {
  it('joins the stages of one night and leaves the time awake out', async () => {
    const result = await parse(
      segment('InBed', '09 22:45', '10 06:45'),
      segment('AsleepCore', '09 23:00', '10 01:00'),
      segment('AsleepDeep', '10 01:00', '10 02:00'),
      segment('Awake', '10 02:00', '10 02:30'),
      segment('AsleepREM', '10 02:30', '10 04:00'),
      segment('AsleepCore', '10 04:00', '10 06:30'),
    );
    expect(result.issues).toEqual([]);
    expect(nights(result)).toHaveLength(1);
    const [night] = nights(result);
    expect(night?.durationMin).toBe(7 * 60);
    expect(night?.takenAt.toISOString()).toBe('2026-01-10T04:00:00.000Z');
    expect(night?.endedAt.toISOString()).toBe('2026-01-10T11:30:00.000Z');
  });

  it('counts a night recorded by a phone and a watch once', async () => {
    const result = await parse(
      segment('Asleep', '09 23:00', '10 06:00', 'Phone'),
      segment('AsleepCore', '09 23:30', '10 03:00', 'Watch'),
      segment('AsleepDeep', '10 03:00', '10 06:30', 'Watch'),
    );
    expect(nights(result)).toHaveLength(1);
    expect(nights(result)[0]?.durationMin).toBe(7 * 60 + 30);
  });

  it('takes an awake period from one source out of a longer block from another', async () => {
    const result = await parse(
      segment('Asleep', '09 23:00', '10 06:00', 'Phone'),
      segment('Awake', '10 03:00', '10 03:45', 'Watch'),
    );
    expect(nights(result)[0]?.durationMin).toBe(6 * 60 + 15);
  });

  it('keeps separate nights and an afternoon nap apart, whatever the file order', async () => {
    const result = await parse(
      segment('AsleepUnspecified', '11 23:00', '12 06:00'),
      segment('Asleep', '10 14:00', '10 14:40'),
      segment('Asleep', '09 23:00', '10 06:00'),
    );
    expect(nights(result).map((n) => n.durationMin)).toEqual([420, 40, 420]);
  });

  it('does not let one stray in-bed record join two nights', async () => {
    const result = await parse(
      segment('InBed', '09 21:00', '12 09:00', 'Phone'),
      segment('Asleep', '09 23:00', '10 06:00'),
      segment('Asleep', '10 23:00', '11 06:00'),
    );
    expect(nights(result)).toHaveLength(2);
    expect(result.issues).toEqual([]);
  });

  it('says so, instead of guessing, when a night has time in bed but no sleep', async () => {
    const result = await parse(segment('InBed', '09 22:45', '10 06:45'));
    expect(nights(result)).toEqual([]);
    expect(result.issues).toHaveLength(1);
    expect(result.issues[0]).toMatchObject({ rowNumber: 1, code: 'MISSING_VALUE' });
    expect(result.issues[0]?.message).toMatch(/in bed/i);
  });

  it('reports a sleep category it does not know rather than counting it', async () => {
    const result = await parse(
      segment('Asleep', '09 23:00', '10 06:00'),
      segment('SomethingNew', '10 06:00', '10 07:00'),
    );
    expect(nights(result)[0]?.durationMin).toBe(420);
    expect(result.issues.map((i) => [i.rowNumber, i.code])).toEqual([[2, 'UNSUPPORTED_ROW']]);
  });

  it('rejects a single sleep record longer than a day, as manual entry does', async () => {
    const result = await parse(segment('Asleep', '09 23:00', '11 06:00'));
    expect(nights(result)).toEqual([]);
    expect(result.issues[0]?.code).toBe('OUT_OF_RANGE');
  });

  it('explains that several rows became one night, and keeps every source row', async () => {
    const result = await parse(
      segment('AsleepCore', '09 23:00', '10 01:00'),
      segment('AsleepDeep', '10 01:00', '10 02:00'),
    );
    expect(result.rowsTotal).toBe(2);
    expect(result.warnings.join(' ')).toMatch(/2 sleep rows were combined into 1 night/i);
    expect((nights(result)[0]?.raw as { segments: unknown[] }).segments).toHaveLength(2);
  });
});
