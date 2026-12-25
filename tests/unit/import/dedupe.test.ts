import { describe, expect, it } from 'vitest';
import {
  countUnstoredDetails,
  dedupeRecords,
  keyRecord,
  setAsideOverlappingSleep,
} from '@/lib/import/dedupe';
import type { GlucoseRecord, MealRecord, NormalizedRecord, SleepRecord } from '@/lib/import/types';

function glucose(overrides: Partial<GlucoseRecord> = {}): GlucoseRecord {
  return {
    kind: 'glucose',
    takenAt: new Date('2026-01-10T08:00:00Z'),
    valueMgdl: 120,
    context: 'UNKNOWN',
    raw: {},
    ...overrides,
  };
}

function meal(overrides: Partial<MealRecord> = {}): MealRecord {
  return {
    kind: 'meal',
    takenAt: new Date('2026-01-10T08:00:00Z'),
    description: 'Oatmeal',
    mealType: 'OTHER',
    raw: {},
    ...overrides,
  };
}

describe('keyRecord', () => {
  it('produces the same key for equivalent glucose records', () => {
    const a = keyRecord(glucose());
    const b = keyRecord(glucose());
    expect(a.dedupeKey).toBe(b.dedupeKey);
  });

  it('produces a different key when the value differs', () => {
    const a = keyRecord(glucose({ valueMgdl: 120 }));
    const b = keyRecord(glucose({ valueMgdl: 130 }));
    expect(a.dedupeKey).not.toBe(b.dedupeKey);
  });

  it('produces a different key when the kind differs', () => {
    const a = keyRecord(glucose());
    const b = keyRecord(meal({ takenAt: glucose().takenAt }));
    expect(a.dedupeKey).not.toBe(b.dedupeKey);
  });

  it('treats timestamps within the same minute as identical', () => {
    const a = keyRecord(glucose({ takenAt: new Date('2026-01-10T08:00:00Z') }));
    const b = keyRecord(glucose({ takenAt: new Date('2026-01-10T08:00:45Z') }));
    expect(a.dedupeKey).toBe(b.dedupeKey);
  });

  it('treats timestamps in different minutes as different', () => {
    const a = keyRecord(glucose({ takenAt: new Date('2026-01-10T08:00:00Z') }));
    const b = keyRecord(glucose({ takenAt: new Date('2026-01-10T08:01:00Z') }));
    expect(a.dedupeKey).not.toBe(b.dedupeKey);
  });
});

describe('dedupeRecords', () => {
  it('treats all distinct records as fresh when there are no existing keys', () => {
    const records: NormalizedRecord[] = [glucose({ valueMgdl: 100 }), glucose({ valueMgdl: 110 })];
    const { fresh, duplicates } = dedupeRecords(records);
    expect(fresh).toHaveLength(2);
    expect(duplicates).toHaveLength(0);
  });

  it('detects duplicates within the same file (first occurrence wins)', () => {
    const records: NormalizedRecord[] = [glucose(), glucose()];
    const { fresh, duplicates } = dedupeRecords(records);
    expect(fresh).toHaveLength(1);
    expect(duplicates).toHaveLength(1);
  });

  it('detects duplicates against a supplied set of existing keys', () => {
    const record = glucose();
    const existingKey = keyRecord(record).dedupeKey;
    const { fresh, duplicates } = dedupeRecords([record], new Set([existingKey]));
    expect(fresh).toHaveLength(0);
    expect(duplicates).toHaveLength(1);
  });

  it('is a pure function: does not mutate its inputs', () => {
    const records: NormalizedRecord[] = [glucose()];
    const existing = new Set(['abc']);
    dedupeRecords(records, existing);
    expect(existing.size).toBe(1);
    expect(records).toHaveLength(1);
  });
});

describe('dedupeKeyedRecords', () => {
  it('splits pre-keyed records exactly as dedupeRecords does, without changing keys', async () => {
    const { dedupeKeyedRecords, dedupeRecords, keyRecord } = await import('@/lib/import/dedupe');
    const at = new Date('2026-01-10T08:00:00Z');
    const records = [
      {
        kind: 'glucose' as const,
        takenAt: at,
        valueMgdl: 110,
        context: 'UNKNOWN' as const,
        raw: {},
      },
      {
        kind: 'glucose' as const,
        takenAt: at,
        valueMgdl: 110,
        context: 'UNKNOWN' as const,
        raw: {},
      },
      {
        kind: 'glucose' as const,
        takenAt: at,
        valueMgdl: 120,
        context: 'UNKNOWN' as const,
        raw: {},
      },
    ];
    const existing = [keyRecord(records[2]!).dedupeKey];
    const a = dedupeRecords(records, existing);
    const b = dedupeKeyedRecords(records.map(keyRecord), existing);
    expect(b.fresh.map((k) => k.dedupeKey)).toEqual(a.fresh.map((k) => k.dedupeKey));
    expect(b.duplicates).toHaveLength(2);
  });
});

describe('setAsideOverlappingSleep', () => {
  const at = (hours: number) => new Date(Date.UTC(2026, 0, 10, 0, hours * 60));
  const sleep = (from: number, to: number): SleepRecord => ({
    kind: 'sleep',
    takenAt: at(from),
    endedAt: at(to),
    durationMin: (to - from) * 60,
    raw: {},
  });
  const span = (from: number, to: number) => ({ takenAt: at(from), endedAt: at(to) });
  const hoursKept = (result: ReturnType<typeof setAsideOverlappingSleep>) =>
    result.fresh.map(({ record }) => (record as SleepRecord).durationMin / 60);

  it('notices a night that matches a stored one but ends at another time', () => {
    const night = { ...sleep(22, 30), endedAt: at(31) };
    const { dedupeKey } = keyRecord(night);
    const matched = { fresh: [], duplicates: [{ record: night, dedupeKey }] };
    const stored = (endedAt: Date) => new Map([[dedupeKey, { quality: null, endedAt }]]);
    expect(countUnstoredDetails(matched, stored(at(30)))).toBe(1);
    expect(countUnstoredDetails(matched, stored(at(31)))).toBe(0);
  });

  it('keeps the longer of two records of one night in the same file', () => {
    const result = setAsideOverlappingSleep(
      dedupeRecords([sleep(23, 26), sleep(22, 30), sleep(38, 39), glucose()]),
      [],
    );
    expect(result.fresh).toHaveLength(3);
    expect(hoursKept(result).slice(0, 2)).toEqual([8, 1]);
    expect(result).toMatchObject({ overlapping: 0, overlappingInFile: 1 });
    expect(result.duplicates).toHaveLength(1);
  });

  it('tells stored sleep from sleep repeated in the file, and allows sleep that only touches', () => {
    const result = setAsideOverlappingSleep(
      dedupeRecords([sleep(22, 30), sleep(30, 31), sleep(46, 54), sleep(47, 53)]),
      [span(28, 29), span(20, 23), span(22.5, 28.5)],
    );
    expect(hoursKept(result)).toEqual([1, 8]);
    expect(result).toMatchObject({ overlapping: 1, overlappingInFile: 1 });
  });

  it('never keeps two overlapping sleeps, whatever the order', () => {
    let seed = 7;
    const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
    for (let round = 0; round < 200; round++) {
      const make = () => {
        const from = Math.floor(random() * 60);
        return [from, from + 1 + Math.floor(random() * 9)] as const;
      };
      const stored = Array.from({ length: 4 }, () => span(...make()));
      const incoming = Array.from({ length: 12 }, () => sleep(...make()));
      const { fresh } = setAsideOverlappingSleep(dedupeRecords(incoming), stored);
      const kept = [...fresh.map(({ record }) => record as SleepRecord)];
      kept.forEach((a, i) => {
        for (const b of [...stored, ...kept.slice(i + 1)]) {
          expect(a.takenAt < b.endedAt && b.takenAt < a.endedAt).toBe(false);
        }
      });
    }
  });
});
