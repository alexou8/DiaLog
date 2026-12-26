/**
 * The import preview used to print "99 mg/dL (stored value)" for everyone.
 * Display unit is a per-user preference (AGENTS.md "Units"), so preview text
 * goes through lib/domain/units like every other screen.
 */
import { describe, expect, it } from 'vitest';
import { previewDetail } from '@/lib/import/preview';
import type { NormalizedRecord } from '@/lib/import/types';

const T = new Date('2026-01-10T08:00:00Z');
const glucose: NormalizedRecord = {
  kind: 'glucose',
  takenAt: T,
  valueMgdl: 99.1,
  context: 'UNKNOWN',
  raw: {},
};

describe('previewDetail', () => {
  it("shows glucose in the user's preferred unit", () => {
    expect(previewDetail(glucose, 'MMOLL', 'en-CA')).toBe('5.5 mmol/L');
    expect(previewDetail(glucose, 'MGDL', 'en-CA')).toBe('99 mg/dL');
  });

  it("uses the user's locale for the decimal separator", () => {
    expect(previewDetail(glucose, 'MMOLL', 'fr-CA')).toBe('5,5 mmol/L');
  });

  it('describes other record kinds without units', () => {
    expect(
      previewDetail(
        { kind: 'exercise', takenAt: T, activity: 'walk', durationMin: 20, raw: {} },
        'MMOLL',
        'en-CA',
      ),
    ).toBe('walk, 20 min');
    expect(
      previewDetail(
        { kind: 'meal', takenAt: T, description: 'Oatmeal', mealType: 'BREAKFAST', raw: {} },
        'MGDL',
        'en-CA',
      ),
    ).toBe('Oatmeal');
  });

  // Sleep, weight and notes used to preview as "Not recorded".
  it('describes every kind a connector can produce', () => {
    const detail = (record: NormalizedRecord) => previewDetail(record, 'MMOLL', 'en-CA');
    const base = { takenAt: T, raw: {} };
    expect(
      detail({ ...base, kind: 'bloodPressure', systolic: 120, diastolic: 80, pulse: 65 }),
    ).toBe('Blood pressure 120/80 mmHg, pulse 65');
    expect(
      detail({ ...base, kind: 'bloodPressure', systolic: 120, diastolic: 80, pulse: null }),
    ).toBe('Blood pressure 120/80 mmHg');
    expect(detail({ ...base, kind: 'sleep', endedAt: T, durationMin: 425 })).toBe(
      'Sleep, 7 h 5 min',
    );
    expect(detail({ ...base, kind: 'weight', weightKg: 72.44 })).toBe('Weight, 72.4 kg');
    expect(detail({ ...base, kind: 'note', text: 'Felt fine' })).toBe('Note: Felt fine');
  });
});
