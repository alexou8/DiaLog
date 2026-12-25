/**
 * The public demo claims to show the real engine's output. These tests hold it
 * to that: grades are the engine's, sentences agree with the grades, and the
 * facts written into the page copy are still true of the data.
 */
import { describe, expect, it } from 'vitest';
import { analyseDemoDays, buildGradeTimeline, DEMO_MAX_DAYS } from '@/lib/demo/evidence-demo';
import { generateSyntheticHistory } from '@/lib/demo/synthetic-history';
import { EVIDENCE_LABELS } from '@/lib/domain/evidence';

const all = Array.from({ length: DEMO_MAX_DAYS }, (_, i) => analyseDemoDays(i + 1));

function rowAt(days: number, kind: string) {
  const row = all[days - 1]!.rows.find((r) => r.kind === kind);
  if (!row) throw new Error(`no ${kind} row at ${days} days`);
  return row;
}

describe('analyseDemoDays', () => {
  it('is deterministic, so the prerendered page and the browser agree', () => {
    expect(analyseDemoDays(45)).toEqual(all[44]);
  });

  it('answers exactly when the grade is above "not enough data"', () => {
    for (const { days, rows } of all) {
      for (const row of rows) {
        const context = `${row.kind} at ${days} days`;
        expect(row.answer === null, context).toBe(row.level === 'INSUFFICIENT');
        expect(row.why.length, context).toBeGreaterThan(20);
      }
    }
  });

  it('never shows a grade above what the count on its meter allows', () => {
    const rank = ['INSUFFICIENT', 'EARLY', 'EMERGING', 'CONSISTENT'];
    for (const { days, rows } of all) {
      for (const { kind, level, meter } of rows) {
        if (!meter || meter.n === null) continue;
        for (const mark of meter.marks) {
          if (rank.indexOf(level) >= rank.indexOf(mark.level)) {
            expect(meter.n, `${kind} at ${days} days`).toBeGreaterThanOrEqual(mark.at);
          }
        }
      }
    }
  });

  it('states what held a grade back when the count alone would earn more', () => {
    const weekend = rowAt(45, 'fasting-weekday-weekend');
    expect(weekend.level).toBe('EARLY');
    expect(weekend.why).toContain('cannot be told apart from noise');
    expect(weekend.why).toContain(EVIDENCE_LABELS.EARLY.label.toLowerCase());
  });
});

describe('the claims made in the page copy', () => {
  it('declines every question at three days', () => {
    expect(all[2]!.rows.every((row) => row.level === 'INSUFFICIENT')).toBe(true);
  });

  it('firms some answers up by two months, leaves some as hints, and never answers one', () => {
    const levels = all[59]!.rows.map((row) => row.level);
    expect(levels).toContain('CONSISTENT');
    expect(levels).toContain('EARLY');
    expect(all.every(({ rows }) => rows.some((r) => r.level === 'INSUFFICIENT'))).toBe(true);
  });

  it('tells the weekend story accurately', () => {
    const early = rowAt(14, 'fasting-weekday-weekend');
    expect(early.level).toBe('EARLY');
    expect(early.pValue).toBeLessThan(0.05);
    expect(early.why).toContain('Weekend mornings: 4');
    expect(rowAt(45, 'fasting-weekday-weekend').pValue).toBeGreaterThan(0.5);
    const everAPattern = buildGradeTimeline()['fasting-weekday-weekend']!.some(
      (level) => level === 'EMERGING' || level === 'CONSISTENT',
    );
    expect(everAPattern).toBe(false);
  });
});

describe('buildGradeTimeline', () => {
  it('matches a fresh engine run at every length of history', () => {
    const timeline = buildGradeTimeline();
    for (const { days, rows } of all) {
      for (const row of rows) expect(timeline[row.kind]![days - 1]).toBe(row.level);
    }
  });
});

describe('generateSyntheticHistory', () => {
  it('produces the same values whatever day it is anchored to', () => {
    const values = (iso: string) =>
      generateSyntheticHistory(new Date(iso)).glucose.map((g) => g.valueMgdl);
    expect(values('2026-08-24T12:00:00Z')).toEqual(values('2027-01-10T12:00:00Z'));
  });
});
