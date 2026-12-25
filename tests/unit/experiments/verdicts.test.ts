import { describe, expect, it } from 'vitest';
import { analyzeExperiment, type DayResult } from '@/lib/experiments/analysis';
import {
  addDays,
  ALPHA,
  buildSchedule,
  daySettledAt,
  firstPlanDay,
  requiredBlocks,
  WORTHWHILE_DIFFERENCE_MGDL,
} from '@/lib/experiments/design';
import { dayResults, type PlannedDay } from '@/lib/experiments/outcomes';
import type { GlucosePoint, MealPoint } from '@/lib/analytics/types';

const plan = (blocks: number) => ({
  blocks,
  requiredBlocks: requiredBlocks(blocks),
  alpha: ALPHA,
  worthwhileDifferenceMgdl: WORTHWHILE_DIFFERENCE_MGDL,
});

/** Eight blocks whose habit-minus-usual differences are given. */
function daysWith(differences: number[]): DayResult[] {
  return buildSchedule(5, differences.length, '2026-03-01').map((d) => ({
    ...d,
    adherence: 'FOLLOWED',
    status: 'usable',
    changeMgdl: 40 + (d.arm === 'HABIT' ? differences[d.blockIndex]! : 0),
  }));
}
const run = (days: DayResult[], endedEarly = false) =>
  analyzeExperiment(days, plan(new Set(days.map((d) => d.blockIndex)).size), { endedEarly });

describe('verdicts', () => {
  it('supported: a consistently smaller rise', () => {
    expect(run(daysWith([-30, -25, -28, -35, -20, -31, -22, -27]))).toMatchObject({
      verdict: 'supported',
      reason: 'smaller-rise',
      completeBlocks: 8,
      usualMeanMgdl: 40,
    });
  });

  it('not supported: a consistently larger rise', () => {
    expect(run(daysWith([30, 25, 28, 35, 20, 31, 22, 27]))).toMatchObject({
      verdict: 'not-supported',
      reason: 'larger-rise',
    });
  });

  it('not supported: a worthwhile drop is ruled out', () => {
    expect(run(daysWith([3, -4, 5, -2, 1, -3, 4, -5]))).toMatchObject({
      verdict: 'not-supported',
      reason: 'no-worthwhile-drop',
    });
  });

  it('inconclusive: too much spread to say either way', () => {
    expect(run(daysWith([60, -80, 20, -70, 40, -60, 30, -50]))).toMatchObject({
      verdict: 'inconclusive',
      reason: 'interval-too-wide',
    });
  });

  it('inconclusive: too few complete blocks, however large the difference', () => {
    const days = daysWith([-90, -95, -99, -92, -93, -94, -96, -97]).map((d) =>
      d.blockIndex >= 5 && d.position === 0
        ? { ...d, changeMgdl: null, status: 'no-meal' as const }
        : d,
    );
    expect(run(days)).toMatchObject({
      verdict: 'inconclusive',
      reason: 'too-few-blocks',
      completeBlocks: 5,
      requiredBlocks: 6,
      interval: null,
    });
  });

  it('an experiment ended early never reaches a conclusion, even with enough blocks', () => {
    const result = run(daysWith([-30, -25, -28, -35, -20, -31, -22, -27]), true);
    expect(result).toMatchObject({
      verdict: 'inconclusive',
      reason: 'ended-early',
      endedEarly: true,
    });
    expect(result.differenceMgdl).toBeLessThan(0);
  });

  it('is judged by assignment: marking days as not followed changes nothing', () => {
    const days = daysWith([-30, -25, -28, -35, -20, -31, -22, -27]);
    const half = days.map((d, i) =>
      i % 2 === 0 ? { ...d, adherence: 'NOT_FOLLOWED' as const } : { ...d, adherence: null },
    );
    expect(run(half)).toEqual(run(days));
  });

  it('says nothing when there is nothing', () => {
    const empty = daysWith([0, 0, 0, 0, 0, 0]).map((d) => ({
      ...d,
      changeMgdl: null,
      status: 'no-meal' as const,
    }));
    expect(run(empty)).toMatchObject({
      verdict: 'inconclusive',
      differenceMgdl: null,
      pValue: null,
    });
  });
});

describe('day results', () => {
  const TZ = 'America/Toronto';
  const MIN = 60_000;
  const days: PlannedDay[] = buildSchedule(1, 4, '2026-03-05').map((d) => ({
    ...d,
    adherence: null,
  }));
  let seq = 0;
  /** Dinner at 18:30 local, given that day's UTC offset. */
  const dinner = (dayKey: string, offsetHours: number) =>
    Date.parse(`${dayKey}T18:30:00Z`) + offsetHours * 60 * MIN;
  const meal = (at: number, mealType: MealPoint['mealType'] = 'DINNER'): MealPoint => ({
    id: `m${seq++}`,
    takenAt: new Date(at),
    mealType,
    carbsG: null,
    description: '',
  });
  const reading = (at: number, valueMgdl: number): GlucosePoint => ({
    id: `g${seq++}`,
    takenAt: new Date(at),
    valueMgdl,
    context: 'UNKNOWN',
  });

  it('keeps a row for every planned day and says what is missing', () => {
    const d5 = dinner('2026-03-05', 5);
    const d6 = dinner('2026-03-06', 5);
    // 8 March 2026: clocks go forward in Toronto, so dinner is at UTC+4.
    const d8 = dinner('2026-03-08', 4);
    const results = dayResults({
      days,
      mealType: 'DINNER',
      timezone: TZ,
      meals: [meal(d5), meal(d6), meal(dinner('2026-03-07', 5), 'LUNCH'), meal(d8)],
      glucose: [
        reading(d5 - 5 * MIN, 100),
        reading(d5 + 90 * MIN, 150),
        reading(d6 + 90 * MIN, 150),
        reading(d8 - 5 * MIN, 110),
        reading(d8 + 120 * MIN, 140),
      ],
      now: new Date('2026-03-10T17:00:00Z'),
    });
    expect(results.map((r) => [r.dayKey, r.status, r.changeMgdl])).toEqual([
      ['2026-03-05', 'usable', 50],
      ['2026-03-06', 'no-reading-before', null],
      ['2026-03-07', 'no-meal', null],
      ['2026-03-08', 'usable', 30],
      ['2026-03-09', 'no-meal', null],
      ['2026-03-10', 'pending', null],
      ['2026-03-11', 'pending', null],
      ['2026-03-12', 'pending', null],
    ]);
  });

  it('uses the first dinner of the day, and marks days after an early end as not reached', () => {
    const d5 = dinner('2026-03-05', 5);
    const args = {
      days,
      mealType: 'DINNER' as const,
      timezone: TZ,
      meals: [meal(d5), meal(d5 + 240 * MIN)],
      glucose: [
        reading(d5, 100),
        reading(d5 + 90 * MIN, 130),
        reading(d5 + 235 * MIN, 100),
        reading(d5 + 330 * MIN, 300),
      ],
      now: new Date('2026-04-01T00:00:00Z'),
      endedAt: new Date('2026-03-07T12:00:00Z'),
    };
    const results = dayResults(args);
    expect(results[0]).toMatchObject({ status: 'usable', changeMgdl: 30 });
    expect(results.slice(2).every((r) => r.status === 'not-reached')).toBe(true);
  });

  it('keeps the whole outcome window open on the night the clocks change', () => {
    // Toronto, 8 March 2026: 02:00 becomes 03:00. A dinner at 23:45 on the 7th
    // is measured until 03:45 on the clock. A fixed 03:00 cut-off closed the
    // day 45 minutes early and froze a result without the last readings.
    expect(daySettledAt('2026-03-07', TZ).toISOString()).toBe('2026-03-08T08:00:00.000Z');
    const at = Date.parse('2026-03-08T04:45:00Z');
    const args = {
      days: days.filter((d) => d.dayKey === '2026-03-07'),
      mealType: 'DINNER' as const,
      timezone: TZ,
      meals: [meal(at)],
      glucose: [reading(at - 10 * MIN, 110), reading(at + 165 * MIN, 150)],
    };
    expect(dayResults({ ...args, now: new Date('2026-03-08T07:20:00Z') })[0]!.status).toBe(
      'pending',
    );
    expect(dayResults({ ...args, now: new Date('2026-03-08T08:00:00Z') })[0]).toMatchObject({
      status: 'usable',
      changeMgdl: 40,
    });
    // Autumn: 1 November is 25 hours long; three elapsed hours after midnight.
    expect(daySettledAt('2026-10-31', TZ).toISOString()).toBe('2026-11-01T07:00:00.000Z');
  });

  it('starts tomorrow in the person’s own time zone and settles three hours after midnight', () => {
    // 02:00 UTC on the 6th is still the evening of the 5th in Toronto.
    expect(firstPlanDay(new Date('2026-03-06T02:00:00Z'), TZ)).toBe('2026-03-06');
    expect(addDays('2026-12-31', 1)).toBe('2027-01-01');
    expect(daySettledAt('2026-03-05', TZ).toISOString()).toBe('2026-03-06T08:00:00.000Z');
  });
});
