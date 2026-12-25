import { describe, expect, it } from 'vitest';
import { buildSchedule } from '@/lib/experiments/design';
import { experimentProgress, formatDay } from '@/lib/experiments/progress';

const timezone = 'America/Toronto';
const days = buildSchedule(7, 4, '2026-03-05').map((d) => ({ ...d, adherence: null }));
const view = { days, timezone, startDay: '2026-03-05', endDay: '2026-03-12' };
const at = (iso: string) => experimentProgress(view, new Date(iso));

describe('where an experiment stands', () => {
  it('moves from before, to running, to settling, to ready', () => {
    // 5 March starts at 05:00 UTC in Toronto; 12 March settles at 03:00 local
    // on the 13th, which is 07:00 UTC because the clocks changed on the 8th.
    expect(at('2026-03-05T04:59:00Z').phase).toBe('before');
    expect(at('2026-03-05T05:00:00Z').phase).toBe('running');
    expect(at('2026-03-13T03:59:00Z').phase).toBe('running');
    expect(at('2026-03-13T04:00:00Z').phase).toBe('settling');
    expect(at('2026-03-13T07:00:00Z').phase).toBe('ready');
  });

  it('never hands out the assignment of a day that has not come', () => {
    const progress = at('2026-03-07T18:00:00Z');
    expect(progress.today?.dayKey).toBe('2026-03-07');
    expect(progress.revealed.map((d) => d.dayKey)).toEqual([
      '2026-03-05',
      '2026-03-06',
      '2026-03-07',
    ]);
    expect(progress.upcoming).toHaveLength(5);
    for (const day of progress.upcoming) expect(Object.keys(day)).not.toContain('arm');
  });

  it('names a day by its own date, whatever the time zone of the machine', () => {
    expect(formatDay('2026-03-05', 'en-CA')).toMatch(/Thu.*Mar.*5/);
  });
});
