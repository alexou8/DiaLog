/**
 * The dashboard used to call every future timestamp "today", and to show an
 * import dated tomorrow as the latest reading while leaving it out of today's
 * count. These pin the wording and the cut-off around local midnight.
 */
import { describe, expect, it } from 'vitest';
import { happenedBy, makeWhenFormatter } from '@/lib/domain/when';

const toronto = makeWhenFormatter('en-US', 'America/Toronto');
const auckland = makeWhenFormatter('en-US', 'Pacific/Auckland');

describe('makeWhenFormatter', () => {
  it('names days by the local calendar, not by 24-hour spans', () => {
    // 01:00 in Toronto; two hours earlier was already yesterday there.
    const now = new Date('2026-08-25T05:00:00Z');
    expect(toronto(new Date('2026-08-25T03:00:00Z'), now)).toMatch(/^yesterday at 11:00/);
    expect(toronto(new Date('2026-08-25T04:30:00Z'), now)).toMatch(/^today at 12:30/);
  });

  it('calls a time later on the same local day "today"', () => {
    const now = new Date('2026-08-24T12:00:00Z');
    expect(toronto(new Date('2026-08-25T03:59:00Z'), now)).toMatch(/^today at 11:59/);
  });

  it('never calls a future local day "today"', () => {
    // Two minutes apart, either side of Toronto midnight.
    const now = new Date('2026-08-25T03:59:00Z');
    expect(toronto(new Date('2026-08-25T04:01:00Z'), now)).toMatch(/^tomorrow at 12:01/);
    expect(toronto(new Date('2026-08-27T16:00:00Z'), now)).toMatch(/^in 3 days \(Thu, Aug 27/);
  });

  it('decides the day in the reader’s zone', () => {
    const now = new Date('2026-08-24T11:00:00Z'); // 07:00 Toronto, 23:00 Auckland
    const later = new Date('2026-08-24T13:00:00Z');
    expect(toronto(later, now)).toMatch(/^today/);
    expect(auckland(later, now)).toMatch(/^tomorrow/);
  });

  it('counts whole days across a daylight-saving change', () => {
    // Toronto fell back on 1 Nov 2026, so that local day lasted 25 hours.
    const now = new Date('2026-11-02T05:30:00Z'); // 00:30 on 2 Nov
    expect(toronto(new Date('2026-11-01T04:30:00Z'), now)).toMatch(/^yesterday at 12:30/);
  });
});

describe('happenedBy', () => {
  it('reaches exactly as far ahead as the entry forms accept', () => {
    const now = new Date('2026-08-25T03:59:30Z');
    expect(happenedBy(now).getTime() - now.getTime()).toBe(60_000);
  });
});
