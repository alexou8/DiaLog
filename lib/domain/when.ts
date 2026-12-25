/**
 * Relative day wording for a record's timestamp, and the cut-off that decides
 * which records a "recent" list may show.
 */
import { dayKeyInZone } from './time';

/**
 * Entry forms accept a time up to a minute ahead of the server
 * (`lib/actions/records.ts`), so "recent" has to reach that far too or a
 * reading saved a moment ago could be missing from the page that follows.
 */
const ENTRY_TOLERANCE_MS = 60_000;

/**
 * Latest timestamp the dashboard counts as having happened. Imports accept
 * rows up to 24 hours ahead (devices disagree about zones), and those used to
 * be shown as "your most recent reading", labelled "today", while the count of
 * today's readings left them out. They stay in History and appear on the
 * dashboard once their time arrives.
 */
export function happenedBy(now: Date): Date {
  return new Date(now.getTime() + ENTRY_TOLERANCE_MS);
}

/**
 * "today at 2:05 p.m." / "yesterday at 9:14 a.m." / "3 days ago (Mon, Oct 7,
 * 9:14 a.m.)". A bare clock time made a reading from last week look like one
 * from this morning, and the day is what tells you whether to trust the
 * number. Days are compared as calendar days in the user's zone, not as
 * 24-hour spans, so 11 p.m. last night is still "yesterday" at 1 a.m.
 *
 * A future day is named as one. It used to be folded into "today", which was
 * right only for a clock a few seconds ahead on the same date.
 */
export function makeWhenFormatter(locale: string, timeZone: string) {
  const time = new Intl.DateTimeFormat(locale, { timeZone, hour: 'numeric', minute: '2-digit' });
  const dateTime = new Intl.DateTimeFormat(locale, {
    timeZone,
    weekday: 'short',
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  });
  return (when: Date, now: Date): string => {
    const days = Math.round(
      (Date.parse(`${dayKeyInZone(now, timeZone)}T00:00:00Z`) -
        Date.parse(`${dayKeyInZone(when, timeZone)}T00:00:00Z`)) /
        86_400_000,
    );
    if (days === 0) return `today at ${time.format(when)}`;
    if (days === 1) return `yesterday at ${time.format(when)}`;
    if (days === -1) return `tomorrow at ${time.format(when)}`;
    if (days < 0) return `in ${-days} days (${dateTime.format(when)})`;
    return `${days} days ago (${dateTime.format(when)})`;
  };
}
