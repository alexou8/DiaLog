/**
 * The privacy page's promise, tested on what is actually sent: no number that
 * covers, or lets anyone work out, fewer than five of a person's records goes
 * to an external provider.
 *
 * These run the real chain (readings -> analytics -> bundle -> pipeline) and
 * read the request. A test that sized its own fixtures could not notice a
 * producer that sizes them wrongly, which is how the first version leaked.
 */
import { describe, expect, it } from 'vitest';
import type { Profile } from '@prisma/client';
import { answerQuestion } from '@/lib/ai/pipeline';
import { mulberry32 } from '@/lib/domain/random';
import { runAnalytics, type AnalyticsResult } from '@/lib/analytics/engine';
import type { ExternalBundle } from '@/lib/ai/external-bundle';
import type { ReadingWeights } from '@/lib/analytics/figures';
import type { AnalyticsInput } from '@/lib/analytics/types';
import { toEvidenceBundle } from '@/lib/services/evidence-bundle';
import { Recorder } from './recorder';

const MIN = 60_000;
const DAY = 24 * 60 * MIN;
const START = Date.UTC(2026, 0, 1);
const PROFILE = { glucoseUnit: 'MGDL', targetLowMgdl: 70, targetHighMgdl: 180 } as Profile;

function emptyInput(): AnalyticsInput {
  return {
    glucose: [],
    meals: [],
    exercise: [],
    sleep: [],
    medications: [],
    moods: [],
    timezone: 'UTC',
    displayUnit: 'MGDL',
    targetRange: { lowMgdl: 70, highMgdl: 180 },
    periodStart: new Date(START),
    periodEnd: new Date(START + 40 * DAY),
  };
}

const reading = (input: AnalyticsInput, at: number, valueMgdl: number, fasting = false) =>
  input.glucose.push({
    id: `g${input.glucose.length}`,
    takenAt: new Date(at),
    valueMgdl,
    context: fasting ? 'FASTING' : 'UNKNOWN',
  });

const meal = (input: AnalyticsInput, at: number, carbsG: number | null) =>
  input.meals.push({
    id: `m${input.meals.length}`,
    takenAt: new Date(at),
    mealType: 'DINNER',
    carbsG,
    description: '',
  });

const sleep = (input: AnalyticsInput, start: number, end: number) =>
  input.sleep.push({
    id: `s${input.sleep.length}`,
    takenAt: new Date(start),
    endedAt: new Date(end),
    durationMin: (end - start) / MIN,
    quality: null,
  });

async function payloadFor(
  input: AnalyticsInput,
  result: AnalyticsResult = runAnalytics(input),
): Promise<string> {
  const bundle = toEvidenceBundle(result, PROFILE, {
    from: input.periodStart,
    to: input.periodEnd,
  });
  const provider = new Recorder(true);
  await answerQuestion({
    question: 'What does my data show?',
    bundle,
    detailLevel: 'standard',
    provider,
    externalConsent: true,
  });
  expect(provider.sent).not.toBe('');
  return provider.sent;
}

/**
 * Every number in the whole request, as a number. Dates are taken out first:
 * searching the text for "211" also finds it in a clock reading of 12.211Z.
 */
function numbersIn(sent: string): number[] {
  const text = sent.replace(/\d{4}-\d{2}-\d{2}(T[\d:.]+Z)?/g, ' ');
  return (text.match(/\d+(\.\d+)?/g) ?? []).map(Number);
}

/** Sent as it is, or rounded the way the app shows it. */
const reveals = (sent: string, value: number): boolean =>
  numbersIn(sent).some((n) => n === value || n === Math.round(value));

describe('reading the numbers of a request', () => {
  it('finds a number however it is written, and not inside a date', () => {
    const sent = '{"at":"2026-12-25T21:10:12.211Z","day":"2026-02-11","text":"+77.5 mg/dL, n=8"}';
    expect(numbersIn(sent)).toEqual([77.5, 8]);
    expect(reveals(sent, 211)).toBe(false);
    expect(reveals('average 211 mg/dL', 211)).toBe(true);
    expect(reveals('average 212 mg/dL', 211.6)).toBe(true);
  });
});

describe('numbers with fewer records than the finding they came with', () => {
  it('keeps back a change measured in one meal when the levels cover five', async () => {
    const input = emptyInput();
    for (let i = 0; i < 10; i++) {
      const at = START + i * DAY + 18 * 60 * MIN;
      meal(input, at, i < 5 ? 20 : 80);
      // One meal in each group has a reading before it: 123 - 100 and 177 - 100.
      if (i === 0 || i === 5) reading(input, at - 10 * MIN, 100);
      reading(input, at + 90 * MIN, i === 0 ? 123.25 : i === 5 ? 177.5 : 140);
    }
    const sent = await payloadFor(input);
    for (const single of [23.25, 77.5, 54.25]) expect(reveals(sent, single)).toBe(false);
  });

  it('keeps back an average of five nights that is one morning reading', async () => {
    const input = emptyInput();
    // Five short segments of one night, and one reading after them.
    for (let i = 0; i < 5; i++) {
      sleep(input, START + (2 + i) * 40 * MIN, START + (2 + i) * 40 * MIN + 35 * MIN);
    }
    reading(input, START + 5 * 60 * MIN, 211);
    for (let i = 1; i <= 6; i++) {
      const wake = START + i * DAY + 7 * 60 * MIN;
      sleep(input, wake - 8 * 60 * MIN, wake);
      reading(input, wake + 30 * MIN, 120);
    }
    expect(reveals(await payloadFor(input), 211)).toBe(false);
  });

  it('keeps back a morning average the app shows after only four nights', async () => {
    const input = emptyInput();
    for (let i = 0; i < 10; i++) {
      const wake = START + (i + 1) * DAY + 7 * 60 * MIN;
      sleep(input, wake - (i < 4 ? 5 : 8) * 60 * MIN, wake);
      reading(input, wake + 30 * MIN, i < 4 ? 205 + 4 * i : 120);
    }
    // Averages 211 over four mornings: enough to show the person, not to send.
    const result = runAnalytics(input);
    const shown = result.findings.find((finding) => finding.kind === 'sleep-duration');
    expect(shown?.statement).toContain('211');
    expect(reveals(await payloadFor(input, result), 211)).toBe(false);
  });

  it('keeps back the difference between two averages when it is one reading', async () => {
    // 25 fasting readings and one that is not: 26 x overall minus the fasting
    // ones is the last reading, so the averages cannot all be sent.
    const input = emptyInput();
    for (let i = 0; i < 25; i++) reading(input, START + i * DAY + 7 * 60 * MIN, 100 + i, true);
    reading(input, START + 25 * DAY + 20 * 60 * MIN, 290);
    const sent = await payloadFor(input);
    expect(sent).toContain('"average"');
    expect(sent).not.toMatch(/average fasting reading was/);
  });
});

/* ------------------------------------------------------------- any dataset */

/** A few weeks of sparse, irregular logging: the kind of record small groups come from. */
function randomRecord(seed: number): AnalyticsInput {
  const random = mulberry32(seed);
  const between = (low: number, high: number) => low + Math.floor(random() * (high - low + 1));
  const chance = (p: number) => random() < p;
  const input = emptyInput();
  const focus = seed % 4;
  const days = between(6, focus === 0 ? 11 : 16);
  // Often every day is alike, so that comparisons are large enough to be offered.
  const regular = chance(0.6);
  for (let day = 0; day < days; day++) {
    const midnight = START + day * DAY;
    const value = () => between(80, 260);
    if (focus === 0 && (regular || chance(0.8))) {
      const dinner = midnight + 18 * 60 * MIN;
      meal(input, dinner, day % 2 === 0 ? between(5, 25) : between(62, 90));
      if (regular || chance(0.7)) reading(input, dinner - 10 * MIN, 110 + between(0, 6));
      reading(input, dinner + 90 * MIN, value());
      if (chance(0.15)) reading(input, dinner + 120 * MIN, value());
    }
    if (focus === 1 && (regular || chance(0.9))) {
      const wake = midnight + 7 * 60 * MIN;
      sleep(input, wake - (day % 2 === 0 ? 5 : 8) * 60 * MIN, wake);
      if (chance(0.3)) sleep(input, wake + 60 * MIN, wake + 90 * MIN);
      reading(input, wake + 30 * MIN, value());
      if (chance(0.2)) reading(input, wake + 200 * MIN, value());
    }
    if (focus === 2) reading(input, midnight + 7 * 60 * MIN, value(), regular || chance(0.8));
    if (focus === 3) {
      const at = new Date(midnight + 12 * 60 * MIN);
      input.moods.push({ id: `d${day}`, takenAt: at, mood: 3, stress: day % 2 === 0 ? 5 : 1 });
      reading(input, at.getTime(), value(), regular);
      if (chance(0.2)) reading(input, at.getTime() + 60 * MIN, value());
    }
    if (chance(0.1)) reading(input, midnight + 22 * 60 * MIN, value());
  }
  return input;
}

function rank(rows: readonly (readonly number[])[]): number {
  const m = rows.map((row) => [...row]);
  let r = 0;
  for (let col = 0; col < (m[0]?.length ?? 0) && r < m.length; col++) {
    let best = r;
    for (let i = r; i < m.length; i++) {
      if (Math.abs(m[i]![col]!) > Math.abs(m[best]![col]!)) best = i;
    }
    if (Math.abs(m[best]![col]!) < 1e-9) continue;
    [m[r], m[best]] = [m[best]!, m[r]!];
    for (let i = r + 1; i < m.length; i++) {
      const factor = m[i]![col]! / m[r]![col]!;
      for (let j = col; j < m[i]!.length; j++) m[i]![j]! -= factor * m[r]![j]!;
    }
    r += 1;
  }
  return r;
}

/**
 * Tries every group of one to four readings: could some sum of these numbers
 * come from that group alone? It could exactly when the numbers say less
 * without it. Slow and exhaustive on purpose, to check the quick rule in
 * lib/analytics/figures.ts against something that shares none of its reasoning.
 */
function isolatedGroup(numbers: readonly ReadingWeights[]): string[] | null {
  const ids = [...new Set(numbers.flatMap((n) => [...n.keys()]))];
  const rows = new Map(ids.map((id) => [id, numbers.map((n) => n.get(id) ?? 0)]));
  const full = rank([...rows.values()]);
  const search = (from: number, group: string[]): string[] | null => {
    if (group.length > 0) {
      const others = ids.filter((id) => !group.includes(id)).map((id) => rows.get(id)!);
      if (rank(others) < full) return group;
    }
    if (group.length === 4) return null;
    for (let i = from; i < ids.length; i++) {
      const found = search(i + 1, [...group, ids[i]!]);
      if (found) return found;
    }
    return null;
  };
  return search(0, []);
}

describe('any small record', () => {
  it('sends only counted numbers, and none that isolate fewer than five readings', async () => {
    let findingsSent = 0;
    let findingsHeldBack = 0;
    for (let seed = 1; seed <= 160; seed++) {
      const input = randomRecord(seed);
      const result = runAnalytics(input);
      const sent = JSON.parse(
        (await payloadFor(input, result)).match(
          /<<EVIDENCE_BUNDLE_JSON>>\n(.*)\n<<END_EVIDENCE_BUNDLE_JSON>>/,
        )![1]!,
      ) as ExternalBundle;

      const numbers: ReadingWeights[] = [];
      for (const [key, field] of Object.entries(sent.summary)) {
        if (typeof field !== 'object' || field === null) {
          expect(key).toMatch(/count|days|perDay|classification/i);
          continue;
        }
        expect(field.records).toBeGreaterThanOrEqual(5);
        expect(field.records).toBe(input.glucose.length);
        if (key === 'average') numbers.push(result.averageWeights);
      }
      for (const finding of sent.findings) {
        const source = result.findings.find((f) => f.id === finding.id)!;
        let unsourced = finding.statement;
        expect(finding.figures.length).toBeGreaterThan(0);
        for (const [i, figure] of finding.figures.entries()) {
          const { weights } = source.figures[i]!;
          expect(figure.records).toBeGreaterThanOrEqual(5);
          expect(weights.size).toBeGreaterThanOrEqual(5);
          // The weights are the truth about the number, not a label on it.
          const recomputed = input.glucose.reduce(
            (total, g) => total + (weights.get(g.id) ?? 0) * g.valueMgdl,
            0,
          );
          const quoted = Math.abs(Number.parseFloat(figure.text));
          expect(Math.abs(quoted - Math.abs(recomputed))).toBeLessThanOrEqual(0.5 + 1e-6);
          expect(unsourced).toContain(figure.text);
          unsourced = unsourced.replace(figure.text, '');
          numbers.push(weights);
        }
        expect(unsourced).not.toMatch(/mg\/dL|mmol\/L/);
        expect(Object.keys(finding)).not.toContain('metrics');
      }
      findingsSent += sent.findings.length;
      findingsHeldBack += result.findings.length - sent.findings.length;
      expect(isolatedGroup(numbers), `seed ${seed}`).toBeNull();
    }
    // Neither side of the rule may go untested because the records were too dull.
    expect(findingsSent).toBeGreaterThan(20);
    expect(findingsHeldBack).toBeGreaterThan(20);
  }, 60_000);
});
