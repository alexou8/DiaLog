/**
 * What an external provider is actually sent. The privacy page says no
 * average or percentage that covers fewer than five of a person's records
 * leaves DiaLog, so these read the request itself, not the helper's return.
 */
import { describe, expect, it } from 'vitest';
import { answerQuestion, summarizePeriod } from '@/lib/ai/pipeline';
import type { AIProvider, CompletionRequest, CompletionResult } from '@/lib/ai/provider';
import type { EvidenceBundle } from '@/lib/ai/types';
import { makeBundle, makeFinding } from './fixtures';

class Recorder implements AIProvider {
  readonly id = 'recorder';
  readonly name = 'Recorder';
  sent = '';
  constructor(readonly isExternal: boolean) {}
  available() {
    return true;
  }
  async complete(req: CompletionRequest): Promise<CompletionResult> {
    this.sent = JSON.stringify(req);
    return {
      json: {
        shortAnswer: 'There is not enough data to answer that yet.',
        detail: [],
        citedFindingIds: [],
        confidence: 'low',
        suggestedQuestionsForClinician: [],
        notEnoughData: true,
      },
      providerId: this.id,
    };
  }
}

const SUMMARY = {
  readingCount: 1,
  average: 987.1,
  median: 987.2,
  standardDeviation: 987.3,
  coefficientOfVariationPercent: 987.4,
  percentOfReadingsInTargetRange: 987.5,
  percentOfReadingsAboveTargetRange: 987.6,
  percentOfReadingsBelowTargetRange: 987.7,
  daysWithReadings: 1,
  readingsPerDay: 1,
  trendClassification: 'insufficient-data',
  trendDaysOfData: 1,
  trendChangePerWeek: 987.8,
  unusualReadingCount: 0,
};

async function sentTo(bundle: EvidenceBundle, isExternal = true): Promise<string> {
  const provider = new Recorder(isExternal);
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

describe('what leaves for an external provider', () => {
  it('holds back every number that covers fewer than five readings', async () => {
    const sent = await sentTo(makeBundle({ summary: SUMMARY, findings: [] }));
    expect(sent).not.toMatch(/987\.\d/);
  });

  it('sends the averages once five readings are behind them, but never a median', async () => {
    const sent = await sentTo(
      makeBundle({
        summary: { ...SUMMARY, readingCount: 5, trendDaysOfData: 5 },
        findings: [],
      }),
    );
    expect(sent).toContain('987.1');
    expect(sent).toContain('987.8');
    // With an odd number of readings the median is one of them, exactly.
    expect(sent).not.toContain('987.2');
  });

  it('holds back a finding with a group of fewer than five, and says one was held back', async () => {
    const sent = await sentTo(
      makeBundle({
        findings: [
          makeFinding({ id: 'small', statement: 'Averaged 12.3 (n=1).', smallestGroup: 4 }),
          makeFinding({ id: 'large', statement: 'Averaged 45.6 (n=9).', smallestGroup: 5 }),
        ],
      }),
    );
    expect(sent).not.toContain('Averaged 12.3');
    expect(sent).toContain('Averaged 45.6');
    expect(sent).toContain('fewer than 5 of your records');
  });

  it('fails closed on a finding or a summary field nobody has sized', async () => {
    const unsized = makeFinding({ statement: 'Unsized 78.9.' }) as Partial<
      ReturnType<typeof makeFinding>
    >;
    delete unsized.smallestGroup;
    const sent = await sentTo(
      makeBundle({
        summary: { ...SUMMARY, readingCount: 100, lastReading: 654.3 },
        findings: [unsized as ReturnType<typeof makeFinding>],
      }),
    );
    expect(sent).not.toContain('Unsized 78.9');
    expect(sent).not.toContain('654.3');
  });

  it('applies to the weekly summary too', async () => {
    const provider = new Recorder(true);
    await summarizePeriod({
      bundle: makeBundle({ summary: SUMMARY, findings: [] }),
      detailLevel: 'standard',
      provider,
      externalConsent: true,
    });
    expect(provider.sent).not.toBe('');
    expect(provider.sent).not.toMatch(/987\.\d/);
  });

  it('leaves the bundle whole for the engine that runs inside DiaLog', async () => {
    const sent = await sentTo(makeBundle({ summary: SUMMARY, findings: [] }), false);
    expect(sent).toContain('987.2');
  });
});
