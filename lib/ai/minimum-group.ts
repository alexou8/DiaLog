/**
 * Minimum group size for anything sent to an external AI provider.
 *
 * "Only aggregates leave" is not a promise about privacy on its own: the
 * average of one reading is that reading. So an average, spread or percentage
 * is sent only when it covers at least MIN_SHARED_GROUP records, and a
 * comparison only when its smallest group does.
 *
 * This is a floor, not anonymity. Five is a chosen number, counts are still
 * sent, and the person's own question is sent as they wrote it. The engine
 * that runs inside DiaLog gets the whole bundle, because nothing leaves.
 */
import { MIN_SHARED_GROUP } from '@/lib/domain/evidence';
import type { EvidenceBundle } from './types';

/**
 * Every summary field that may be sent, and the count that has to reach the
 * minimum first (null: the field is itself a count or a category). Anything
 * not listed is dropped, so a new field stays home until someone sizes it.
 *
 * `median` is missing on purpose: with an odd number of readings it is one
 * of them, exactly, however many there are.
 */
const SHAREABLE_SUMMARY: Record<string, string | null> = {
  readingCount: null,
  daysWithReadings: null,
  readingsPerDay: null,
  unusualReadingCount: null,
  trendClassification: null,
  trendDaysOfData: null,
  average: 'readingCount',
  standardDeviation: 'readingCount',
  coefficientOfVariationPercent: 'readingCount',
  percentOfReadingsInTargetRange: 'readingCount',
  percentOfReadingsAboveTargetRange: 'readingCount',
  percentOfReadingsBelowTargetRange: 'readingCount',
  trendChangePerWeek: 'trendDaysOfData',
};

const largeEnough = (count: unknown): boolean =>
  typeof count === 'number' && count >= MIN_SHARED_GROUP;

export function withholdSmallGroups(bundle: EvidenceBundle): EvidenceBundle {
  const summary: EvidenceBundle['summary'] = {};
  for (const [key, value] of Object.entries(bundle.summary)) {
    const countedBy = SHAREABLE_SUMMARY[key];
    if (countedBy === undefined) continue;
    summary[key] = countedBy === null || largeEnough(bundle.summary[countedBy]) ? value : null;
  }

  const findings = bundle.findings.filter((finding) => largeEnough(finding.smallestGroup));
  // Said out loud, so the answer can be "too few records" rather than silence.
  const withheld = bundle.findings
    .filter((finding) => !findings.includes(finding))
    .map((finding) => ({
      analysis: finding.kind,
      reason: `One of the groups compared has fewer than ${MIN_SHARED_GROUP} of your records, so DiaLog did not share it.`,
    }));

  return {
    ...bundle,
    summary,
    findings,
    dataQuality: {
      ...bundle.dataQuality,
      skippedAnalyses: [...bundle.dataQuality.skippedAnalyses, ...withheld],
    },
  };
}
