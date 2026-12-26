/**
 * What an external AI provider is sent instead of the evidence bundle.
 *
 * Built up from an allowlist, never by removing things from the full bundle:
 * a field nobody listed here cannot leave. Every glucose number is sent with
 * the count of distinct records it was computed from, and only when that count
 * reaches MIN_SHARED_GROUP. "Only aggregates leave" is not a privacy promise by
 * itself: the average of one reading is that reading.
 *
 * Numbers can also be subtracted from one another. Which ones are safe to send
 * together needs the readings, so it is decided where the bundle is built
 * (lib/services/evidence-bundle.ts, using lib/analytics/figures.ts) and arrives
 * here as `shareable`. A bundle without it sends no glucose numbers at all.
 *
 * Two are never sent. The median is one exact reading when the count is odd.
 * The weekly change is the median of the slopes between pairs of days
 * (Theil-Sen), so it can come from two days alone.
 *
 * This is a floor, not anonymity: five is a chosen number, counts are still
 * sent, and payloads from different days could be compared with each other.
 */
import { MIN_SHARED_GROUP } from '@/lib/domain/evidence';
import type { EvidenceBundle, Finding, SharedFigure, SharedNumber } from './types';

/** Counts and categories. None of them is a glucose value. */
const SUMMARY_COUNTS = [
  'readingCount',
  'daysWithReadings',
  'readingsPerDay',
  'unusualReadingCount',
  'trendClassification',
  'trendDaysOfData',
] as const;

const SUMMARY_NUMBERS = [
  'average',
  'standardDeviation',
  'coefficientOfVariationPercent',
  'percentOfReadingsInTargetRange',
  'percentOfReadingsAboveTargetRange',
  'percentOfReadingsBelowTargetRange',
] as const;

type ExternalFinding = Pick<
  Finding,
  | 'id'
  | 'kind'
  | 'statement'
  | 'sampleSize'
  | 'evidenceLevel'
  | 'source'
  | 'basis'
  | 'periodStart'
  | 'periodEnd'
  | 'caveats'
> & { figures: SharedFigure[] };

export interface ExternalBundle extends Omit<EvidenceBundle, 'summary' | 'findings' | 'shareable'> {
  summary: Record<string, number | string | null | SharedNumber>;
  findings: ExternalFinding[];
}

const coversEnough = ({ records }: { records: number }): boolean => records >= MIN_SHARED_GROUP;

/** True when the statement quotes a glucose number that is not one of `figures`. */
function quotesUnlistedNumber(statement: string, figures: readonly SharedFigure[]): boolean {
  const rest = figures.reduce((text, figure) => text.replace(figure.text, ''), statement);
  return /\d\s*(mmol\/L|mg\/dL)/i.test(rest);
}

function toExternalFinding(finding: Finding, bundle: EvidenceBundle): ExternalFinding | null {
  const figures = bundle.shareable?.findings[finding.id];
  if (!figures || !figures.every(coversEnough)) return null;
  if (quotesUnlistedNumber(finding.statement, figures)) return null;
  return {
    id: finding.id,
    kind: finding.kind,
    statement: finding.statement,
    figures: figures.map(({ label, text, records }) => ({ label, text, records })),
    sampleSize: finding.sampleSize,
    evidenceLevel: finding.evidenceLevel,
    source: finding.source,
    basis: finding.basis,
    periodStart: finding.periodStart,
    periodEnd: finding.periodEnd,
    caveats: finding.caveats,
  };
}

export function toExternalBundle(bundle: EvidenceBundle): ExternalBundle {
  const summary: ExternalBundle['summary'] = {};
  for (const key of SUMMARY_COUNTS) {
    if (bundle.summary[key] !== undefined) summary[key] = bundle.summary[key];
  }
  for (const key of SUMMARY_NUMBERS) {
    const number = bundle.shareable?.summary[key];
    if (number && coversEnough(number)) {
      summary[key] = { value: number.value, records: number.records };
    }
  }

  const findings: ExternalFinding[] = [];
  // Said out loud, so the answer can be "too few records" rather than silence.
  const withheld: { analysis: string; reason: string }[] = [];
  for (const finding of bundle.findings) {
    const external = toExternalFinding(finding, bundle);
    if (external) findings.push(external);
    else {
      withheld.push({
        analysis: finding.kind,
        reason: `Not shared: one of its numbers covers fewer than ${MIN_SHARED_GROUP} of your records, or could be used to work one out.`,
      });
    }
  }

  const { recordCounts, coverageDays, skippedAnalyses } = bundle.dataQuality;
  return {
    generatedAt: bundle.generatedAt,
    periodStart: bundle.periodStart,
    periodEnd: bundle.periodEnd,
    units: bundle.units,
    targetRange: bundle.targetRange,
    summary,
    findings,
    dataQuality: {
      recordCounts,
      coverageDays,
      skippedAnalyses: [...skippedAnalyses, ...withheld],
    },
  };
}
