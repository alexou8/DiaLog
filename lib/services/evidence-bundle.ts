/**
 * AnalyticsResult -> EvidenceBundle: the only place the AI's input is built.
 *
 * Pure, and apart from `analytics-service.ts` so it can be tested without a
 * database.
 */
import type { GlucoseUnit, Profile } from '@prisma/client';
import type { EvidenceBundle, ShareableEvidence } from '@/lib/ai/types';
import type { AnalyticsResult } from '@/lib/analytics/engine';
import { protectsSmallGroups, type ReadingWeights } from '@/lib/analytics/figures';
import { MIN_SHARED_GROUP } from '@/lib/domain/evidence';
import { fromMgdl, unitLabel } from '@/lib/domain/units';
import type { AnalyticsWindow } from './analytics-service';

/** Round to the precision that makes sense for the display unit. */
function display(mgdl: number | null, unit: GlucoseUnit): number | null {
  if (mgdl == null) return null;
  const value = fromMgdl(mgdl, unit);
  return unit === 'MMOLL' ? Math.round(value * 10) / 10 : Math.round(value);
}

/** Summary numbers computed from every reading in the period. */
const OF_EVERY_READING = [
  'average',
  'standardDeviation',
  'coefficientOfVariationPercent',
  'percentOfReadingsInTargetRange',
  'percentOfReadingsAboveTargetRange',
  'percentOfReadingsBelowTargetRange',
];

/**
 * Build the evidence bundle handed to the assistant. Contains aggregates and
 * graded findings only — never a list of readings.
 */
export function toEvidenceBundle(
  result: AnalyticsResult,
  profile: Profile,
  window: AnalyticsWindow,
): EvidenceBundle {
  const unit = profile.glucoseUnit;
  const s = result.summary;

  const summary = {
    readingCount: s.count,
    average: display(s.averageMgdl, unit),
    median: display(s.medianMgdl, unit),
    standardDeviation: display(s.sdMgdl, unit),
    coefficientOfVariationPercent: s.cv == null ? null : Math.round(s.cv * 1000) / 10,
    percentOfReadingsInTargetRange: s.percentInRange == null ? null : Math.round(s.percentInRange),
    percentOfReadingsAboveTargetRange:
      s.percentAboveRange == null ? null : Math.round(s.percentAboveRange),
    percentOfReadingsBelowTargetRange:
      s.percentBelowRange == null ? null : Math.round(s.percentBelowRange),
    daysWithReadings: s.daysWithReadings,
    readingsPerDay: s.readingsPerDay == null ? null : Math.round(s.readingsPerDay * 10) / 10,
    trendClassification: result.trend.classification,
    trendDaysOfData: result.trend.sampleSize,
    trendChangePerWeek:
      result.trend.slopeMgdlPerDay == null ? null : display(result.trend.slopeMgdlPerDay * 7, unit),
    unusualReadingCount: result.anomalies.length,
  };

  return {
    generatedAt: new Date().toISOString(),
    periodStart: window.from.toISOString(),
    periodEnd: window.to.toISOString(),
    units: unitLabel(unit) as 'mg/dL' | 'mmol/L',
    targetRange: {
      low: display(profile.targetLowMgdl, unit) ?? 0,
      high: display(profile.targetHighMgdl, unit) ?? 0,
    },
    summary,
    // Without `figures`: they name the readings behind each number.
    findings: result.findings.map(({ figures: _figures, ...finding }) => finding),
    dataQuality: {
      recordCounts: result.dataQuality.counts,
      coverageDays: result.dataQuality.coverageDays,
      skippedAnalyses: result.dataQuality.skippedAnalyses.map((skipped) => ({
        analysis: skipped.analysis,
        reason: skipped.reason,
      })),
    },
    shareable: chooseShareable(result, summary),
  };
}

/**
 * Choose what an external provider may be told, the overall average first and
 * then the findings as the engine ordered them. A finding goes in whole or not
 * at all, and only if its numbers, together with everything already chosen,
 * still protect every small group of readings.
 */
function chooseShareable(
  result: AnalyticsResult,
  summary: Record<string, number | string | null>,
): ShareableEvidence {
  const shareable: ShareableEvidence = { summary: {}, findings: {} };
  const records = result.averageWeights.size;
  if (records < MIN_SHARED_GROUP) return shareable;

  let chosen: ReadingWeights[] = [result.averageWeights];
  for (const key of OF_EVERY_READING) {
    const value = summary[key];
    if (typeof value === 'number') shareable.summary[key] = { value, records };
  }
  for (const { id, figures } of result.findings) {
    if (figures.some((figure) => figure.records < MIN_SHARED_GROUP)) continue;
    const together = [...chosen, ...figures.map((figure) => figure.weights)];
    if (!protectsSmallGroups(together)) continue;
    chosen = together;
    shareable.findings[id] = figures.map(({ label, text, records: n }) => ({
      label,
      text,
      records: n,
    }));
  }
  return shareable;
}
