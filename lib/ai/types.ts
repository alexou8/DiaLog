/**
 * Structural input type for the AI subsystem.
 *
 * The analytics engine (`lib/analytics/engine.ts`, owned by another agent)
 * produces its own `AnalyticsResult` shape. The AI layer never imports it —
 * the app layer is responsible for mapping analytics output onto this
 * `EvidenceBundle` shape before calling into `lib/ai`. This keeps the AI
 * subsystem decoupled from analytics internals and testable in isolation.
 *
 * This is also, per `lib/domain/evidence.ts`, the *only* data shape the AI
 * is allowed to reason from: a bundle of `Finding`s plus a small summary —
 * never raw readings, raw meals, or raw records of any kind.
 */
import type { Finding } from '@/lib/domain/evidence';

/** A number, and how many distinct records it was computed from. */
export interface SharedNumber {
  value: number;
  records: number;
}

/** A glucose number quoted in a finding, exactly as the statement writes it. */
export interface SharedFigure {
  label: string;
  text: string;
  records: number;
}

/**
 * The numbers that may go to an external provider, chosen together so that no
 * combination of them isolates a few readings. A finding missing from
 * `findings` may not be sent.
 */
export interface ShareableEvidence {
  summary: Record<string, SharedNumber>;
  findings: Record<string, SharedFigure[]>;
}

export interface EvidenceBundle {
  generatedAt: string;
  periodStart: string;
  periodEnd: string;
  units: 'mg/dL' | 'mmol/L';
  targetRange: { low: number; high: number };
  summary: Record<string, number | string | null>;
  findings: Finding[];
  dataQuality: {
    recordCounts: Record<string, number>;
    coverageDays: number;
    skippedAnalyses: { analysis: string; reason: string }[];
  };
  /** Absent means nothing but counts may be sent (see external-bundle.ts). */
  shareable?: ShareableEvidence;
}

export type { Finding };
