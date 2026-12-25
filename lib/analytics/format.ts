/**
 * Display formatting for analytics statements.
 *
 * Findings are computed in the canonical storage unit (mg/dL) but are read by
 * a person, so the wording has to be in the unit that person actually uses.
 * Everything that turns a number into words goes through here.
 */
import type { GlucoseUnit } from '@prisma/client';
import { fromMgdl, unitLabel } from '@/lib/domain/units';

export type DisplayUnit = GlucoseUnit;

/** A glucose level, e.g. "8.2 mmol/L" or "148 mg/dL". */
export function formatLevel(mgdl: number, unit: DisplayUnit = 'MGDL'): string {
  const value = fromMgdl(mgdl, unit);
  return `${value.toFixed(unit === 'MMOLL' ? 1 : 0)} ${unitLabel(unit)}`;
}

/**
 * A difference between two levels. Conversion is linear with no offset, so a
 * delta converts exactly like a level does.
 */
export function formatDelta(mgdlDelta: number, unit: DisplayUnit = 'MGDL'): string {
  return formatLevel(Math.abs(mgdlDelta), unit);
}

/** A signed change from a starting level, e.g. "+2.1 mmol/L" or "-4 mg/dL". */
export function formatChange(mgdlChange: number, unit: DisplayUnit = 'MGDL'): string {
  const magnitude = formatDelta(mgdlChange, unit);
  // "-0" reads as a direction, so a change that rounds to nothing has no sign.
  if (Number.parseFloat(magnitude) === 0) return magnitude;
  return `${mgdlChange > 0 ? '+' : '-'}${magnitude}`;
}
