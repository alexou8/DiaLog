/**
 * What the public /demo page shows, computed by the product's own engine.
 *
 * `analyseDemoDays(n)` answers "what would DiaLog say to someone who had been
 * logging for n days?": it takes the last n days of the synthetic history and
 * calls `runAnalytics`, the same function the signed-in app calls. Nothing
 * here decides a grade. This module only selects the window and puts what the
 * engine published about each finding into a sentence.
 *
 * Pure and dependency-light on purpose: it runs in the browser as the visitor
 * moves the control, and at build time for the 1-to-90-day staircase.
 */
import { runAnalytics, type AnalyticsResult } from '@/lib/analytics/engine';
import { buildInsights } from '@/lib/analytics/insights';
import {
  COMPARISON_ALPHA,
  EVIDENCE_LABELS,
  EVIDENCE_THRESHOLDS,
  type EvidenceLevel,
  explainComparisonGrade,
  type Finding,
  gradeEvidence,
} from '@/lib/domain/evidence';
import { daysAgo } from '@/lib/domain/time';
import {
  generateSyntheticHistory,
  SYNTHETIC_DAYS,
  SYNTHETIC_TARGET,
  SYNTHETIC_TIMEZONE,
} from './synthetic-history';

export const DEMO_MAX_DAYS = SYNTHETIC_DAYS;
export const DEMO_PRESETS = [3, 7, 14, 30, 60, 90] as const;

/**
 * The last instant of the synthetic record: the end of 24 August 2026 in
 * Toronto. Fixed rather than "now", so the page is the same on every visit and
 * the server and browser renders agree.
 */
export const DEMO_END = new Date('2026-08-25T03:59:59.000Z');

/**
 * Plain-language questions for the analyses the engine runs today, in display
 * order. This is wording only: which rows appear comes from the engine (see
 * `associationKinds`), so an analysis added or renamed there shows up here
 * under its own insight title without this list being touched.
 */
const QUESTIONS: Record<string, string> = {
  'post-dinner-activity': 'Do evenings with a walk go with lower readings after dinner?',
  'fasting-weekday-weekend': 'Are weekend mornings different from weekday mornings?',
  trend: 'Is the daily average moving?',
  'sleep-duration': 'Do short nights go with higher mornings?',
  'post-meal-carb-bucket': 'Do higher-carb meals go with higher readings?',
  stress: 'Do stressful days look different?',
};

/**
 * Where a two-group finding publishes its group sizes, and which thresholds it
 * is graded on. Findings not listed are explained by sample size alone.
 */
const COMPARISONS: Record<
  string,
  { analysis: string; groups: [key: string, label: string][]; describesFrom?: true }
> = {
  'post-dinner-activity': {
    analysis: 'comparison',
    groups: [
      ['nWithActivity', 'evenings with activity'],
      ['nWithoutActivity', 'evenings without'],
    ],
  },
  'fasting-weekday-weekend': {
    analysis: 'comparison',
    groups: [
      ['nWeekend', 'weekend mornings'],
      ['nWeekday', 'weekday mornings'],
    ],
  },
  'sleep-duration': {
    analysis: 'comparison',
    groups: [
      ['nShort', 'nights under 6 h'],
      ['nAdequate', 'nights of 7 h or more'],
    ],
  },
  stress: {
    analysis: 'comparison',
    groups: [
      ['nHighStress', 'higher-stress days'],
      ['nLowStress', 'lower-stress days'],
    ],
  },
  'post-meal-carb-bucket': {
    analysis: 'association',
    groups: [
      ['highN', 'higher-carb meals'],
      ['lowN', 'lower-carb meals'],
    ],
    // Earns "early" by describing enough meals; only the comparison goes further.
    describesFrom: true,
  },
};

export interface DemoRow {
  kind: string;
  question: string;
  level: EvidenceLevel;
  /** The engine's own statement, or null when it declined to make one. */
  answer: string | null;
  /** Why the grade is what it is: the count, the threshold, and what held it back. */
  why: string;
  /**
   * The count being graded against its thresholds. `n` is null when the engine
   * declined: it reports that there was too little, not how little.
   */
  meter: { n: number | null; marks: { at: number; level: EvidenceLevel }[] } | null;
  pValue: number | null;
}

export interface DemoAnalysis {
  days: number;
  counts: AnalyticsResult['dataQuality']['counts'];
  rows: DemoRow[];
}

// The generator works in UTC calendar days, so it is given the 24th directly:
// `DEMO_END` is already the 25th in UTC.
const history = generateSyntheticHistory(new Date('2026-08-24T12:00:00.000Z'));

function within<T extends { takenAt: Date }>(records: readonly T[], from: Date) {
  return records
    .filter((r) => r.takenAt >= from && r.takenAt <= DEMO_END)
    .map((r, i) => ({ ...r, id: `demo-${i}` }));
}

function runDemoEngine(days: number): AnalyticsResult {
  const from = daysAgo(days, DEMO_END);
  return runAnalytics({
    glucose: within(history.glucose, from),
    meals: within(history.meals, from),
    exercise: within(history.exercise, from),
    sleep: within(history.sleep, from),
    medications: within(history.medications, from),
    // Nobody logged mood or stress in this history, and the page says so.
    moods: [],
    timezone: SYNTHETIC_TIMEZONE,
    displayUnit: 'MMOLL',
    targetRange: SYNTHETIC_TARGET,
    periodStart: from,
    periodEnd: DEMO_END,
  });
}

const NEXT_LEVEL = {
  INSUFFICIENT: 'EARLY',
  EARLY: 'EMERGING',
  EMERGING: 'CONSISTENT',
  CONSISTENT: null,
} as const satisfies Record<EvidenceLevel, EvidenceLevel | null>;

const THRESHOLD_KEY = {
  EARLY: 'early',
  EMERGING: 'emerging',
  CONSISTENT: 'consistent',
} as const;

function label(level: EvidenceLevel): string {
  return EVIDENCE_LABELS[level].label.toLowerCase();
}

function withArticle(level: EvidenceLevel): string {
  const text = label(level);
  return `${/^[aeiou]/.test(text) ? 'an' : 'a'} ${text}`;
}

function marksFor(analysis: string): { at: number; level: EvidenceLevel }[] {
  const t = EVIDENCE_THRESHOLDS[analysis]!;
  return [
    { at: t.early, level: 'EARLY' },
    { at: t.emerging, level: 'EMERGING' },
    { at: t.consistent, level: 'CONSISTENT' },
  ];
}

function nextThreshold(analysis: string, level: EvidenceLevel): string {
  const next = NEXT_LEVEL[level];
  if (!next) return '';
  return `${withArticle(next)} needs ${EVIDENCE_THRESHOLDS[analysis]![THRESHOLD_KEY[next]]}`;
}

function sentence(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function formatP(p: number): string {
  return p < 0.001 ? 'p < 0.001' : `p = ${p.toFixed(p < 0.1 ? 3 : 2)}`;
}

/** What a meal finding says of itself when it could not measure change (associations.ts). */
const LEVELS_ONLY = 'level after the meal';

const ASSOCIATION_PREFIX = 'association:';

/** Every association the engine ran, whether it produced a finding or declined. */
function associationKinds(result: AnalyticsResult): string[] {
  const declined = result.dataQuality.skippedAnalyses
    .filter((s) => s.analysis.startsWith(ASSOCIATION_PREFIX))
    .map((s) => s.analysis.slice(ASSOCIATION_PREFIX.length));
  return [...result.findings.map((f) => f.kind), ...declined];
}

function numberMetric(finding: Finding, key: string): number | null {
  const value = finding.metrics[key];
  return typeof value === 'number' ? value : null;
}

/** An analysis the engine declined. It says there was too little, so this does too. */
function declinedRow(kind: string, result: AnalyticsResult): DemoRow {
  const comparison = COMPARISONS[kind];
  const early = comparison ? EVIDENCE_THRESHOLDS[comparison.analysis]!.early : null;
  let why = 'The engine found too few comparable records to make any statement.';
  if (kind === 'stress' && result.dataQuality.counts.moods === 0) {
    why = `Stress was never logged, so there are 0 days to compare where an early signal needs ${early}. More days will not change that.`;
  } else if (comparison?.describesFrom) {
    why = `Too few meals with a carb amount and a reading afterwards: an early signal needs ${early}.`;
  } else if (comparison) {
    const [a, b] = comparison.groups;
    why = `It takes both ${a![1]} and ${b![1]}. Counted as twice the smaller group, there are fewer than the ${early} an early signal needs.`;
  }
  return {
    kind,
    question: QUESTIONS[kind] ?? sentence(kind.replaceAll('-', ' ')),
    level: 'INSUFFICIENT',
    answer: null,
    why,
    meter: comparison
      ? {
          n: null,
          marks: marksFor(comparison.analysis).slice(0, comparison.describesFrom ? 1 : 3),
        }
      : null,
    pValue: null,
  };
}

/**
 * A finding, with its grade put into words. The grade shown is always the
 * finding's own `evidenceLevel`; the group sizes, p-value and effect size it
 * published are run back through the domain's grading rule only to say which
 * part of the rule decided it.
 */
function findingRow(finding: Finding, title: string | undefined): DemoRow {
  const { kind, evidenceLevel: level } = finding;
  const comparison = COMPARISONS[kind];
  const groups = comparison?.groups.map(([key, name]) => ({
    n: numberMetric(finding, key),
    name,
  }));
  // Meal findings compare matched meals where enough had a starting reading,
  // and otherwise only describe levels, which the engine never grades above
  // an early signal.
  const matchedPairs = numberMetric(finding, 'matchedPairs');
  const comparedOn = finding.metrics.comparedOn;
  const matched = matchedPairs !== null && comparedOn !== LEVELS_ONLY;
  const pValue = numberMetric(finding, matched ? 'matchedPValue' : 'welchPValue');
  const row = {
    kind,
    question: QUESTIONS[kind] ?? title ?? sentence(kind.replaceAll('-', ' ')),
    level,
    answer: finding.statement,
    pValue,
  };

  if (!comparison || !groups || groups.some((g) => g.n === null)) {
    return { ...row, why: `Based on ${finding.sampleSize} records.`, meter: null };
  }

  const { analysis, describesFrom } = comparison;
  const grade = explainComparisonGrade(
    {
      nA: matched ? matchedPairs : groups[0]!.n!,
      nB: matched ? matchedPairs : groups[1]!.n!,
      pValue,
      effectSize: numberMetric(finding, matched ? 'matchedEffectSize' : 'cohensD'),
    },
    analysis,
  );
  const n = grade.gradedSampleSize;
  const thresholds = EVIDENCE_THRESHOLDS[analysis]!;
  // "Label: count" rather than "count label", which would need a plural for 1.
  const counts = sentence(groups.map((g) => `${g.name}: ${g.n}`).join(', '));
  const working = matched
    ? `Pairs of comparable meals with a reading before eating: ${matchedPairs}. That is ${n} meals`
    : `${counts}. Twice the smaller group is ${n}`;
  const test = pValue === null ? '' : ` (${formatP(pValue)})`;

  let why: string;
  if (comparedOn === LEVELS_ONLY && n >= thresholds.emerging) {
    why = `${working}, but too few comparable meals had a reading just before eating. Without one a high reading may only mean a high start, so it stays ${withArticle(level)}.`;
  } else if (describesFrom && !matched && n < thresholds.emerging) {
    why = `${finding.sampleSize} meals are enough to describe (it takes ${thresholds.early}), but a comparison is only as strong as its smaller group. ${working}, and ${nextThreshold(analysis, 'EARLY')}.`;
  } else if (grade.cappedBy) {
    const reason =
      grade.cappedBy === 'noise'
        ? `the difference cannot be told apart from noise${test}`
        : `the difference is too small to matter${test}`;
    why = `${working}, enough for ${withArticle(grade.levelBySize)}, but ${reason}. So it stays ${withArticle(level)}.`;
  } else if (level === 'EARLY') {
    const doubt =
      pValue !== null && pValue < COMPARISON_ALPHA
        ? `The difference may be real${test}, but that is too few to call it a pattern.`
        : `The difference itself is still within noise${test}.`;
    why = `${working}, and ${nextThreshold(analysis, level)}. ${doubt}`;
  } else {
    const passed = level === 'CONSISTENT' ? thresholds.consistent : thresholds.emerging;
    const next = nextThreshold(analysis, level);
    why = `${working}, which reaches the ${passed} needed, and the difference stands clear of noise${test}.${next ? ` ${sentence(next)}.` : ''}`;
  }
  return {
    ...row,
    why,
    meter: { n, marks: marksFor(analysis).slice(describesFrom ? 1 : 0) },
  };
}

function trendRow(result: AnalyticsResult): DemoRow {
  const n = result.trend.sampleSize;
  const level = gradeEvidence(n, 'trend');
  const next = nextThreshold('trend', level);
  const days = `${n} ${n === 1 ? 'day' : 'days'} with a reading`;
  return {
    kind: 'trend',
    question: QUESTIONS.trend!,
    level,
    answer: buildInsights(result).find((card) => card.kind === 'trend')?.summary ?? null,
    why: next
      ? `${days}, and ${next}.`
      : `${days}, which reaches the ${EVIDENCE_THRESHOLDS.trend!.consistent} needed.`,
    meter: { n, marks: marksFor('trend') },
    pValue: result.trend.mannKendallPValue,
  };
}

function displayOrder(kind: string): number {
  const index = Object.keys(QUESTIONS).indexOf(kind);
  return index === -1 ? Number.MAX_SAFE_INTEGER : index;
}

/** Run the engine over the last `days` days of the synthetic history. */
export function analyseDemoDays(days: number): DemoAnalysis {
  const result = runDemoEngine(days);
  const titles = new Map(buildInsights(result).map((card) => [card.kind, card.title]));
  const rows = associationKinds(result).map((kind) => {
    const finding = result.findings.find((f) => f.kind === kind);
    return finding ? findingRow(finding, titles.get(kind)) : declinedRow(kind, result);
  });
  return {
    days,
    counts: result.dataQuality.counts,
    rows: [...rows, trendRow(result)].sort((a, b) => displayOrder(a.kind) - displayOrder(b.kind)),
  };
}

/** Per question, its grade at each length of history; index 0 is one day. */
export type GradeTimeline = Record<string, EvidenceLevel[]>;

/** Runs the engine once for every length of history from 1 day to the full record. */
export function buildGradeTimeline(): GradeTimeline {
  const timeline: GradeTimeline = {};
  for (let days = 1; days <= DEMO_MAX_DAYS; days++) {
    for (const row of analyseDemoDays(days).rows) {
      timeline[row.kind] ??= Array.from({ length: DEMO_MAX_DAYS }, () => 'INSUFFICIENT' as const);
      timeline[row.kind]![days - 1] = row.level;
    }
  }
  return timeline;
}

/** The first day of every new grade, as [day, level] pairs starting at day 1. */
export function gradeSteps(
  levels: readonly EvidenceLevel[],
): { day: number; level: EvidenceLevel }[] {
  return levels.flatMap((level, i) =>
    i === 0 || levels[i - 1] !== level ? [{ day: i + 1, level }] : [],
  );
}
