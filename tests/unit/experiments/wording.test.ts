/**
 * Everything an experiment says passes the medical-safety filter used for the
 * assistant, for every habit, verdict and unit. "Safe" also has to mean the
 * real text: the run-time fallback must never be what a person ends up reading.
 */
import { describe, expect, it } from 'vitest';
import { collectStrings, findUnsafeLanguage } from '@/lib/ai/guardrails';
import {
  analyzeExperiment,
  type DayResult,
  type ExperimentAnalysis,
  type VerdictReason,
} from '@/lib/experiments/analysis';
import {
  accountForDays,
  DAY_STATUS_LABELS,
  describeDesignLimit,
  describeResult,
  VERDICT_LABELS,
} from '@/lib/experiments/describe';
import {
  ALPHA,
  BLOCK_OPTIONS,
  buildSchedule,
  planSnapshot,
  requiredBlocks,
  WORTHWHILE_DIFFERENCE_MGDL,
} from '@/lib/experiments/design';
import * as habits from '@/lib/experiments/habits';

const { HABITS, HABIT_IDS } = habits;

const CASES: Record<VerdictReason, { differences: number[]; endedEarly?: boolean }> = {
  'smaller-rise': { differences: [-30, -25, -28, -35, -20, -31, -22, -27] },
  'larger-rise': { differences: [30, 25, 28, 35, 20, 31, 22, 27] },
  'no-worthwhile-drop': { differences: [3, -4, 5, -2, 1, -3, 4, -5] },
  'interval-too-wide': { differences: [60, -80, 20, -70, 40, -60, 30, -50] },
  'too-few-blocks': { differences: [-20, -30, -25, -22] },
  'ended-early': { differences: [-30, -25, -28, -35, -20, -31, -22, -27], endedEarly: true },
};

function result(reason: VerdictReason): { analysis: ExperimentAnalysis; days: DayResult[] } {
  const { differences, endedEarly = false } = CASES[reason];
  const days: DayResult[] = buildSchedule(5, differences.length, '2026-03-01').map((d) => ({
    ...d,
    adherence: d.position === 0 ? 'FOLLOWED' : 'NOT_FOLLOWED',
    status: 'usable',
    changeMgdl: 40 + (d.arm === 'HABIT' ? differences[d.blockIndex]! : 0),
  }));
  const analysis = analyzeExperiment(
    days,
    {
      blocks: differences.length,
      requiredBlocks: requiredBlocks(differences.length),
      alpha: ALPHA,
      worthwhileDifferenceMgdl: WORTHWHILE_DIFFERENCE_MGDL,
    },
    { endedEarly },
  );
  expect(analysis.reason).toBe(reason);
  return { analysis, days };
}

describe('experiment wording', () => {
  it('the catalogue, plans, prompts and labels pass the safety filter', () => {
    const texts = [
      ...collectStrings(habits),
      ...collectStrings(VERDICT_LABELS),
      ...collectStrings(DAY_STATUS_LABELS),
      ...BLOCK_OPTIONS.map(describeDesignLimit),
      ...HABIT_IDS.flatMap((id) => collectStrings(planSnapshot(id, 8, HABITS[id].mealName))),
    ];
    expect(texts.length).toBeGreaterThan(50);
    for (const text of texts) expect(findUnsafeLanguage(text), text).toEqual([]);
  });

  it('every result, in both units, passes without needing the fallback', () => {
    for (const reason of Object.keys(CASES) as VerdictReason[]) {
      const { analysis, days } = result(reason);
      for (const id of HABIT_IDS) {
        for (const unit of ['MGDL', 'MMOLL'] as const) {
          const text = describeResult(HABITS[id], analysis, days, WORTHWHILE_DIFFERENCE_MGDL, unit);
          expect(text.headline.startsWith(VERDICT_LABELS[analysis.verdict])).toBe(true);
          expect(collectStrings(text).join(' ')).not.toMatch(
            /\b(should|must|cause[sd]?|proves?)\b/i,
          );
          expect(collectStrings(text).join(' ')).not.toMatch(/NaN|undefined|null|Infinity/);
        }
      }
    }
  });

  it('offers only everyday habits', () => {
    for (const text of collectStrings(HABITS)) {
      expect(text).not.toMatch(/\b(insulin|dose|medic\w*|fast(?:ing)?|skip|tablet|supplement)\b/i);
    }
  });

  it('says upfront when a design is too small', () => {
    expect(describeDesignLimit(4)).toMatch(/^Too small to answer.*1 time in 8 \(p = 0\.125/);
    expect(describeDesignLimit(6)).toMatch(/Every single day.*0\.031/);
    expect(describeDesignLimit(8)).toMatch(/up to 2 pairs.*0\.008/);
  });

  it('accounts for every planned day, whatever happened to it', () => {
    const { days } = result('smaller-rise');
    const patchy = days.map((d, i): DayResult => {
      if (i < 2) return { ...d, changeMgdl: null, status: 'no-meal' };
      if (i === 2) return { ...d, changeMgdl: null, status: 'no-reading-before', adherence: null };
      if (i > 13) return { ...d, changeMgdl: null, status: 'not-reached', adherence: null };
      return d;
    });
    const account = accountForDays(patchy);
    expect(account).toMatchObject({ planned: 16, measured: 11, notRecorded: 1 });
    expect(account.missing.reduce((n, r) => n + r.count, 0) + account.measured).toBe(16);
    expect(account.followed + account.notFollowed + account.notRecorded).toBe(14);
  });

  it('reads correctly', () => {
    const { analysis, days } = result('smaller-rise');
    const text = describeResult(
      HABITS['walk-after-dinner'],
      analysis,
      days,
      WORTHWHILE_DIFFERENCE_MGDL,
      'MGDL',
    );
    expect(text).toMatchInlineSnapshot(`
      {
        "days": "16 of 16 planned days were measured. You marked 8 days as followed and 8 as not followed. Days are compared by what was planned, followed or not, because leaving out the days that did not go to plan would tilt the comparison.",
        "estimate": "27 mg/dL lower",
        "finding": "Across 8 pairs of days, the average change from before dinner was +13 mg/dL on walk days and +40 mg/dL on usual days: 27 mg/dL lower. The plausible range (95% interval) is between 23 and 31 mg/dL lower.",
        "headline": "Supported: your glucose rose less after dinner on walk days.",
        "meaning": "If the habit made no difference, drawing the days in a random order would give a gap at least this large, in either direction, with probability 0.008. The plan set 0.05 as the line before the first day.",
        "range": "between 23 and 31 mg/dL lower",
      }
    `);
  });
});

describe('a verdict that rules out a worthwhile drop', () => {
  const describeDifferences = (differences: number[], unit: 'MGDL' | 'MMOLL' = 'MGDL') => {
    const days: DayResult[] = buildSchedule(5, differences.length, '2026-03-01').map((d) => ({
      ...d,
      adherence: 'FOLLOWED',
      status: 'usable',
      changeMgdl: 40 + (d.arm === 'HABIT' ? differences[d.blockIndex]! : 0),
    }));
    const analysis = analyzeExperiment(
      days,
      {
        blocks: differences.length,
        requiredBlocks: requiredBlocks(differences.length),
        alpha: ALPHA,
        worthwhileDifferenceMgdl: WORTHWHILE_DIFFERENCE_MGDL,
      },
      { endedEarly: false },
    );
    expect(analysis.reason).toBe('no-worthwhile-drop');
    return describeResult(
      HABITS['walk-after-dinner'],
      analysis,
      days,
      WORTHWHILE_DIFFERENCE_MGDL,
      unit,
    );
  };

  // The headline used to read "if there is a difference, it is probably
  // smaller than 18 mg/dL" over a measured rise of 33 mg/dL.
  it('never claims a large rise is small, and says the habit days were higher', () => {
    for (const differences of [
      [-1, 40, 40, 40, 40, 40],
      [0, 25, 25, 25, 25, 25],
    ]) {
      const text = describeDifferences(differences);
      const all = `${text.headline} ${text.meaning}`;
      expect(all).not.toMatch(/if there is a difference|probably smaller than|no difference/i);
      expect(text.headline).toMatch(/rose \d+ mg\/dL more .* on walk days/);
      expect(text.headline).toMatch(/drop of 18 mg\/dL or more is unlikely/);
      expect(text.meaning).toMatch(/The change may be higher still/);
    }
  });

  it('states only the excluded drop when the habit days were not higher', () => {
    const text = describeDifferences([3, -8, 5, -7, 1, -6, 4, -5]);
    expect(text.headline).toBe('Not supported: a drop of 18 mg/dL or more is unlikely.');
    expect(text.meaning).toMatch(/may still be a little lower/i);
  });
});

describe('glucose that fell after eating', () => {
  /** Eight pairs around two typical changes, with a little scatter that differs between pairs. */
  const read = (habit: number, usual: number, scatter = 3) => {
    const days: DayResult[] = buildSchedule(5, 8, '2026-03-01').map((d) => ({
      ...d,
      adherence: 'FOLLOWED',
      status: 'usable',
      changeMgdl:
        d.arm === 'HABIT' ? habit + ((d.blockIndex % 5) - 2) * scatter : usual - (d.blockIndex % 3),
    }));
    const plan = {
      blocks: 8,
      requiredBlocks: requiredBlocks(8),
      alpha: ALPHA,
      worthwhileDifferenceMgdl: WORTHWHILE_DIFFERENCE_MGDL,
    };
    const analysis = analyzeExperiment(days, plan, { endedEarly: false });
    const text = describeResult(
      HABITS['walk-after-dinner'],
      analysis,
      days,
      WORTHWHILE_DIFFERENCE_MGDL,
      'MGDL',
    );
    return { reason: analysis.reason, ...text };
  };

  // Usual days fell by 40 and walk days by 20: "rose 20 mg/dL more" is false.
  it.each([
    ['larger-rise', -20, -40],
    ['larger-rise', 12, -12],
    ['smaller-rise', -40, -10],
    ['smaller-rise', -12, 15],
  ])('is never called a rise (%s, %i and %i)', (reason, habit, usual) => {
    const text = read(habit, usual);
    expect(text.reason).toBe(reason);
    expect(Object.values(text).slice(1).join(' ')).not.toMatch(/\brose|\brise/);
    expect(text.headline).toContain(
      reason === 'larger-rise' ? 'change after dinner was higher, not lower,' : 'was lower',
    );
    expect(text.headline).toContain('measured from before eating');
    expect(Object.values(text).join(' ')).not.toMatch(/\bended\b/);
  });

  it('keeps to the measured direction when only a worthwhile drop is ruled out', () => {
    const text = read(-25, -30, 9);
    expect(text.reason).toBe('no-worthwhile-drop');
    expect(text.headline).toMatch(
      /^Not supported: your glucose change after dinner was \d mg\/dL higher/,
    );
    expect(Object.values(text).slice(1).join(' ')).not.toMatch(/\brose|\brise/);
  });

  // Six pairs, 200 to 160 on walk days and 120 to 100 on usual days. The change
  // is 20 lower, and glucose finishes 60 higher: "ended lower" is false.
  it('speaks of the change, not of where glucose finished', () => {
    const [walk, usual] = [160 - 200, 100 - 120];
    const days: DayResult[] = buildSchedule(5, 6, '2026-03-01').map((d) => ({
      ...d,
      adherence: 'FOLLOWED',
      status: 'usable',
      changeMgdl: d.arm === 'HABIT' ? walk : usual,
    }));
    const plan = {
      blocks: 6,
      requiredBlocks: requiredBlocks(6),
      alpha: ALPHA,
      worthwhileDifferenceMgdl: WORTHWHILE_DIFFERENCE_MGDL,
    };
    const analysis = analyzeExperiment(days, plan, { endedEarly: false });
    const text = describeResult(
      HABITS['walk-after-dinner'],
      analysis,
      days,
      WORTHWHILE_DIFFERENCE_MGDL,
      'MGDL',
    );
    expect(text.headline).toBe(
      'Supported: your glucose change after dinner was lower on walk days, measured from before eating.',
    );
    expect(text.estimate).toBe('20 mg/dL lower');
    expect(Object.values(text).join(' ')).not.toMatch(/\bended\b|glucose (was|is) lower/);
  });

  it('says so in the headline when a supported difference is under the size worth having', () => {
    const days: DayResult[] = buildSchedule(5, 8, '2026-03-01').map((d) => ({
      ...d,
      adherence: 'FOLLOWED',
      status: 'usable',
      changeMgdl: d.arm === 'HABIT' ? 35 : 40,
    }));
    const plan = {
      blocks: 8,
      requiredBlocks: requiredBlocks(8),
      alpha: ALPHA,
      worthwhileDifferenceMgdl: WORTHWHILE_DIFFERENCE_MGDL,
    };
    const analysis = analyzeExperiment(days, plan, { endedEarly: false });
    const text = describeResult(HABITS['walk-after-dinner'], analysis, days, 18, 'MGDL');
    expect(text.headline).toBe(
      'Supported, but the difference is small: your glucose rose less after dinner on walk days.',
    );
  });

  // A tiny difference can still be consistent enough to pass the test.
  it.each([-0.2, 0.2])('gives no direction to a difference that rounds to zero (%d)', (shift) => {
    const days: DayResult[] = buildSchedule(5, 8, '2026-03-01').map((d) => ({
      ...d,
      adherence: 'FOLLOWED',
      status: 'usable',
      changeMgdl: d.arm === 'HABIT' ? 30 + shift : 30,
    }));
    const plan = {
      blocks: 8,
      requiredBlocks: requiredBlocks(8),
      alpha: ALPHA,
      worthwhileDifferenceMgdl: WORTHWHILE_DIFFERENCE_MGDL,
    };
    const analysis = analyzeExperiment(days, plan, { endedEarly: false });
    expect(analysis.reason).toBe(shift < 0 ? 'smaller-rise' : 'larger-rise');
    for (const unit of ['MGDL', 'MMOLL'] as const) {
      const text = describeResult(HABITS['walk-after-dinner'], analysis, days, 18, unit);
      expect(text.headline).toContain('about the same');
      expect(text.estimate).toBe('Almost none');
      expect(text.range).toBe('almost no difference either way');
      expect(Object.values(text).join(' ')).not.toMatch(
        /\b(less|more|lower|higher|other way)\b(?! than)/,
      );
    }
  });

  it('still says "rose" when it rose on both kinds of day', () => {
    expect(read(20, 50).headline).toContain('rose less');
    expect(read(50, 20).headline).toContain('rose more, not less,');
  });
});

describe('a range that touches zero', () => {
  // Seen in the demo: "between 0.0 mmol/L and 2.0 mmol/L smaller".
  it('is put in words rather than as a zero amount', () => {
    const { analysis, days } = result('interval-too-wide');
    const text = (low: number, high: number) =>
      describeResult(
        HABITS['walk-after-dinner'],
        { ...analysis, interval: { low, high } },
        days,
        WORTHWHILE_DIFFERENCE_MGDL,
        'MMOLL',
      ).finding;
    expect(text(-35, 0)).toContain('anywhere from almost no difference to 1.9 mmol/L lower');
    expect(text(-0.5, 35)).toContain('anywhere from almost no difference to 1.9 mmol/L higher');
    expect(text(-35, 35)).toContain('anywhere from 1.9 mmol/L lower to 1.9 mmol/L higher');
  });
});
