/**
 * The public experiment scene says things about the method. These hold it to
 * them, using the same functions the page calls.
 */
import { describe, expect, it } from 'vitest';
import {
  buildDemoTally,
  DEMO_BLOCKS,
  DEMO_EFFECT_NAMES,
  DEMO_EFFECTS,
  DEMO_REPEATS,
  demoEffectFrom,
  runDemoExperiment,
} from '@/lib/demo/experiment-demo';
import { ALPHA, WORTHWHILE_DIFFERENCE_MGDL } from '@/lib/experiments/design';

const tally = buildDemoTally();

describe('the demo experiment', () => {
  it('is deterministic, so the prerendered page and the browser agree', () => {
    expect(runDemoExperiment(36, 8, 5)).toEqual(runDemoExperiment(36, 8, 5));
  });

  it('opens on a supported result, and an inconclusive one is one press away', () => {
    expect(runDemoExperiment(36, 8, 1).analysis.verdict).toBe('supported');
    expect(runDemoExperiment(18, 8, 1).analysis.verdict).toBe('inconclusive');
    expect(runDemoExperiment(36, 4, 1).analysis.verdict).toBe('inconclusive');
  });

  it('opens on the effect an address names, and only on one that exists', () => {
    for (const effect of DEMO_EFFECTS) {
      expect(demoEffectFrom(DEMO_EFFECT_NAMES[effect])).toBe(effect);
    }
    for (const unknown of [null, '', '18', 'STRONG', 'toString', '<script>']) {
      expect(demoEffectFrom(unknown)).toBe(36);
    }
  });

  it('gives a different one of the three answers for each effect the landing page offers', () => {
    const results = DEMO_EFFECTS.map((effect) => runDemoExperiment(effect, 8, 1));
    expect(results.map((r) => r.analysis.verdict)).toEqual([
      'not-supported',
      'inconclusive',
      'supported',
    ]);
    expect(results.map((r) => r.text.estimate)).toEqual([
      'Almost none',
      '0.8 mmol/L lower',
      '1.7 mmol/L lower',
    ]);
    // The prominent numbers are the ones the full sentence gives.
    for (const { text } of results) expect(text.finding).toContain(text.range);
  });

  it('gives the same evenings whatever effect is chosen, apart from the effect', () => {
    const [none, large] = [runDemoExperiment(0, 8, 3), runDemoExperiment(36, 8, 3)];
    for (const [i, day] of none.days.entries()) {
      const other = large.days[i]!;
      expect(other.arm).toBe(day.arm);
      if (day.changeMgdl === null) continue;
      const walked = day.arm === 'HABIT' && day.adherence === 'FOLLOWED';
      expect(day.changeMgdl - other.changeMgdl!).toBe(walked ? 36 : 0);
    }
  });

  it('keeps false "supported" results within what the page promises', () => {
    for (const blocks of DEMO_BLOCKS) {
      expect(tally[`0-${blocks}`].supported / DEMO_REPEATS).toBeLessThanOrEqual(ALPHA);
    }
  });

  it('never answers with four pairs, and answers more often with more', () => {
    for (const effect of DEMO_EFFECTS) {
      expect(tally[`${effect}-4`].inconclusive).toBe(DEMO_REPEATS);
    }
    for (const effect of [18, 36] as const) {
      expect(tally[`${effect}-12`].supported).toBeGreaterThan(tally[`${effect}-8`].supported);
    }
  });

  it('offers the effect the real plan is sized around', () => {
    expect(DEMO_EFFECTS).toContain(WORTHWHILE_DIFFERENCE_MGDL);
  });
});
