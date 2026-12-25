/**
 * The statistics of personal experiments, checked two ways: exactly, by walking
 * every order a design could draw, and by simulation with fixed seeds through
 * the same functions the app calls (draw the order, analyse, judge).
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  analyzeExperiment,
  blockDifferences,
  invertRandomizationTest,
  randomizationTest,
  type CompleteBlock,
  type DayResult,
} from '@/lib/experiments/analysis';
import {
  ALPHA,
  BLOCK_OPTIONS,
  buildSchedule,
  canAnswer,
  drawOrders,
  MIN_BLOCKS_TO_ANSWER,
  requiredBlocks,
  smallestPValue,
  WORTHWHILE_DIFFERENCE_MGDL,
} from '@/lib/experiments/design';
import { MEAL_EPISODE_RULES } from '@/lib/analytics/meal-episodes';
import { mulberry32 } from '@/lib/analytics/ml/cluster';

const plan = (blocks: number) => ({
  blocks,
  requiredBlocks: requiredBlocks(blocks),
  alpha: ALPHA,
  worthwhileDifferenceMgdl: WORTHWHILE_DIFFERENCE_MGDL,
});

/** Blocks with the given habit-minus-usual differences. */
const withDifferences = (differences: number[]): CompleteBlock[] =>
  differences.map((d, blockIndex) => ({
    blockIndex,
    first: blockIndex % 2 === 0 ? 40 + d : 40,
    second: blockIndex % 2 === 0 ? 40 : 40 + d,
    habitFirst: blockIndex % 2 === 0,
  }));

/**
 * One synthetic person. Deliberately unlike a textbook: skewed noise with
 * occasional large spikes, a slow drift, and a lasting effect of a bad day.
 */
function simulate(seed: number, blocks: number, effectMgdl: number): DayResult[] {
  const rng = mulberry32(seed * 7919 + 13);
  const start = 30 + 20 * rng();
  const drift = (rng() - 0.5) * 2;
  let carry = 0;
  return buildSchedule(seed, blocks, '2026-03-01').map((day, i) => {
    const spike = rng() < 0.08 ? 60 * rng() : 0;
    const noise = -14 * Math.log(1 - rng()) - 14 + spike;
    carry = 0.3 * carry + noise;
    return {
      ...day,
      adherence: 'FOLLOWED',
      status: 'usable',
      changeMgdl: start + drift * i + carry + (day.arm === 'HABIT' ? effectMgdl : 0),
    };
  });
}

function rate(runs: number, test: (seed: number) => boolean): number {
  let hits = 0;
  for (let seed = 1; seed <= runs; seed++) if (test(seed)) hits += 1;
  return hits / runs;
}

describe('randomization test', () => {
  it('cannot go below 2/2^k, and reaches it when every block agrees', () => {
    for (const k of [1, 2, 3, 4, 5, 6, 8, 10, 12]) {
      const same = withDifferences(Array.from({ length: k }, (_, i) => -30 - i));
      expect(randomizationTest(same)!.pValue).toBe(smallestPValue(k));
    }
    expect(MIN_BLOCKS_TO_ANSWER).toBe(6);
    expect(canAnswer(5)).toBe(false);
    expect(smallestPValue(5)).toBe(0.0625);
  });

  it('matches a hand-worked case', () => {
    // Differences -3, -2, +1: mean -4/3. Of the 8 sign patterns, |sum| >= 4
    // for ---(6), --+(4) and their mirrors: 4 of 8.
    const result = randomizationTest(withDifferences([-3, -2, 1]))!;
    expect(result).toMatchObject({ assignments: 8, asExtreme: 4, pValue: 0.5 });
    expect(result.statistic).toBeCloseTo(-4 / 3, 10);
  });

  it('counts ties as ties', () => {
    // 0.1 + 0.2 style sums must not drop a tied order out of the count.
    const p = randomizationTest(withDifferences([0.1, 0.2, 0.3, -0.1, -0.2, -0.3]))!.pValue;
    expect(p).toBe(1);
    expect(randomizationTest(withDifferences([0, 0, 0, 0]))!.pValue).toBe(1);
  });

  it('is exact: over every order the design could draw, it rejects at most alpha of the time', () => {
    const rng = mulberry32(3);
    for (const m of [6, 7, 8, 9]) {
      for (let person = 0; person < 5; person++) {
        // Fixed days, whatever the labels: the null hypothesis itself.
        const days = Array.from({ length: m }, () => [100 * rng() ** 3, 100 * rng()] as const);
        let rejected = 0;
        for (let order = 0; order < 2 ** m; order++) {
          const blocks = days.map(([first, second], i) => ({
            blockIndex: i,
            first,
            second,
            habitFirst: ((order >> i) & 1) === 1,
          }));
          if (randomizationTest(blocks)!.pValue <= ALPHA) rejected += 1;
        }
        const share = rejected / 2 ** m;
        expect(share).toBeLessThanOrEqual(ALPHA);
        // Not vacuous: it rejects as often as this many orders allows.
        expect(share).toBe((2 * Math.floor((ALPHA / 2) * 2 ** m)) / 2 ** m);
      }
    }
  });
});

describe('interval from inverting the test', () => {
  it('contains exactly the shifts the test does not reject', () => {
    const rng = mulberry32(11);
    for (const m of [6, 8, 10]) {
      const blocks = withDifferences(Array.from({ length: m }, () => -20 + 60 * (rng() - 0.5)));
      const { low, high } = invertRandomizationTest(blockDifferences(blocks), ALPHA)!;
      const rejected = (shift: number) => randomizationTest(blocks, shift)!.pValue <= ALPHA;
      expect(rejected(low - 0.01)).toBe(true);
      expect(rejected(low + 0.01)).toBe(false);
      expect(rejected(high - 0.01)).toBe(false);
      expect(rejected(high + 0.01)).toBe(true);
      for (let shift = -70; shift <= 30; shift += 3.7) {
        expect(rejected(shift)).toBe(shift < low || shift > high);
      }
    }
  });

  it('has no finite interval when the design is too small to reject anything', () => {
    expect(invertRandomizationTest([-30, -31, -32, -33, -34], ALPHA)).toBeNull();
    expect(invertRandomizationTest([], ALPHA)).toBeNull();
  });
});

describe('the written method', () => {
  it('docs/EXPERIMENTS.md quotes the measurement rules the code uses', () => {
    const doc = readFileSync(join(process.cwd(), 'docs', 'EXPERIMENTS.md'), 'utf8').replace(
      /\s+/g,
      ' ',
    );
    const rules = MEAL_EPISODE_RULES;
    expect(doc).toContain(
      `${rules.outcomeStartMin} to ${rules.outcomeEndMin} minutes after eating, in ${rules.binMin}-minute bins`,
    );
    expect(doc).toContain(`in the ${rules.baselineMaxAgeMin} minutes before eating`);
    expect(doc).toContain(`another meal or snack in the ${rules.minGapBeforeMin} minutes before`);
  });
});

describe('simulated experiments', () => {
  const RUNS = 3000;
  /** Three standard errors of a simulated 5% rate. */
  const MONTE_CARLO = 3 * Math.sqrt((ALPHA * (1 - ALPHA)) / RUNS);
  const analyse = (seed: number, blocks: number, effect: number) =>
    analyzeExperiment(simulate(seed, blocks, effect), plan(blocks), { endedEarly: false });

  it('false positives stay at or below alpha when the habit does nothing', () => {
    for (const blocks of [6, 8, 10]) {
      expect(rate(RUNS, (s) => analyse(s, blocks, 0).pValue! <= ALPHA)).toBeLessThanOrEqual(
        ALPHA + MONTE_CARLO,
      );
      // "Supported" needs the drop to be in the right direction, so half that.
      expect(rate(RUNS, (s) => analyse(s, blocks, 0).verdict === 'supported')).toBeLessThanOrEqual(
        ALPHA / 2 + MONTE_CARLO,
      );
    }
  }, 60_000);

  it('never answers with fewer blocks than can', () => {
    expect(rate(300, (s) => analyse(s, 4, -200).verdict !== 'inconclusive')).toBe(0);
  });

  it('power rises with the size of the effect', () => {
    const power = [0, -10, -20, -40].map((effect) =>
      rate(1000, (s) => analyse(s, 8, effect).verdict === 'supported'),
    );
    for (let i = 1; i < power.length; i++) expect(power[i]!).toBeGreaterThan(power[i - 1]!);
    expect(power[3]!).toBeGreaterThan(0.8);
  }, 60_000);

  it('power rises with the number of blocks', () => {
    const power = [6, 8, 10, 12].map((blocks) =>
      rate(600, (s) => analyse(s, blocks, -20).verdict === 'supported'),
    );
    for (let i = 1; i < power.length; i++) expect(power[i]!).toBeGreaterThan(power[i - 1]!);
  }, 60_000);

  it('the interval contains the true effect at least 95% of the time', () => {
    const coverage = rate(RUNS, (s) => {
      const { low, high } = analyse(s, 8, -25).interval!;
      return low <= -25 && -25 <= high;
    });
    expect(coverage).toBeGreaterThanOrEqual(1 - ALPHA - MONTE_CARLO);
  }, 60_000);

  it('docs/EXPERIMENTS.md quotes the rates this simulation gives', () => {
    const doc = readFileSync(join(process.cwd(), 'docs', 'EXPERIMENTS.md'), 'utf8');
    const rows = [...doc.matchAll(/^\| (6|8|10|12) +((?:\| \d+% +){5})\|\r?$/gm)];
    expect(rows).toHaveLength(4);
    for (const [, blocks, cells] of rows) {
      const quoted = [...cells!.matchAll(/(\d+)%/g)].map((m) => Number(m[1]) / 100);
      [0, -10, -18, -30, -40].forEach((effect, i) => {
        const actual = rate(800, (s) => analyse(s, Number(blocks), effect).verdict === 'supported');
        expect(
          Math.abs(actual - quoted[i]!),
          `${blocks} pairs, ${effect} mg/dL: simulated ${actual}, documented ${quoted[i]}`,
        ).toBeLessThan(0.05);
      });
    }
  }, 60_000);

  it('stays valid when days go missing for reasons unrelated to the assignment', () => {
    const missing = (seed: number) => {
      const rng = mulberry32(seed + 5);
      return simulate(seed, 12, 0).map((d) =>
        rng() < 0.12 ? { ...d, changeMgdl: null, status: 'no-meal' as const } : d,
      );
    };
    expect(
      rate(1500, (s) => {
        const result = analyzeExperiment(missing(s), plan(12), { endedEarly: false });
        return result.reason !== 'too-few-blocks' && result.pValue! <= ALPHA;
      }),
    ).toBeLessThanOrEqual(ALPHA + MONTE_CARLO);
  }, 60_000);
});

describe('the draw', () => {
  it('gives one habit and one usual day per block, on consecutive dates', () => {
    const days = buildSchedule(42, 8, '2026-02-25');
    expect(days).toHaveLength(16);
    expect(days[0]!.dayKey).toBe('2026-02-25');
    expect(days[4]!.dayKey).toBe('2026-03-01');
    expect(days[15]!.dayKey).toBe('2026-03-12');
    for (let b = 0; b < 8; b++) {
      expect(
        days
          .filter((d) => d.blockIndex === b)
          .map((d) => d.arm)
          .sort(),
      ).toEqual(['HABIT', 'USUAL']);
    }
  });

  it('is reproducible from its seed, and is a fair coin across seeds', () => {
    expect(drawOrders(7, 12)).toEqual(drawOrders(7, 12));
    // Every one of the 64 orders of six blocks, about equally often. Chi-square
    // with 63 degrees of freedom has mean 63 and standard deviation 11.2.
    const counts = new Array<number>(64).fill(0);
    const seeds = 32_000;
    const rng = mulberry32(99);
    for (let i = 0; i < seeds; i++) {
      const orders = drawOrders(Math.floor(rng() * 2 ** 31), 6);
      counts[orders.reduce((n, habitFirst, b) => n + (habitFirst ? 1 << b : 0), 0)]! += 1;
    }
    const expected = seeds / 64;
    const chi = counts.reduce((sum, n) => sum + (n - expected) ** 2 / expected, 0);
    expect(chi).toBeLessThan(63 + 4 * 11.2);
  });

  it('requires a minimum that could reach a conclusion, for every size offered', () => {
    expect(BLOCK_OPTIONS.map(requiredBlocks)).toEqual([6, 6, 6, 7, 8]);
    expect(BLOCK_OPTIONS.filter((k) => !canAnswer(k))).toEqual([4]);
  });
});
