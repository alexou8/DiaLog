import { describe, expect, it } from 'vitest';
import { mulberry32 } from '@/lib/domain/random';

describe('mulberry32', () => {
  it('is deterministic for a fixed seed', () => {
    const [a, b] = [mulberry32(7), mulberry32(7)];
    expect([a(), a(), a()]).toEqual([b(), b(), b()]);
  });

  // Recorded before the function moved here. A stored experiment plan is only
  // reproducible from its seed while these stay the same.
  it.each([
    [0, [0.26642920868471265, 0.0003297457005828619, 0.2232720274478197]],
    [42, [0.6011037519201636, 0.44829055899754167, 0.8524657934904099]],
    [20260901, [0.723907511215657, 0.941750347148627, 0.5006567344535142]],
    [0xffffffff, [0.8964226141106337, 0.189478256739676, 0.7156526781618595]],
  ])('keeps its sequence for seed %i', (seed, expected) => {
    const next = mulberry32(seed);
    expect(expected.map(() => next())).toEqual(expected);
  });
});
