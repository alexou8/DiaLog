/**
 * Records docs/demo.gif from the real /demo page: `npm run build`, then
 * `npm run demo:gif`. Needs ffmpeg on PATH. No database.
 *
 * Frames are screenshots rather than Playwright's video, which is a lossy
 * low-bitrate stream that blurs small text before the GIF palette ever sees it.
 */
import { chromium } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { withApp } from './capture-lib.mjs';

const OUT = 'docs/demo.gif';
const frames = mkdtempSync(path.join(os.tmpdir(), 'dialog-gif-'));
const timeline = [];

try {
  await withApp(async (base) => {
    const browser = await chromium.launch();
    try {
      const page = await browser.newPage({
        viewport: { width: 1000, height: 760 },
        reducedMotion: 'reduce',
        colorScheme: 'light',
      });
      const frame = async (seconds) => {
        const file = path.join(frames, `${String(timeline.length).padStart(4, '0')}.png`);
        await page.screenshot({ path: file });
        timeline.push({ file, seconds });
      };

      await page.goto(`${base}/demo`, { waitUntil: 'networkidle' });
      const section = page.getByRole('region', { name: /Run an experiment/ });
      const headline = section.getByRole('status');
      // The settings at the top of the frame, the verdict and charts below.
      await section
        .locator('fieldset')
        .first()
        .evaluate((fieldset) => {
          const top = fieldset.parentElement.getBoundingClientRect().top;
          window.scrollTo(0, top + window.scrollY - 16);
        });
      await frame(3.2);

      // Each step clicks the real control, and so is a real run of the draw and
      // the analysis. Verdicts are printed so a change in the story is noticed.
      const steps = [
        ['What a walk after dinner really does', '1.0 mmol/L smaller rise', 3.6],
        ['Pairs of days', '12', 3.2],
        ['What a walk after dinner really does', 'Nothing at all', 3.6],
      ];
      console.log(await headline.textContent());
      for (const [legend, option, seconds] of steps) {
        await section
          .getByRole('group', { name: legend })
          .getByRole('radio', { name: option, exact: true })
          .check();
        console.log(`${option}: ${await headline.textContent()}`);
        await frame(seconds);
      }
    } finally {
      await browser.close();
    }
  });

  const list = path.join(frames, 'frames.txt');
  const total = timeline.reduce((sum, f) => sum + f.seconds, 0);
  const quoted = (file) => `file '${file.replaceAll('\\', '/')}'`;
  writeFileSync(
    list,
    [
      ...timeline.flatMap(({ file, seconds }) => [quoted(file), `duration ${seconds}`]),
      quoted(timeline.at(-1).file),
    ].join('\n'),
  );
  execFileSync(
    'ffmpeg',
    [
      ...['-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', list],
      '-vf',
      'fps=15,split[a][b];[a]palettegen=max_colors=96:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle',
      // The last frame is listed twice, or ffmpeg ignores its duration; the cut
      // stops it from also playing twice.
      ...['-t', String(total), '-loop', '0', OUT],
    ],
    { stdio: 'inherit' },
  );
  console.log(`wrote ${OUT}: ${timeline.length} frames, ${total.toFixed(1)} s`);
} finally {
  rmSync(frames, { recursive: true, force: true });
}
