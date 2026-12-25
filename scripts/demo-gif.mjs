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
        viewport: { width: 1000, height: 640 },
        reducedMotion: 'reduce',
        colorScheme: 'light',
      });
      const frame = async (seconds) => {
        const file = path.join(frames, `${String(timeline.length).padStart(4, '0')}.png`);
        await page.screenshot({ path: file });
        timeline.push({ file, seconds });
      };

      await page.goto(`${base}/demo`, { waitUntil: 'networkidle' });
      const slider = page.getByRole('slider', { name: 'Days of history' });
      await page.getByRole('button', { name: '3 days', exact: true }).click();
      // Settle the sticky control at the top with the first two questions below.
      await page.evaluate(() => {
        const top = document.querySelector('input[type=range]').parentElement;
        window.scrollTo(0, top.getBoundingClientRect().top + window.scrollY);
      });
      await frame(2);

      // Every step moves the real control, and so is a real run
      // of the engine. The stops are read off the page, not written here.
      const grades = () =>
        page.locator('main li [data-slot=badge]').evaluateAll((all) =>
          all
            .slice(0, 2)
            .map((badge) => badge.textContent)
            .join('|'),
        );
      let before = await grades();
      for (let day = 4; day <= 60; day++) {
        await slider.fill(String(day));
        const now = await grades();
        if (now !== before) await frame(1.9);
        else if (day % 2 === 0) await frame(0.07);
        before = now;
      }
      await frame(2.6);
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
