/**
 * Regenerates every image in docs/screenshots: `npm run build`, then
 * `npm run screenshots`.
 *
 * Needs a migrated database holding the demo account (`npm run db:seed`); it
 * signs in as that account and changes nothing in it except the assistant
 * question it asks. Seed first for a fresh capture: dates on screen are
 * relative to the day the account was seeded.
 */
import { chromium, devices } from '@playwright/test';
import { mkdirSync } from 'node:fs';
import { withApp } from './capture-lib.mjs';

const OUT = 'docs/screenshots';
const DEMO = { email: 'demo@dialog.health', password: 'demo-account-2026' };

async function signIn(page, base) {
  await page.goto(`${base}/sign-in`, { waitUntil: 'networkidle' });
  await page.getByLabel('Email address').fill(DEMO.email);
  await page.getByLabel('Password').fill(DEMO.password);
  await page.getByRole('button', { name: 'Sign in' }).click();
  await page.waitForURL(`${base}/app**`);
}

mkdirSync(OUT, { recursive: true });

await withApp(async (base) => {
  const browser = await chromium.launch();
  try {
    const shot = async (page, path, name, { full = true } = {}) => {
      await page.goto(`${base}${path}`, { waitUntil: 'networkidle' });
      await page.screenshot({ path: `${OUT}/${name}.png`, fullPage: full });
      console.log('captured', name);
    };

    // --- Desktop. Reduced motion, so no capture lands mid-transition.
    const desktop = await browser.newContext({
      viewport: { width: 1280, height: 900 },
      deviceScaleFactor: 1.5,
      reducedMotion: 'reduce',
      colorScheme: 'light',
    });
    const page = await desktop.newPage();

    await shot(page, '/', 'landing');
    await page.goto(`${base}/demo`, { waitUntil: 'networkidle' });
    await page.evaluate(() => {
      const top = document.getElementById('experiment').getBoundingClientRect().top;
      window.scrollTo(0, top + window.scrollY - 24);
    });
    await page.screenshot({ path: `${OUT}/demo.png` });
    console.log('captured demo');

    await signIn(page, base);
    for (const [path, name] of [
      ['/app', 'dashboard'],
      ['/app/glucose', 'glucose'],
      ['/app/insights', 'insights'],
      ['/app/import', 'import'],
      ['/app/reports', 'reports'],
      ['/app/settings', 'settings'],
      ['/app/glucose/new', 'add-reading'],
      ['/app/history', 'history'],
    ]) {
      // The glucose log is every reading; one screen of it is enough.
      await shot(page, path, name, { full: path !== '/app/glucose' });
    }

    // The demo account's finished experiment.
    await page.goto(`${base}/app/experiments`, { waitUntil: 'networkidle' });
    const result = await page.locator('main a[href$="/result"]').first().getAttribute('href');
    await shot(page, result, 'experiment-result', { full: false });
    await shot(page, '/app/experiments/new', 'experiment-new');

    // A real question, so the picture shows a real (local-engine) answer.
    await page.goto(`${base}/app/assistant`, { waitUntil: 'networkidle' });
    await page.getByLabel('Your question').fill('Does walking after dinner seem to help me?');
    await page.getByRole('button', { name: 'Ask', exact: true }).click();
    await page.getByText(/Answer produced by:/).waitFor({ state: 'attached' });
    await page.screenshot({ path: `${OUT}/assistant.png`, fullPage: true });
    console.log('captured assistant');

    // --- Dark theme
    await page.emulateMedia({ colorScheme: 'dark' });
    await page.evaluate(() => localStorage.setItem('dialog-theme', 'dark'));
    await shot(page, '/app', 'dashboard-dark');

    // --- Phone. Same session, so the sign-in rate limit is not spent twice.
    const mobile = await browser.newContext({
      ...devices['iPhone 13'],
      deviceScaleFactor: 2,
      reducedMotion: 'reduce',
      storageState: { ...(await desktop.storageState()), origins: [] },
    });
    const phone = await mobile.newPage();
    for (const [path, name] of [
      ['/demo', 'mobile-demo'],
      ['/app', 'mobile-dashboard'],
      ['/app/insights', 'mobile-insights'],
      ['/app/glucose', 'mobile-glucose'],
      ['/app/glucose/new', 'mobile-add-reading'],
    ]) {
      await shot(phone, path, name, { full: false });
    }
  } finally {
    await browser.close();
  }
});
