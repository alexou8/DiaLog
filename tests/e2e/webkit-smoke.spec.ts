import { readFileSync } from 'node:fs';
import { test, expect } from '@playwright/test';
import { SHARED_STATE } from './setup/auth-state';
import { uniqueGlucoseValue } from './unique';

/**
 * The few journeys that must work in Safari's engine, run only by the `webkit`
 * project (see playwright.config.ts). Everything else is covered in Chromium;
 * this exists to catch an engine difference, not to repeat the suite. It is
 * Playwright's WebKit build, which is close to Safari but is not Safari.
 */

test.describe('signed out', () => {
  test('the landing example and the demo respond to the keyboard', async ({ page }) => {
    await page.goto('/');
    const verdict = page.getByRole('main').getByRole('status');
    await expect(verdict).toContainText('Supported:');
    await page.getByRole('radio', { name: 'Strong' }).focus();
    await page.keyboard.press('ArrowLeft');
    await expect(page.getByRole('radio', { name: 'Modest' })).toBeChecked();
    await expect(verdict).toContainText('Inconclusive:');

    await page.getByRole('link', { name: 'Try the live demo, no account' }).press('Enter');
    await expect(page).toHaveURL('/demo');
    const scene = page.getByRole('region', { name: /^Run an experiment on/ });
    await scene.getByRole('button', { name: 'Run it again' }).press('Enter');
    await expect(scene.getByRole('status')).toContainText('Experiment 2 of 200.');
    const detail = scene.getByText('How DiaLog reached that');
    await detail.focus();
    await page.keyboard.press('Enter');
    await expect(scene.getByText(/^Across \d+ pairs of days/)).toBeVisible();

    const slider = page.getByRole('slider', { name: 'Days of history' });
    await slider.focus();
    await page.keyboard.press('End');
    await expect(slider).toHaveAttribute('aria-valuetext', '90 days of history');

    const imports = page.getByRole('region', { name: 'Import the same file twice' });
    await imports.getByRole('button', { name: 'Check this file' }).click();
    await expect(imports.getByText('Timestamp is missing.')).toBeVisible();
  });
});

test.describe('signed in', () => {
  // The session cookie is Secure, and WebKit, unlike Chromium, will not send one
  // to http://localhost. The suite has no TLS, so the flag is dropped from this
  // copy of the saved session. A deployment is always served over HTTPS.
  test.beforeEach(async ({ context }) => {
    const saved = JSON.parse(readFileSync(SHARED_STATE, 'utf8')) as {
      cookies: Parameters<typeof context.addCookies>[0];
    };
    await context.addCookies(saved.cookies.map((cookie) => ({ ...cookie, secure: false })));
  });

  test('add a reading with only the keyboard', async ({ page }) => {
    await page.goto('/app/glucose/new');
    const input = page.getByLabel(/Your reading/);
    await expect(input).toBeFocused();
    const label = (await page.getByText(/^Your reading \(/).textContent()) ?? '';
    const value = uniqueGlucoseValue(label);
    await page.keyboard.type(value);
    await page.keyboard.press('Enter');
    await expect(page).toHaveURL(/\/app\/glucose\?added=1/);
    await expect(page.getByText(value).filter({ visible: true }).first()).toBeVisible();
  });
});
