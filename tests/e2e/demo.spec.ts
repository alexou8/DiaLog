import { test, expect } from '@playwright/test';
import { assertNoSeriousViolations } from './axe';

/** Public, signed out, and the page must not depend on the database or a session. */
test.describe('public demo', () => {
  test('is the first call to action on the landing page', async ({ page }) => {
    await page.goto('/');
    await expect(page.getByRole('heading', { level: 1 })).toHaveText(
      'Does this habit work for me, and how sure can I be?',
    );
    // The example says it is invented, and it is the one the demo opens on.
    await expect(page.getByText('Example, from invented data')).toBeVisible();
    const verdict = 'Supported: your glucose rose less after dinner on walk days.';
    await expect(page.getByText(verdict)).toBeVisible();
    await page.getByRole('link', { name: 'Try the live demo, no account' }).click();
    await expect(page).toHaveURL('/demo');
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
    await expect(page.getByText('The data is synthetic.')).toBeVisible();
    await expect(page.getByRole('heading', { name: verdict })).toBeVisible();
  });

  test('the landing page shows all three answers, on the first screen of a phone', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/');
    const verdict = page.getByRole('main').getByRole('status');
    await expect(verdict).toContainText('Supported: your glucose rose less');
    await expect(verdict).toContainText('1.7 mmol/L lower');
    const box = (await verdict.boundingBox())!;
    expect(box.y + box.height).toBeLessThanOrEqual(844);

    await page.getByRole('radio', { name: 'Modest' }).check();
    await expect(verdict).toContainText('Inconclusive: your days varied too much');
    await expect(verdict).toContainText('Anywhere from 1.6 mmol/L lower to 0.1 mmol/L higher', {
      ignoreCase: true,
    });
    await page.keyboard.press('ArrowLeft');
    await expect(page.getByRole('radio', { name: 'No effect' })).toBeChecked();
    await expect(verdict).toContainText('Not supported: a drop of 1.0 mmol/L or more is unlikely');
    await assertNoSeriousViolations(page, '/ after switching the example');

    // The choice goes along to the demo.
    await page.getByRole('radio', { name: 'Modest' }).check();
    await page.getByRole('link', { name: 'Open this experiment in the demo' }).click();
    await expect(page).toHaveURL('/demo?walk=modest#experiment');
    const scene = page.getByRole('region', { name: /^Run an experiment on/ });
    await expect(scene.getByRole('radio', { name: '1.0 mmol/L smaller rise' })).toBeChecked();
    await expect(scene.getByRole('status')).toContainText('Inconclusive: your days varied');
    await expect(
      scene.getByText(/^In 200 repeats: supported \d+, inconclusive \d+, not supported \d+\.$/),
    ).toBeVisible();

    // An address nobody made keeps the usual opening.
    await page.goto('/demo?walk=enormous');
    await expect(scene.getByRole('radio', { name: '2.0 mmol/L smaller rise' })).toBeChecked();
  });

  test('the demo controls are on the first screen of a phone', async ({ page }) => {
    // The app uses the device's own font, and CI's is wider than a phone's, so
    // this allows the whole screen and not only what the browser's bars leave.
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/demo');
    const controls = page.getByRole('group', { name: 'What a walk after dinner really does' });
    // Polled, because hydration replaces the prerendered controls.
    await expect
      .poll(async () => {
        const box = await controls.boundingBox();
        return box ? box.y + box.height : Infinity;
      })
      .toBeLessThanOrEqual(844);
  });

  test('an experiment comes out supported or inconclusive, and says why', async ({ page }) => {
    await page.goto('/demo');
    const scene = page.getByRole('region', {
      name: /^Run an experiment on \d+ invented evenings$/,
    });
    const verdict = scene.getByRole('status');
    await expect(verdict).toContainText('Supported: your glucose rose less');
    await expect(verdict).toContainText('1.7 mmol/L lower');
    await scene.getByText('How DiaLog reached that').click();
    await expect(scene.getByText(/^Across 7 pairs of days/)).toBeVisible();
    await expect(scene.getByRole('img', { name: /pair by pair/ })).toBeVisible();

    // Same evenings, a smaller effect: now the days cannot settle it.
    await scene.getByRole('radio', { name: '1.0 mmol/L smaller rise' }).check();
    await expect(verdict).toContainText('Inconclusive: your days varied too much');

    // By keyboard, down to a plan that is too small whatever happens.
    await scene.getByRole('radio', { name: '8', exact: true }).focus();
    await page.keyboard.press('ArrowLeft');
    await expect(verdict).toContainText('Inconclusive: too few complete pairs');
    await expect(scene.getByText(/Four pairs can never settle it/)).toBeVisible();
    await scene.getByRole('button', { name: 'Run it again' }).click();
    // Announced even though the verdict is the same as before.
    await expect(verdict).toContainText('Experiment 2 of 200.');
    await assertNoSeriousViolations(page, '/demo after running experiments');
  });

  test('moving the control changes grades and explains them', async ({ page }) => {
    await page.goto('/demo');
    const evening = page.getByRole('listitem').filter({ hasText: 'Do evenings with a walk' });

    await page.getByRole('button', { name: '3 days', exact: true }).click();
    await expect(evening.getByText('Not enough data yet', { exact: true })).toBeVisible();
    await expect(evening.getByText('DiaLog makes no statement.')).toBeVisible();

    await page.getByRole('button', { name: '60 days', exact: true }).click();
    await expect(evening.getByText('Emerging pattern', { exact: true })).toBeVisible();
    await expect(evening.getByText('was “Not enough data yet” at 3 days')).toBeVisible();
    await expect(evening.getByText(/reaches the 20 needed/)).toBeVisible();
  });

  test('the slider works from the keyboard and announces the result', async ({ page }) => {
    await page.goto('/demo');
    const slider = page.getByRole('slider', { name: 'Days of history' });
    await slider.focus();
    await page.keyboard.press('End');
    await expect(slider).toHaveAttribute('aria-valuetext', '90 days of history');
    // The page has one live region per demo, so pick this one by its words.
    await expect(page.getByRole('status').filter({ hasText: '90 days of history' })).toHaveCount(1);
    await page.keyboard.press('Home');
    await expect(slider).toHaveAttribute('aria-valuetext', '1 day of history');
  });

  test('importing the same file twice adds nothing the second time', async ({ page }) => {
    await page.goto('/demo');
    const section = page.getByRole('region', { name: 'Import the same file twice' });
    await section.getByRole('button', { name: 'Check this file' }).click();
    await expect(section.getByText('Timestamp is missing.')).toBeVisible();
    await section.getByRole('button', { name: 'Add 9 records' }).click();
    await section.getByRole('button', { name: 'Import the same file again' }).click();
    await expect(section.getByRole('status')).toContainText('0 to add');
    await expect(section.getByText('Already imported')).toHaveCount(10);
    await assertNoSeriousViolations(page, '/demo after both imports');
  });

  test('sends nothing: no request leaves after the page has loaded', async ({ page }) => {
    await page.goto('/demo');
    await page.waitForLoadState('networkidle');
    const writes: string[] = [];
    page.on('request', (request) => {
      if (request.method() !== 'GET') writes.push(request.url());
    });
    await page.getByRole('button', { name: '30 days', exact: true }).click();
    await page.getByRole('button', { name: 'Next grade change' }).click();
    await page.getByRole('button', { name: 'Check this file' }).click();
    await expect(page.getByText('Timestamp is missing.')).toBeVisible();
    expect(writes).toEqual([]);
  });

  for (const colorScheme of ['light', 'dark'] as const) {
    test(`fits a phone and passes axe in the ${colorScheme} theme`, async ({ page }) => {
      await page.emulateMedia({ colorScheme });
      await page.setViewportSize({ width: 390, height: 844 });
      await page.goto('/demo');
      await page.waitForLoadState('networkidle');
      const width = await page.evaluate(() => document.documentElement.scrollWidth);
      expect(width).toBeLessThanOrEqual(390);
      await assertNoSeriousViolations(page, `/demo (${colorScheme}, 390px)`);
    });
  }
});
