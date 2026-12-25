import { test, expect, type Page } from '@playwright/test';
import { assertNoSeriousViolations } from './axe';
import { APP_PAGES, PUBLIC_PAGES } from './axe-routes';
import { DEMO_STATE } from './setup/auth-state';

/** Exactly one h1, and no heading level is skipped going down the page. */
async function assertHeadingStructure(page: Page, label: string) {
  const levels = await page.evaluate(() =>
    Array.from(document.querySelectorAll('h1, h2, h3, h4, h5, h6')).map((el) =>
      Number(el.tagName[1]),
    ),
  );

  const h1Count = levels.filter((l) => l === 1).length;
  expect(
    h1Count,
    `${label}: expected exactly one <h1>, found ${h1Count} (levels: ${levels.join(',')})`,
  ).toBe(1);

  for (let i = 1; i < levels.length; i++) {
    const prev = levels[i - 1]!;
    const cur = levels[i]!;
    expect(
      cur - prev,
      `${label}: heading level skipped going from h${prev} to h${cur} (full sequence: ${levels.join(',')})`,
    ).toBeLessThanOrEqual(1);
  }
}

async function assertHtmlLang(page: Page, label: string) {
  const lang = await page.evaluate(() => document.documentElement.getAttribute('lang'));
  expect(lang, `${label}: <html lang> should be set`).toBeTruthy();
}

/** The skip link is off-screen until focused, and moves focus into <main>. */
async function assertSkipLink(page: Page, label: string) {
  const skipLink = page.locator('.dl-skip-link');

  // The skip link must be the first focusable element in the document, so a
  // keyboard user starting from the very top of the page reaches it on the
  // first Tab. Checked via DOM order rather than a literal simulated Tab
  // press: some pages (e.g. the glucose entry form) legitimately autoFocus a
  // field on load, and per the HTML focus-navigation spec that field — not
  // the top of the document — becomes the "sequential focus navigation
  // starting point" for Tab from then on, which would make a literal Tab
  // press an unreliable way to test DOM order specifically.
  const firstFocusableIsSkipLink = await page.evaluate(() => {
    const candidates = Array.from(
      document.querySelectorAll<HTMLElement>(
        'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]',
      ),
    ).filter((el) => el.tabIndex !== -1);
    return candidates[0]?.classList.contains('dl-skip-link') ?? false;
  });
  expect(
    firstFocusableIsSkipLink,
    `${label}: the skip link should be the first focusable element in the document`,
  ).toBe(true);

  // Focus it directly (equivalent to what Shift+Tab from anywhere past it, or
  // Tab from a page with nothing pre-focused, would do) and confirm it comes
  // on-screen while focused.
  await skipLink.focus();
  await expect(skipLink, `${label}: the skip link should be focusable`).toBeFocused();

  const box = await skipLink.boundingBox();
  expect(box, `${label}: focused skip link should have a visible position`).not.toBeNull();
  expect(
    box!.x,
    `${label}: focused skip link should be on-screen (not offset off-canvas)`,
  ).toBeGreaterThanOrEqual(0);

  await page.keyboard.press('Enter');
  const isMainFocused = await page.evaluate(() => document.activeElement?.id === 'main');
  const mainContainsFocus = await page.evaluate(() => {
    const main = document.getElementById('main');
    return !!main && !!document.activeElement && main.contains(document.activeElement);
  });
  expect(
    isMainFocused || mainContainsFocus,
    `${label}: activating the skip link should move focus to or inside <main>`,
  ).toBe(true);
}

test.describe('accessibility: public pages', () => {
  for (const url of PUBLIC_PAGES) {
    test(`axe + structure: ${url}`, async ({ page }) => {
      await page.goto(url);
      // Layout must have settled (fonts/styles applied) before measuring
      // target sizes, otherwise axe's target-size check can sample an interim,
      // unstyled layout under CPU contention and report false positives.
      await page.waitForLoadState('networkidle');
      await assertNoSeriousViolations(page, url);
      await assertHeadingStructure(page, url);
      await assertHtmlLang(page, url);
      await assertSkipLink(page, url);
    });
  }
});

test.describe('accessibility: authenticated app pages', () => {
  test.use({ storageState: DEMO_STATE });

  for (const url of APP_PAGES) {
    test(`axe + structure: ${url}`, async ({ page }) => {
      await page.goto(url);
      // Layout must have settled (fonts/styles applied) before measuring
      // target sizes, otherwise axe's target-size check can sample an interim,
      // unstyled layout under CPU contention and report false positives.
      await page.waitForLoadState('networkidle');
      await assertNoSeriousViolations(page, url);
      await assertHeadingStructure(page, url);
      await assertHtmlLang(page, url);
      await assertSkipLink(page, url);
    });
  }
});
