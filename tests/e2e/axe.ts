import { expect, type Page } from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';

const SERIOUS_IMPACTS = new Set(['serious', 'critical']);

async function runAxe(page: Page) {
  // @axe-core/playwright's type declarations pin a `playwright-core` Page
  // type that structurally diverges from the one re-exported by
  // `@playwright/test` in this workspace, even though they are the same
  // object at runtime. The cast bridges the two types without using `any`.
  return new AxeBuilder({
    page: page as unknown as ConstructorParameters<typeof AxeBuilder>[0]['page'],
  })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa'])
    .analyze();
}

export async function assertNoSeriousViolations(page: Page, label: string) {
  const results = await runAxe(page);
  const serious = results.violations.filter((v) => SERIOUS_IMPACTS.has(v.impact ?? ''));
  const minor = results.violations.filter((v) => !SERIOUS_IMPACTS.has(v.impact ?? ''));

  if (minor.length > 0) {
    // Reported, not failed: moderate/minor findings are worth knowing about
    // but should not block the suite.
    console.log(
      `[axe] ${label}: ${minor.length} moderate/minor finding(s): ` +
        minor.map((v) => `${v.id} (${v.impact})`).join(', '),
    );
  }

  expect(
    serious,
    `${label}: serious/critical axe violations found:\n${serious
      .map(
        (v) =>
          `- ${v.id} (${v.impact}): ${v.help}\n  ${v.nodes.map((n) => n.target.join(' ')).join('; ')}`,
      )
      .join('\n')}`,
  ).toEqual([]);
}
