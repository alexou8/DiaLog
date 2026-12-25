/**
 * Personal experiments, start to finish: planning one, living through a day of
 * it, and reading the result.
 *
 * An experiment takes days, so the running and finished ones are created with
 * a start date in the past, through the app's own service rather than by hand.
 * Everything after that is the browser against the real app. Accounts are made
 * in the database (sign-up is rate limited; see setup/security-accounts.ts).
 */
import { PrismaClient } from '@prisma/client';
import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import { findUnsafeLanguage } from '@/lib/ai/guardrails';
import { dayKeyInZone, zonedDateToUtc } from '@/lib/domain/time';
import { addDays, daySettledAt } from '@/lib/experiments/design';
import { createExperiment } from '@/lib/services/experiment-service';
import { APP_URL } from './ports';
import { provisionSecurityAccount } from './setup/security-accounts';

const TIMEZONE = 'America/Toronto';
const SEED = 11;
const prisma = new PrismaClient();
const emails: string[] = [];

async function account(label: string) {
  const { email, statePath } = await provisionSecurityAccount(
    prisma,
    `experiments-${label}`,
    APP_URL,
  );
  emails.push(email);
  const user = await prisma.user.update({
    where: { email },
    data: { profile: { update: { timezone: TIMEZONE } } },
    select: { id: true },
  });
  return { userId: user.id, statePath };
}

/**
 * Fix a plan at noon `ago` calendar days ago and log dinners so walk days rise
 * by 20 and usual days by 60. Local dates, not `ago` times 24 hours: around
 * midnight and on the days the clocks change those are different days.
 */
async function startedDaysAgo(userId: string, ago: number, blocks: 6 | 8) {
  const today = dayKeyInZone(new Date(), TIMEZONE);
  const created = await createExperiment(
    userId,
    { habitId: 'walk-after-dinner', blocks, timezone: TIMEZONE },
    zonedDateToUtc(`${addDays(today, -ago)}T12:00:00`, TIMEZONE),
    SEED,
  );
  if (!created.ok) throw new Error('An experiment is already running.');
  const days = await prisma.experimentDay.findMany({
    where: { experimentId: created.id, dayKey: { lt: today } },
    orderBy: { dayKey: 'asc' },
  });
  for (const [i, day] of days.entries()) {
    const dinner = zonedDateToUtc(`${day.dayKey}T18:30:00`, TIMEZONE);
    const minutes = (n: number) => new Date(dinner.getTime() + n * 60_000);
    // A little scatter, so the pairs are not copies of one another.
    const rise = (day.arm === 'HABIT' ? 20 : 60) + (i % 3) * 4;
    await prisma.meal.create({
      data: {
        userId,
        takenAt: dinner,
        mealType: 'DINNER',
        description: 'Dinner',
        source: 'MANUAL',
        dedupeKey: `exp-meal-${userId}-${day.dayKey}`,
      },
    });
    await prisma.glucoseReading.createMany({
      data: [
        { at: minutes(-10), value: 110 },
        { at: minutes(100), value: 110 + rise },
      ].map(({ at, value }) => ({
        userId,
        takenAt: at,
        valueMgdl: value,
        source: 'MANUAL' as const,
        dedupeKey: `exp-glucose-${userId}-${at.getTime()}`,
      })),
    });
  }
  // Until three hours after midnight, yesterday is still being measured.
  const settled = days.filter((day) => daySettledAt(day.dayKey, TIMEZONE) <= new Date());
  return { id: created.id, settled: settled.length };
}

/** No serious axe finding, one h1, no sideways scroll, and wording the safety filter accepts. */
async function checkPage(page: Page, label: string) {
  const results = await new AxeBuilder({
    page: page as unknown as ConstructorParameters<typeof AxeBuilder>[0]['page'],
  })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa'])
    .analyze();
  expect(
    results.violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target).join('; ')}`),
    label,
  ).toEqual([]);
  await expect(page.locator('h1'), label).toHaveCount(1);
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - window.innerWidth,
  );
  expect(overflow, `${label}: horizontal overflow`).toBeLessThanOrEqual(0);
  // Line by line: the filter folds line breaks, and a button followed by the
  // next section's heading is not a sentence anyone wrote.
  const lines = (await page.locator('main').innerText()).split('\n');
  expect(
    lines.filter((line) => findUnsafeLanguage(line).length > 0),
    label,
  ).toEqual([]);
}

test.afterAll(async () => {
  await prisma.user.deleteMany({ where: { email: { in: emails } } });
  await prisma.$disconnect();
});

test('plan an experiment, end it early, and delete it', async ({ browser }) => {
  const { statePath } = await account('plan');
  const context = await browser.newContext({ storageState: statePath });
  const page = await context.newPage();

  await page.goto('/app/experiments');
  await checkPage(page, 'empty list');
  await page.getByRole('link', { name: 'Plan an experiment' }).click();
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Plan an experiment');
  // The limit is stated before anyone commits.
  await expect(page.getByText(/Too small to answer\..*p = 0\.125/)).toBeVisible();
  await checkPage(page, 'setup');

  // Nothing chosen and nothing confirmed: both are named, and the choice of
  // length survives.
  await page.getByRole('radio', { name: /^6 pairs/ }).check();
  await page.getByRole('button', { name: 'Fix the plan and start tomorrow' }).click();
  const problems = page.locator('main').getByRole('alert');
  await expect(problems).toContainText('Please check 2 answers');
  await expect(problems).toBeFocused();
  await expect(page.getByRole('radio', { name: /^6 pairs/ })).toBeChecked();
  await problems.getByRole('link', { name: /Checking with your care team/ }).click();
  await expect(page.getByRole('checkbox')).toBeFocused();

  await page.getByRole('checkbox').check();
  await page.getByRole('radio', { name: /^A short walk after dinner/ }).check();
  await page.getByRole('button', { name: 'Fix the plan and start tomorrow' }).click();
  await expect(page.getByRole('heading', { name: /^It starts on/ })).toBeVisible();
  await expect(page.getByText('Shown that morning')).toHaveCount(12);
  await checkPage(page, 'before the first day');

  // On the home page too, though this account has no records yet.
  await page.goto('/app');
  await expect(page.getByRole('heading', { name: 'Add one reading' })).toBeVisible();
  await expect(page.getByRole('region', { name: 'Your running experiment' })).toBeVisible();

  // Only one at a time.
  await page.goto('/app/experiments/new');
  await expect(page.getByText('You already have an experiment running')).toBeVisible();
  await page.getByRole('link', { name: 'Open it' }).click();

  await page.getByRole('button', { name: 'End this experiment early' }).click();
  const dialog = page.getByRole('alertdialog');
  await expect(dialog).toContainText('labelled as ended early');
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  await page.getByRole('button', { name: 'End this experiment early' }).click();
  await dialog.getByRole('button', { name: 'End it now' }).click();

  await expect(page).toHaveURL(/\/result$/);
  await expect(page.getByRole('heading', { level: 2 }).first()).toHaveText(
    'Inconclusive: this experiment was ended before its last day.',
  );
  await expect(page.getByText('Ended early', { exact: true })).toBeVisible();
  await checkPage(page, 'ended early');

  await page.getByRole('button', { name: 'Delete this experiment' }).click();
  await dialog.getByRole('button', { name: 'Delete it' }).click();
  await expect(page).toHaveURL(/\/app\/experiments$/);
  await expect(page.getByRole('heading', { name: 'Finished experiments' })).toHaveCount(0);
  await context.close();
});

test('a running day shows its assignment, records the answer, and gives nothing away', async ({
  browser,
}) => {
  const { userId, statePath } = await account('today');
  const other = await account('other');
  const { id, settled } = await startedDaysAgo(userId, 5, 8);
  const context = await browser.newContext({ storageState: statePath });
  const page = await context.newPage();

  await page.goto('/app');
  await page.getByRole('region', { name: 'Your running experiment' }).getByRole('link').click();
  await expect(page).toHaveURL(new RegExp(`/app/experiments/${id}$`));
  await expect(page.getByRole('heading', { name: /^Today is a (walk|usual) day$/ })).toBeVisible();

  // Four days behind it, eleven still sealed, and no glucose value anywhere.
  const days = page.getByRole('region', { name: 'Your days' });
  await expect(days.getByText(/^Measured/)).toHaveCount(settled);
  await expect(days.getByText('Shown that morning')).toHaveCount(11);
  const main = page.locator('main');
  for (const peek of [/\d\s*mg\/dL (smaller|larger)/, /p = 0/, /95% interval/, /^Supported/m]) {
    expect(await main.innerText()).not.toMatch(peek);
  }
  await checkPage(page, 'today');

  const today = page.getByRole('form', { name: /^Did .* go to plan\?$/ }).first();
  await today.getByRole('button', { name: 'Yes, as planned' }).focus();
  await page.keyboard.press('Enter');
  await expect(today.getByRole('status')).toContainText('Saved');
  await page.reload();
  await expect(today.getByRole('button', { name: 'Yes, as planned' })).toHaveAttribute(
    'aria-pressed',
    'true',
  );

  // The result page does not exist yet, whoever asks.
  await page.goto(`/app/experiments/${id}/result`);
  await expect(page).toHaveURL(new RegExp(`/app/experiments/${id}$`));

  // Someone else's id is simply not found.
  const stranger = await browser.newContext({ storageState: other.statePath });
  const strangerPage = await stranger.newPage();
  await strangerPage.goto(`/app/experiments/${id}`);
  await expect(strangerPage.getByText("We couldn't find that page")).toBeVisible();
  await stranger.close();

  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/app/experiments/${id}`);
  await checkPage(page, 'today at 390px');
  await context.close();
});

test('a finished experiment opens once, with a chart, a table and every day accounted for', async ({
  browser,
}) => {
  const { userId, statePath } = await account('result');
  const { id } = await startedDaysAgo(userId, 14, 6);
  // Reduced motion, so the contrast check after the theme change below does not
  // measure a colour half way through its transition.
  const context = await browser.newContext({ storageState: statePath, reducedMotion: 'reduce' });
  const page = await context.newPage();

  await page.goto(`/app/experiments/${id}`);
  await expect(page.getByRole('heading', { name: 'Your result is ready' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'End this experiment early' })).toHaveCount(0);
  await checkPage(page, 'ready');
  await page.getByRole('button', { name: 'Show my result' }).click();

  await expect(page).toHaveURL(/\/result$/);
  await expect(
    page.getByRole('heading', {
      name: 'Supported: your glucose rose less after dinner on walk days.',
    }),
  ).toBeVisible();
  await expect(page.getByText(/12 of 12 planned days were measured/)).toBeVisible();
  await expect(page.getByRole('img', { name: /pair by pair/ })).toBeVisible();

  // The numbers behind the chart, reached by keyboard.
  const pairs = page.getByRole('region', { name: 'Pair by pair' });
  await pairs.getByText('View this chart as a table').focus();
  await page.keyboard.press('Enter');
  await expect(pairs.getByRole('row')).toHaveCount(7);
  await checkPage(page, 'result');

  await page.evaluate(() => {
    document.documentElement.dataset.theme = 'dark';
  });
  await checkPage(page, 'result, dark');
  await page.setViewportSize({ width: 390, height: 844 });
  await checkPage(page, 'result at 390px, dark');

  await page.goto('/app/experiments');
  await expect(page.getByRole('listitem').filter({ hasText: '6 pairs of days' })).toContainText(
    'Supported',
  );
  await context.close();
});
