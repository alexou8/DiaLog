/**
 * Which page routes are checked for accessibility, and where.
 *
 * Every `app/**\/page.tsx` must appear here exactly once.
 * `tests/unit/a11y-route-inventory.test.ts` walks the directory and fails when
 * a page is missing, so a new page cannot be quietly left out: it is either
 * checked, or excluded with a reason someone can disagree with.
 */

/** Checked by accessibility.spec.ts, signed out. */
export const PUBLIC_PAGES = [
  '/',
  '/demo',
  '/about',
  '/help',
  '/privacy',
  '/security',
  '/accessibility',
  '/terms',
  '/offline',
  '/sign-in',
  '/sign-up',
];

/** Checked by accessibility.spec.ts, signed in as the seeded demo account. */
export const APP_PAGES = [
  '/app',
  '/app/glucose',
  '/app/glucose/new',
  '/app/meals',
  '/app/meals/new',
  '/app/activity',
  '/app/activity/new',
  '/app/health',
  '/app/health/blood-pressure/new',
  '/app/health/hydration/new',
  '/app/health/medication/new',
  '/app/health/mood/new',
  '/app/health/sleep/new',
  '/app/health/symptom/new',
  '/app/health/weight/new',
  '/app/quick-log',
  '/app/insights',
  '/app/experiments',
  '/app/experiments/new',
  '/app/assistant',
  '/app/reports',
  '/app/import',
  '/app/history',
  '/app/settings',
];

/**
 * Pages that need a state the matrix cannot provide, checked with axe inside
 * the spec that reaches that state. The inventory test confirms the named spec
 * does run axe and does visit the route.
 */
export const CHECKED_IN_OTHER_SPECS: Record<string, string> = {
  '/forgot-password': 'password-reset.spec.ts',
  // Needs a live token.
  '/reset-password': 'password-reset.spec.ts',
  // Only shown before onboarding is finished; needs a brand-new account.
  '/app/onboarding': 'auth-and-onboarding.spec.ts',
  // Need an experiment that is running, and one that has finished.
  '/app/experiments/[id]': 'experiments.spec.ts',
  '/app/experiments/[id]/result': 'experiments.spec.ts',
};

/** Pages no automated accessibility check covers, each with the reason. */
export const NOT_CHECKED: Record<string, string> = {};
