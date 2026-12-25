/**
 * Every page is either checked with axe or excluded on purpose. The route list
 * used to be maintained by memory and had drifted to 14 of 35 pages, with the
 * assistant, meals, activity and reports all unchecked.
 */
import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { APP_PAGES, CHECKED_IN_OTHER_SPECS, NOT_CHECKED, PUBLIC_PAGES } from '../e2e/axe-routes';

const APP_DIR = path.join(process.cwd(), 'app');

/** `app/(marketing)/about/page.tsx` → `/about`: route groups are not in the URL. */
function pageRoutes(): string[] {
  return readdirSync(APP_DIR, { recursive: true, encoding: 'utf8' })
    .map((file) => file.split(path.sep).join('/'))
    .filter((file) => /(^|\/)page\.tsx$/.test(file))
    .map((file) => {
      const segments = file.split('/').slice(0, -1);
      return `/${segments.filter((s) => !/^\(.*\)$/.test(s)).join('/')}`;
    })
    .sort();
}

const listed = [
  ...PUBLIC_PAGES,
  ...APP_PAGES,
  ...Object.keys(CHECKED_IN_OTHER_SPECS),
  ...Object.keys(NOT_CHECKED),
];

describe('accessibility route inventory', () => {
  it('finds the pages', () => {
    expect(pageRoutes()).toContain('/');
    expect(pageRoutes()).toContain('/app/settings');
  });

  it('lists every page exactly once, and nothing that is not a page', () => {
    expect([...listed].sort()).toEqual(pageRoutes());
  });

  it('points to specs that visit the route and run axe', () => {
    for (const [route, spec] of Object.entries(CHECKED_IN_OTHER_SPECS)) {
      const source = readFileSync(path.join(process.cwd(), 'tests/e2e', spec), 'utf8');
      // `/app/experiments/[id]` is visited as a real id, so look for "experiments".
      const name = route.split('/').filter((segment) => !segment.startsWith('['));
      expect(source, `${spec} never mentions ${route}`).toContain(name.pop());
      expect(source, `${spec} does not run axe`).toMatch(/AxeBuilder|assertNoSeriousViolations/);
    }
  });

  it('gives a reason for every page left unchecked', () => {
    for (const [route, reason] of Object.entries(NOT_CHECKED)) {
      expect(reason.length, route).toBeGreaterThan(20);
    }
  });
});
