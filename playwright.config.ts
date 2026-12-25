import { existsSync } from 'node:fs';
import { defineConfig, devices } from '@playwright/test';
import { resolveE2eDatabase } from './tests/e2e/global-setup';
import { APP_PORT, APP_URL, FAKE_GOOGLE_PORT, MAIL_PORT } from './tests/e2e/ports';

/**
 * Point the server, global setup and every worker at the disposable e2e
 * database, and refuse to continue if that is not one.
 *
 * Done here, at config load, because the web server starts before
 * `globalSetup` runs and every spec's own PrismaClient reads `DATABASE_URL`.
 * Assigning `process.env` in the config is what propagates it to all of them.
 * `globalSetup` wipes every account in this database, so it must never be
 * whatever `.env` happens to name. See tests/e2e/global-setup.ts.
 */
const e2eDatabase = resolveE2eDatabase();
process.env.DATABASE_URL = e2eDatabase.url;
process.env.DIRECT_DATABASE_URL = e2eDatabase.directUrl;

/**
 * Resolve a Chromium binary to launch.
 *
 * On CI (and any normal machine) `npx playwright install chromium` puts the
 * matching build where Playwright expects it, so the right answer is to say
 * nothing and let Playwright resolve it. Some preconfigured containers ship a
 * Chromium whose build number does not match the one the installed
 * `playwright` package expects, and there `PLAYWRIGHT_BROWSERS_PATH` alone is
 * not enough — so an explicit path is used, but only when it actually exists.
 *
 * Set `PLAYWRIGHT_CHROMIUM_PATH` to override.
 */
function resolveChromium(): string | undefined {
  const configured = process.env.PLAYWRIGHT_CHROMIUM_PATH;
  if (configured && existsSync(configured)) return configured;
  const preinstalled = '/opt/pw-browsers/chromium';
  if (existsSync(preinstalled)) return preinstalled;
  return undefined;
}

const chromiumPath = resolveChromium();

/**
 * Playwright configuration for DiaLog's end-to-end and accessibility suite.
 *
 * The app is built and started on port 3100 (port 3000 is occupied by
 * something else in this environment; see tests/e2e/ports.ts to move it). `reuseExistingServer: false` so every
 * run starts from a known-good server, and the timeout is generous because
 * `next build` runs first.
 */
export default defineConfig({
  testDir: './tests/e2e',
  // Resets the database and re-seeds the demo account, so a run never inherits
  // the previous run's records. See tests/e2e/global-setup.ts.
  globalSetup: './tests/e2e/global-setup.ts',
  // Serialized deliberately. The specs share a small pool of accounts (sign-up
  // is rate limited, so a fresh account per test is not available), and several
  // of them assert on record counts. Run in parallel, one spec's writes land
  // between another's count and its assertion. Sequential execution costs about
  // a minute and removes that entire class of flake.
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  // No retries, in CI or locally. A test that passes on its second attempt is
  // reported "flaky" with exit code 0, so the flake reaches main unseen — and
  // AGENTS.md treats flakiness as a root cause to fix, never to retry. The
  // stateful specs could not pass a retry anyway: account-security.spec.ts has
  // already changed a password and revoked a session on the first attempt.
  retries: 0,
  workers: 1,
  timeout: 60_000,
  expect: {
    timeout: 10_000,
  },
  reporter: process.env.CI ? [['list'], ['html', { open: 'never' }]] : 'list',
  use: {
    baseURL: APP_URL,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    video: 'off',
    actionTimeout: 15_000,
    navigationTimeout: 30_000,
    launchOptions: chromiumPath ? { executablePath: chromiumPath } : {},
  },
  projects: [
    {
      // Runs once, before every other project, to sign in / register the
      // handful of accounts the rest of the suite reuses via storageState.
      // See tests/e2e/setup/auth.setup.ts for why this exists.
      name: 'setup',
      testMatch: /.*\.setup\.ts/,
    },
    {
      name: 'chromium',
      use: { ...devices['Desktop Chrome'] },
      testIgnore: [/keyboard-and-mobile\.spec\.ts/, /webkit-smoke\.spec\.ts/, /.*\.setup\.ts/],
      dependencies: ['setup'],
    },
    {
      name: 'mobile-chromium',
      // The spec itself sets an explicit viewport per test.describe block
      // (a full-size desktop viewport for the keyboard journey, and two
      // phone-sized viewports for the mobile checks), so the project's own
      // default viewport below is only a fallback.
      use: { ...devices['Pixel 7'] },
      testMatch: /keyboard-and-mobile\.spec\.ts/,
      dependencies: ['setup'],
    },
    {
      // Safari's engine, for the demo, keyboard use and adding a reading only.
      name: 'webkit',
      use: { ...devices['Desktop Safari'], launchOptions: {} },
      testMatch: /webkit-smoke\.spec\.ts/,
      dependencies: ['setup'],
    },
  ],
  webServer: [
    {
      // The stand-in Google (tests/e2e/fake-google.ts). Started first so the
      // app's OIDC endpoint override has something to talk to.
      command: 'npx tsx tests/e2e/fake-google.ts',
      url: `http://127.0.0.1:${FAKE_GOOGLE_PORT}/certs`,
      reuseExistingServer: false,
      timeout: 60_000,
      stdout: 'pipe',
      stderr: 'pipe',
    },
    {
      // In CI the `e2e` job downloads a `.next` build produced by the `build`
      // job (see .github/workflows/ci.yml) instead of building here a second
      // time. Set PLAYWRIGHT_SKIP_BUILD=1 in that case to skip straight to
      // `next start`. Local runs (and any environment without a prebuilt
      // `.next`) still build first so the suite works standalone.
      command: process.env.PLAYWRIGHT_SKIP_BUILD
        ? `npx next start -p ${APP_PORT}`
        : `npm run build && npx next start -p ${APP_PORT}`,
      url: APP_URL,
      reuseExistingServer: false,
      timeout: 300_000,
      stdout: 'pipe',
      stderr: 'pipe',
      env: {
        // Turns the Google buttons on for the suite and points the flow at the
        // stand-in issuer. Loopback only — see lib/auth/oauth/google.ts.
        GOOGLE_CLIENT_ID: 'e2e-client-id',
        GOOGLE_CLIENT_SECRET: 'e2e-client-secret',
        GOOGLE_OIDC_TEST_ISSUER: `http://127.0.0.1:${FAKE_GOOGLE_PORT}`,
        NEXT_PUBLIC_APP_URL: APP_URL,
        // Recovery mail is captured in the spec process by a loopback receiver.
        // This exercises the HTTP transport's own code path rather than the
        // console provider, but the receiver is a local stub — no real mail
        // provider has ever been exercised by this suite.
        EMAIL_PROVIDER: 'http',
        EMAIL_HTTP_URL: `http://127.0.0.1:${MAIL_PORT}/mail`,
        EMAIL_HTTP_TOKEN: 'e2e-mail-relay-key',
        EMAIL_FROM: 'recovery@dialog.test',
      },
    },
  ],
});
