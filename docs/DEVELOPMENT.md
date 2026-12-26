# Development reference

The reference material behind the README's [quick start](../README.md#quick-start).
The rules for changing the code are in [AGENTS.md](../AGENTS.md).

## Tech stack

| Layer      | Choice                                                             |
| ---------- | ------------------------------------------------------------------ |
| Framework  | Next.js 15.5.31 (App Router), React 19.1.1, TypeScript 5.9.2       |
| Database   | PostgreSQL via Prisma 6.19.3                                       |
| Auth       | Signed-cookie sessions (`jose`), bcrypt passwords, Google OAuth    |
| UI         | Tailwind CSS 4.3.3, Radix primitives, hand-built inline SVG charts |
| Validation | Zod 4.6.7                                                          |
| Import     | `exceljs`, `fast-xml-parser`                                       |
| Testing    | Vitest 3.2.7, Playwright 1.64.0, `@axe-core/playwright`            |

Why each was chosen, including why charts are hand-built and why auth is not
delegated to a third-party identity provider, is in
[ARCHITECTURE.md](ARCHITECTURE.md).

`package.json` allows Node 20 and later, but CI runs the version in `.nvmrc` (22)
and nothing else is tested.

## Scripts

| Script                     | What it does                                                                                                |
| -------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `npm run dev`              | Dev server on port 3000.                                                                                    |
| `npm run build`            | `prisma generate` then `next build`.                                                                        |
| `npm run typecheck`        | `tsc --noEmit`, strict.                                                                                     |
| `npm run lint`             | ESLint 9, flat config. Zero warnings allowed.                                                               |
| `npm run audit`            | `npm audit` on production dependencies, high and above.                                                     |
| `npm run format[:check]`   | Prettier write / check. CI fails on `format:check`.                                                         |
| `npm test`                 | Unit suite. No database needed.                                                                             |
| `npm run test:integration` | Integration and security suite. Needs a real Postgres.                                                      |
| `npm run test:e2e`         | Playwright end-to-end and axe accessibility, on port 3100. First: `npx playwright install chromium webkit`. |
| `npm run db:migrate`       | `prisma migrate dev`.                                                                                       |
| `npm run db:deploy`        | `prisma migrate deploy`, production-safe.                                                                   |
| `npm run db:seed`          | Populate the demo account.                                                                                  |
| `npm run db:studio`        | Browse the database.                                                                                        |
| `npm run screenshots`      | Regenerate `docs/screenshots/`. Needs a build and a seeded database.                                        |
| `npm run demo:gif`         | Record `docs/demo.gif` from the real `/demo`. Needs a build and ffmpeg.                                     |

## Environment

`.env.example` is the source of truth, and [DEPLOYMENT.md](DEPLOYMENT.md) has the
full table with defaults and behaviour.

- **Required to run:** `DATABASE_URL`, `DIRECT_DATABASE_URL` and `AUTH_SECRET`.
  `DIRECT_DATABASE_URL` is not optional: the Prisma schema declares it as
  `directUrl`, so every Prisma command fails without it. Use the same value as
  `DATABASE_URL` if you have no pooler.
- **Required for password recovery:** `NEXT_PUBLIC_APP_URL` (reset links are
  built from it) and, in production, `EMAIL_PROVIDER=http` with `EMAIL_HTTP_URL`,
  `EMAIL_HTTP_TOKEN` and `EMAIL_FROM`. The default `console` provider sends
  nothing in production.
- **Optional:** the assistant defaults to the local provider, so no AI keys are
  needed. `AI_PROVIDER` (`local` | `anthropic` | `openai`), `ANTHROPIC_API_KEY`,
  `ANTHROPIC_MODEL`, `OPENAI_API_KEY`, `OPENAI_MODEL`, `GOOGLE_CLIENT_ID` and
  `GOOGLE_CLIENT_SECRET`.

## Test databases

Both database-backed suites delete data, so each refuses to run against any
database it was not pointed at on purpose, and neither reads `DATABASE_URL`:

- Integration refuses any database not named `dialog_test`. Point it elsewhere
  with `TEST_DATABASE_URL`.
- E2E wipes every account at the start of a run, so it refuses any database not
  named `dialog_e2e` (or `dialog_test`) and reads `E2E_DATABASE_URL`. Its
  default is a local `dialog_e2e`. Create it and migrate it once:

```bash
createdb dialog_e2e
URL="postgresql://postgres:dialog@127.0.0.1:5432/dialog_e2e?schema=public"
DATABASE_URL="$URL" DIRECT_DATABASE_URL="$URL" npm run db:deploy
```

The run uses ports 3100 (app), 3210 and 3211 (fake Google and mail servers). Set
`E2E_PORT`, `FAKE_GOOGLE_PORT` and `E2E_MAIL_PORT` if any of them is taken.

E2E data is generated from a seed printed at the start of the run; set `PW_SEED`
to that value to reproduce it.

## Project structure

```
app/            Routes: (marketing) public, (auth) sign-in/up, app/ authenticated, api/ handlers
components/     ui/ design-system primitives, charts/ accessible SVG charts, auth/
lib/            actions/ (Server Actions) · services/ · domain/ · analytics/ · experiments/ · ai/ · import/ · demo/ · auth/ · db/
prisma/         schema.prisma, migrations, seed
scripts/        Screenshot and GIF capture
tests/          unit/ · integration/ · e2e/ · fixtures/
ml/             Offline Python research pipeline, not deployed, not imported by the app
docs/           Documentation set
middleware.ts   Edge session fast-reject for /app
```

## Screenshots

Taken by `npm run screenshots` from the seeded demo account. All data shown is
synthetic.

|                                                                  |                                                           |
| ---------------------------------------------------------------- | --------------------------------------------------------- |
| ![Landing page](screenshots/landing.png)                         | ![Public demo](screenshots/demo.png)                      |
| ![Personal experiment result](screenshots/experiment-result.png) | ![Planning an experiment](screenshots/experiment-new.png) |
| ![Dashboard](screenshots/dashboard.png)                          | ![Glucose log](screenshots/glucose.png)                   |
| ![Add a reading](screenshots/add-reading.png)                    | ![Insights](screenshots/insights.png)                     |
| ![Reports](screenshots/reports.png)                              | ![Data import](screenshots/import.png)                    |
| ![Settings](screenshots/settings.png)                            | ![Assistant](screenshots/assistant.png)                   |
| ![Dashboard, dark theme](screenshots/dashboard-dark.png)         | ![Dashboard on a phone](screenshots/mobile-dashboard.png) |
