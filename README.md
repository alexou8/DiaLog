# DiaLog

**Does this habit work for me, and how sure can I be?** DiaLog helps you answer
that for your own blood glucose: it runs a small randomised experiment on your
own days, and says "inconclusive" when the days don't settle it.

### [Try the live demo, no account needed →](https://dialogca.vercel.app/demo)

[![CI](https://github.com/alexou8/DiaLog/actions/workflows/ci.yml/badge.svg)](https://github.com/alexou8/DiaLog/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-155E69)](LICENSE)

[![The demo page: the visitor sets what an after-dinner walk really does and how many pairs of days to run, and the verdict goes from supported, to inconclusive when the effect is halved, to supported again with more days, to not supported when the walk does nothing](docs/demo.gif)](https://dialogca.vercel.app/demo)

In the demo you decide what an after-dinner walk really does, and the analysis has
to find out. It is the same assignment and analysis code the signed-in app uses,
run in your browser over invented evenings.

- **An experiment, not a correlation.** A random draw decides which days are habit
  days. The plan is fixed before the first day, no score is shown while it runs,
  and the answer is supported, not supported or inconclusive. Simulated on one
  invented person with 8 pairs of days, all measured, it reported an effect that
  wasn't there 2% of the time, found a 1 mmol/L drop 62% of the time and a 1.7
  mmol/L drop 91%.
  [Method and limits](docs/EXPERIMENTS.md) ·
  [`lib/experiments/`](lib/experiments) ·
  [simulation tests](tests/unit/experiments/statistics.test.ts)
- **Every pattern is graded by its sample size.** Thin data is reported as thin,
  and a grade says what is holding it back.
  [`lib/domain/evidence.ts`](lib/domain/evidence.ts) ·
  [tests](tests/unit/demo/evidence-demo.test.ts)
- **Re-importing a file adds nothing.** Connectors for five outside sources and
  DiaLog's own older format, three generic fallbacks, a preview before saving,
  and a reason for every rejected row.
  [`lib/import/`](lib/import) ·
  [tests](tests/integration/import-pipeline.test.ts)
- **The AI never sees your stored records.** It gets computed findings instead,
  and an outside provider only those that cover at least five records. That, and
  the text you type, is sent only if you consent; by default nothing leaves the
  server. [`lib/ai/pipeline.ts`](lib/ai/pipeline.ts) ·
  [tests](tests/unit/ai/assistant-consent.test.ts)
- **Every page is checked with axe in CI**, and a
  [unit test](tests/unit/a11y-route-inventory.test.ts) fails if a new page is
  left off the [list](tests/e2e/axe-routes.ts).

> **DiaLog is not a medical device.** It does not diagnose, does not recommend or
> adjust medication, and does not replace a healthcare provider. See the
> [medical disclaimer](#medical-disclaimer).

## What it does

![The DiaLog dashboard for the synthetic demo account: the share of readings in each range, a glucose chart, recent readings and graded findings](docs/screenshots/dashboard.png)

- **Logs** glucose, meals, exercise, sleep, medication, weight, blood pressure,
  hydration, symptoms and mood, in mg/dL or mmol/L.
- **Imports** CSV, XLSX, JSON and XML exports from Abbott LibreView, Optium Neo,
  Nightscout, Apple Health and Omron, plus DiaLog's own.
- **Finds patterns** across meals, activity and sleep, along with trends and
  unusual readings, and grades each one. These are observations, not proof.
- **Answers questions** about those findings. This works with no API key.
- **Exports** your records and experiments as JSON, or one record type at a time as
  CSV, and deletes them on request. Assistant chats are deleted too, but not exported.

### Personal experiments

![The result of the demo account's experiment: inconclusive, with a chart of each pair of days and the range of plausible differences](docs/screenshots/experiment-result.png)

Pick a habit from a short list (a walk after dinner, a walk after lunch, or
vegetables first) and a number of day pairs. DiaLog draws the order, tells you
each day which kind it is, and compares your glucose after that meal. At the end
you get the difference, the range it could plausibly be, and every planned day
accounted for, measured or not. Medicines, insulin and fasting are never offered.
The picture is the synthetic demo account, whose result is inconclusive.

There is no live device sync, no reminders, no care-team sharing, and no dose
calculation of any kind. [docs/PRD.md](docs/PRD.md) lists every feature with its
status and what is deliberately not built.
[More screenshots](docs/DEVELOPMENT.md#screenshots).

## How it works

<img src="docs/brand/architecture.svg" alt="DiaLog architecture: routes, then Server Actions and route handlers, then services, then the pure domain, import and analytics modules, then Prisma and PostgreSQL. Analytics output crosses a privacy boundary as an evidence bundle before the AI layer. Text the user types also reaches the AI layer, and goes to an external provider only with consent." width="100%">

Domain rules, import and analytics are pure modules with no database access. That
is why the public demo can run the real engine in a browser with no account and
no server round trip.

## Engineering decisions

- **Two kinds of data reach the AI layer, and they are treated differently.**
  What comes from the record arrives only as aggregates and graded findings, and
  an average over fewer than five records is held back from an external provider:
  the average of one reading is that reading.
  What the user types, a question or a quick-log entry, is needed word for word,
  so an external provider gets it only with that user's consent. The check sits
  inside the pipeline, where a caller cannot skip it.
- **The safety filter over-matches on purpose.** A false rejection costs one
  stilted sentence. A miss could put dosing advice in front of a patient. The
  asymmetry is written into the tests for
  [`lib/ai/guardrails.ts`](lib/ai/guardrails.ts).
- **A test guards where session revocation may happen.** Changing a password
  revokes every session, including the one making the request. Done in a Server
  Action, the result was thrown away in 6 of 10 tries, so
  [a test](tests/unit/auth/session-revocation.test.ts) now fails if one tries.
- **Imports are idempotent by construction.** Each record's key is derived from
  its content, and the database enforces that it is unique per user.

The reasoning and the rejected alternatives are in
[docs/CASE_STUDY.md](docs/CASE_STUDY.md) and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Use Node 22 (`nvm use`), the version CI runs, and a local PostgreSQL.
`package.json` allows Node 20 and later, but nothing tests those versions.

```bash
npm ci                      # also generates the Prisma client
cp .env.example .env
node -e "console.log(require('crypto').randomBytes(48).toString('base64url'))"
```

In `.env`, set `AUTH_SECRET` to the value that printed, and point `DATABASE_URL`
and `DIRECT_DATABASE_URL` at your database (the same value is fine locally). Then:

```bash
createdb dialog
npm run db:deploy           # apply migrations
npm run db:seed             # optional: synthetic 90-day demo account
npm run dev                 # http://localhost:3000
```

The seeded account is `demo@dialog.health` / `demo-account-2026`. Its data is
synthetic and carries no clinical meaning. `/demo` needs no database at all.

Scripts, environment and project layout: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).
Hosting: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Testing

| Layer       | Command                    | Covers                                                                        |
| ----------- | -------------------------- | ----------------------------------------------------------------------------- |
| Unit        | `npm test`                 | Domain rules, analytics, AI guardrails, every import connector. No database.  |
| Integration | `npm run test:integration` | Real Postgres: every record type, cross-user isolation, API security.         |
| End to end  | `npm run test:e2e`         | Real browser journeys, and axe (WCAG 2.2 AA rules) on every page. No retries. |

The two database suites delete data, so each refuses to run against a database it
does not recognise. Set them up with
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#test-databases). Automated checks find
only part of what matters for accessibility;
[docs/ACCESSIBILITY.md](docs/ACCESSIBILITY.md) lists the known gaps.

## Documentation

| Document                                                   | What it covers                                             |
| ---------------------------------------------------------- | ---------------------------------------------------------- |
| [docs/CASE_STUDY.md](docs/CASE_STUDY.md)                   | Why it is built this way: decisions, rejected alternatives |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)                 | Personal experiments: method, assumptions, limits          |
| [docs/PRD.md](docs/PRD.md)                                 | Workflows, feature set with status, limitations            |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)               | Boundaries, layers, request lifecycle                      |
| [docs/DATA.md](docs/DATA.md)                               | Data model, ownership, lifecycle, deletion                 |
| [docs/AI_ARCHITECTURE.md](docs/AI_ARCHITECTURE.md)         | Providers, consent gate, guardrails, evidence grading      |
| [docs/SECURITY.md](docs/SECURITY.md)                       | Threat model, controls, residual risks                     |
| [docs/COMPLIANCE.md](docs/COMPLIANCE.md)                   | Regulatory posture and known gaps                          |
| [docs/ACCESSIBILITY.md](docs/ACCESSIBILITY.md)             | WCAG 2.2 implementation and known gaps                     |
| [docs/DEVICE_INTEGRATIONS.md](docs/DEVICE_INTEGRATIONS.md) | What is real per vendor, and what is not built             |
| [docs/ML_PIPELINE.md](docs/ML_PIPELINE.md)                 | Offline Python research pipeline, not deployed             |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)                 | Scripts, stack, layout, test databases, screenshots        |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)                   | Environment, migrations, deploy procedure                  |
| [CHANGELOG.md](CHANGELOG.md)                               | What changed per version, upgrade steps, known limits      |
| [AGENTS.md](AGENTS.md)                                     | Engineering contract: invariants, CI policy, verification  |

## Medical disclaimer

DiaLog is an informational tracking and pattern-analysis tool. It is **not** a
medical device, does not diagnose any condition, and does not recommend,
calculate or adjust medication doses. The safety filter in
`lib/ai/guardrails.ts` screens assistant answers for dosing and diagnostic
language, and medication entries are tracking-only.

Nothing in this app should be used to make a treatment decision. Always consult
a qualified healthcare provider. The `ml/` directory is offline research whose
synthetic-data results carry no clinical validity.

## Licence

MIT. See [LICENSE](LICENSE).
