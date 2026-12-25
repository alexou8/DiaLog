# Resume and portfolio copy

Reusable descriptions of DiaLog, written to be pasted into a resume, a
portfolio site, or a LinkedIn project entry.

**Every claim below is backed by something in this repository.** Where a number
would need to be measured rather than counted, it is left as a bracketed
placeholder — fill it in from a real measurement or delete the clause. Do not
substitute an estimate.

Specifically, do **not** add: user counts, adoption or engagement figures,
clinical outcomes or validation, compliance certifications (HIPAA, PIPEDA,
PHIPA, FDA, Health Canada), uptime figures, or performance percentages that
have not been measured on a fixed dataset. None of those exist for this
project.

---

## 25-word description

> An accessible glucose and metabolic health tracker that grades every insight
> by the evidence behind it, and says "not enough data yet" when that is true.

## 50–75 word portfolio description

> DiaLog is a personal glucose and metabolic health record built with Next.js
> 15, TypeScript and PostgreSQL. It imports readings from vendor and device
> export files, grades every statistical finding by the sample size behind it,
> and explains patterns through an assistant that works from computed findings, not
> stored readings, and sends nothing to an outside AI provider without consent.
> Built accessibility-first, with axe checks on every page in CI.

## Resume bullets

Action + implementation + verified outcome. Pick two or three; they are ordered
by how much engineering they demonstrate.

> Engineered a multi-format health-data ingestion pipeline — six vendor
> connectors plus three generic fallbacks over CSV, XLSX, JSON and XML — with
> preview-then-commit, content-addressed deduplication that makes re-import a
> no-op, and per-row issue reporting instead of silent drops; verified against
> real export fixtures plus malformed-file and re-import cases across unit,
> integration and browser tests.

> Designed the privacy boundary for an AI assistant over personal health data:
> stored records reach the model only as aggregated, evidence-graded findings,
> and text the user types reaches an external provider only behind a consent gate
> built into the pipeline and tested on every entry point, with schema validation
> and deliberately over-eager medical-safety filters that fall back to a safe
> template rather than risk emitting dosing language.

> Built the authentication and account lifecycle — signed-cookie sessions,
> bcrypt credentials, Google OAuth, session revocation, per-user data
> isolation, audit events, export and deletion — and enforced its hardest
> invariant with a build-failing test that rejects session-revocation writes
> from the wrong architectural layer, after that mistake produced a redirect
> loop locking out the users who had just revoked their sessions.

> Made accessibility a build gate rather than an audit: WCAG 2.2 AA target, a
> real `<table>` alternative behind every hand-built SVG chart, no meaning
> encoded in colour alone, and `@axe-core/playwright` running on every
> page in CI, with a test that fails when a new page is left off the list.

> Built a public, no-account demo that runs the production analytics engine in the
> visitor's browser over synthetic data, showing how each finding's evidence grade
> changes as the history behind it grows.

## Technology line

> Next.js 15 (App Router) · React 19 · TypeScript (strict) · PostgreSQL ·
> Prisma · Zod · Tailwind CSS v4 · Radix · Vitest · Playwright · axe-core ·
> GitHub Actions

## Interview talking points

1. **"How do you keep an AI feature from leaking the data it reasons about?"**
   Stored records and typed text need different answers: aggregate the first so
   the model never holds a reading, and put consent in front of the second,
   because a question can only be sent as written. The cost is that the assistant
   can only answer questions the analytics layer already models. See
   [CASE_STUDY.md](CASE_STUDY.md).
2. **"When is a test that reads source code the right tool?"** The
   session-revocation guardrail expresses an invariant about _where_ code lives
   that the type system cannot — and it exists because the alternative already
   failed in production-shaped ways.
3. **"How do you build analytics that are allowed to return nothing?"** Sparse,
   self-reported, irregular data means the honest output is often "no finding";
   designing for an absence as the successful state was harder than the
   statistics.

## Placeholders to fill in only from real measurement

- `[measured p95 for the analytics request path on an N-record dataset]` — no
  benchmark has been run; do not claim a performance figure until one has.
- Live demo: <https://dialogca.vercel.app/demo>. It needs no account or database.
  Check that it loads before sending it to anyone.
- Test counts — prefer linking the CI run over pasting a number that will
  drift.
