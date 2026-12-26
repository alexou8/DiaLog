# Changelog

What changed for people who use or run DiaLog. Versions follow
[Semantic Versioning](https://semver.org/).

## Unreleased

### Changed

- On a phone, the demo's controls are on the first screen instead of below it.

### Fixed

- The glucose chart's "Your target range" label sat on top of the readings. It
  is in the chart key now.
- On a slow device, opening a form from the Add or More panel could take focus
  away from the field you had started typing in.
- The sentence under that chart ended in two full stops when the last time
  ended in "p.m.".

## 1.1.0 - 2026-12-25

The first version to be tagged. `package.json` said 1.0.0 before it, with no
release to match.

DiaLog could tell you that two things happened together. It can now test
whether an everyday habit makes a difference to your own glucose, and say how
sure that is.

### Upgrading

Back up the database first, then run `npm run db:deploy` **before** the new code
serves traffic. On Vercel the production build does this itself. All three
migrations only add to the schema, so the previous version keeps working on the
migrated database if you need to go back.

| Migration                                         | Adds                                                                                                                                                |
| ------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `20261225204312_personal_experiments`             | Tables `Experiment` and `ExperimentDay`, and three enums                                                                                            |
| `20261225220000_blood_pressure_import_provenance` | Three nullable columns and a foreign key on `BloodPressureMeasurement`                                                                              |
| `20261225230000_rate_limit_buckets`               | Table `RateLimitBucket`. Without it, sign-in, sign-up and every other rate-limited action fail, because attempts that cannot be counted are refused |

### Added

- **Personal experiments.** Choose a habit and a number of pairs of days. DiaLog
  draws the order at random, fixes the plan before the first day, shows no score
  while it runs, and ends with supported, not supported or inconclusive, the
  estimated difference and its range. Medicines, insulin and fasting are never
  offered. Method: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).
- **A demo without an account** at `/demo`. It runs the app's own analysis and
  import code in the browser, on invented data labelled as such.
- **A landing page you can try.** Switch what a walk really does, and see the
  experiment answer supported, inconclusive or not supported.

### Changed

- Meals are compared by the change from a reading before eating, and activity
  after a reading no longer gets credit for it.
- Rankings of what goes with higher or lower readings must hold up on later days
  they were not built from.
- Rate limits are counted in Postgres and shared by every server instance.
  Before, each instance had its own. Keys are stored as an HMAC, not as an
  address, email or user id. If the database cannot be reached, attempts are
  refused.
- An external AI provider, used only with consent, now receives a computed
  number only if it rests on at least five records and the numbers sent cannot
  be combined to work out one that rests on fewer. The privacy page also says
  plainly that text you type to the assistant is sent as typed.

### Fixed

- Apple Health sleep is stored as whole nights instead of one entry per sleep
  stage. A night that overlaps one already stored is left out, also when two
  imports are saved at the same moment, and the import says so.
- Omron blood pressure is stored as blood pressure.
- LibreView rows with an implausible value are counted once.
- An import whose rows were all rejected, or which left out an unusable value,
  or a detail the stored record does not have, such as a pulse, no longer says
  that everything is already in DiaLog.
- Undoing an import while it is still being saved can no longer leave records
  behind without their import.
- One glucose reading is no longer counted as two mornings when two sleeps ended
  within six hours before it.
- Entries dated in the future no longer appear on the dashboard as today's.

### Security

- Next.js 15.5.31, Zod 4.6.7 and fast-xml-parser 5.12.2, with `effect` and
  `unzipper` pinned, to clear known advisories.

### Known limits

- An experiment cannot be blinded: you know which days had the habit. Starting
  one again after a disappointing result is not counted against it.
- Results describe one person's measured days. They are not medical advice, and
  no clinician has reviewed the wording or the thresholds.
- Sleep and Omron files imported with an earlier version keep their old form
  until you undo that import and import the file again.
- Device importers are tested with constructed files, not with real exports.
- The app has not been tested with a screen reader user. Automated checks cover
  every page in Chromium and three journeys in WebKit, which is close to Safari
  but is not Safari.
- The rate limits slow password guessing. They are not protection against a
  flood of traffic.
