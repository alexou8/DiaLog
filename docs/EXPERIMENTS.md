# Personal experiments

A personal experiment answers one question about one person: does my glucose rise
less after this meal on days I do this habit? This page is the method, what it
assumes, and what it cannot tell you.

It exists because the rest of DiaLog only observes. If your glucose rises less on
evenings you happened to walk, the walk may be the reason, or you may walk on
evenings when dinner was light and the day was easy. No amount of history
separates the two. Letting a coin decide which evenings are walk evenings does.

This is not a medical device and not a clinical trial. The result describes one
person's days during one experiment.

## The plan, fixed before the first day

Everything below is written to the database when the experiment is created and is
never edited. `lib/experiments/design.ts` holds the rules, with a version number
stored in each plan. A plan with another version number is refused rather than
judged by rules it was not fixed under. Version 2 is the first released one.

| Part       | Rule                                                                                                                                                                                                                                                                                                                                                                                                      |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Habit      | One of a closed list: a short walk after dinner, a short walk after lunch, vegetables and protein first at dinner.                                                                                                                                                                                                                                                                                        |
| Design     | 4, 6, 8, 10 or 12 pairs of consecutive days (8 by default). In each pair one day is the habit and one is usual, and a fair coin decides the order. The seed comes from the system's cryptographic source and is stored.                                                                                                                                                                                   |
| Start      | Tomorrow, in the time zone of the profile.                                                                                                                                                                                                                                                                                                                                                                |
| Outcome    | For the first logged meal of the planned type each day: average glucose 60 to 180 minutes after eating, in 15-minute bins and only up to the next meal, minus the last reading in the 30 minutes before eating. The same rules as every other meal analysis in the app.                                                                                                                                   |
| Left out   | A day with another meal or snack in the 60 minutes before, or with one before the first reading afterwards. Also any reading that was already stored when the order was drawn, even from minutes before, and any meal stored by then that is timed on or after the first day (imports accept times up to a day ahead). An earlier meal is used only to tell whether the first one came too soon after it. |
| Comparison | By assignment. A day counts as what the plan said it was, whether or not it was followed.                                                                                                                                                                                                                                                                                                                 |
| Test       | Exact two-sided randomization test on the mean within-pair difference, at 0.05.                                                                                                                                                                                                                                                                                                                           |
| Minimum    | Two thirds of the pairs, and never fewer than 6, must be measured on both days.                                                                                                                                                                                                                                                                                                                           |
| Target     | A difference of 1 mmol/L (18 mg/dL). The home-meter accuracy standard (ISO 15197) lets most readings be off by up to 15 mg/dL below 100 mg/dL and 15% above it, so smaller differences are hard to tell from the meter. A convention, not a clinical threshold.                                                                                                                                           |

Four pairs cannot answer: even if every pair agreed, the p-value could not go
below 0.125. The setup page says so before you start and offers it as a practice
run only.

## Safety

- The habits are a closed list because free text would let someone randomise a
  dose, a missed medicine or a skipped meal. Medicines, insulin, fasting and
  carbohydrate restriction are never offered.
- Setup asks the person to confirm they have read a prompt to talk to their care
  team first if they take insulin or another glucose-lowering medicine, are
  pregnant, or have been told to be careful with activity or food.
- Every running day says to leave the plan if unwell or low. A day marked as not
  followed still counts, so there is no pressure to push through.
- All wording is built from fixed templates in `lib/experiments/describe.ts` and
  goes through the same medical-safety filter as the assistant's answers. No
  result says what to do next.

## Not peeking

Someone who checks the score every evening and stops on a good day will find
"effects" that are luck. So:

- No result exists while the experiment runs. The day page shows only whether
  each day was measured, and the service strips the numbers before any page could
  show them.
- Other analyses that would reveal the running answer are held back and say so:
  the after-dinner activity finding for the dinner walk, and the two exercise
  factors for both walks.
- Ending early is always allowed, and is never marked supported or not supported.
- The result is computed once and stored, after the last day has settled: three
  hours after local midnight, which is 3 am except on the nights the clocks
  change. Adding or deleting a reading afterwards does not change it.
- The plan, the answers, the meals and the readings are read in one database
  transaction, so an import or an answer that lands at the same moment is either
  wholly in the result or wholly out of it.

## The analysis

`lib/experiments/analysis.ts`, a pure module.

1. Each pair measured on both days gives one difference: habit minus usual.
2. The statistic is the mean of those differences.
3. If the habit made no difference, each day would have come out the same
   whichever way the coin fell. So the code walks every order the coins could have
   given, `2^k` for `k` pairs, and the p-value is the share at least as extreme as
   the one that happened. No bell curve is assumed.
4. The 95% interval is every constant difference that test would not reject. It is
   computed exactly, not searched for.

| Verdict           | When                                                                                                                                                                                                               |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Supported**     | p is 0.05 or less and the rise was smaller on habit days.                                                                                                                                                          |
| **Not supported** | p is 0.05 or less and the rise was larger on habit days, or the interval rules out a drop of 1 mmol/L or more. The second says nothing about a rise: when habit days came out higher, the result says by how much. |
| **Inconclusive**  | Too few complete pairs, ended early, or an interval that still includes both no difference and a worthwhile one. It does not mean the habit does nothing.                                                          |

Every planned day appears in the result, with the reason when it could not be
measured.

## How often it gets an answer

Simulated in `tests/unit/experiments/statistics.test.ts` through the functions the
app calls. The invented person has skewed readings, occasional spikes, a slow
drift, and bad days that spill into the next. Share of experiments that came out
"supported", with every day measured:

| Pairs | No real effect | 10 mg/dL lower | 18 mg/dL lower | 30 mg/dL lower | 40 mg/dL lower |
| ----- | -------------- | -------------- | -------------- | -------------- | -------------- |
| 6     | 2%             | 17%            | 40%            | 66%            | 81%            |
| 8     | 2%             | 30%            | 62%            | 91%            | 98%            |
| 10    | 3%             | 36%            | 70%            | 96%            | 99%            |
| 12    | 3%             | 39%            | 79%            | 98%            | 100%           |

A test reruns the simulation and fails if this table drifts from it. These
figures belong to that invented person. Someone whose days vary more will get
"inconclusive" more often, and missed readings lower every number.

## What it assumes

- **One day does not affect the next.** If a walk still lowers glucose the
  following evening, the usual day of that pair is lowered too and the difference
  looks smaller than it is. There is no gap between days to prevent this.
- **Days go missing for reasons unrelated to the assignment.** If you skip the
  reading on walk days that felt bad, the comparison is tilted, and nothing in the
  data can reveal it.
- **The habit shifts every day by about the same amount.** This is needed only for
  the interval. The test of "no difference at all" does not rely on it.

Similar meals within a pair make a clearer answer. They are not required, because
the random order already protects against unequal ones.

## What it cannot do

- **It is not blinded.** You know which day is which, and may eat or measure
  differently because of it. The result covers everything that changed on habit
  days.
- **The second day of a pair can be worked out from the first.** The app shows only
  today's assignment, but the design makes it guessable. Someone who plans the
  meal around it weakens the comparison.
- **Your own readings stay visible.** The glucose log is yours, so you can still
  form an impression while it runs. The app does not compute one for you.
- **Deleting an experiment and starting again gives a new draw.** Repeating until
  one comes out "supported" defeats the test. The app does not count attempts.
- **A meal belongs to the calendar day it started on.** Dinner eaten after midnight
  counts for the next day.
- **It says nothing beyond its own days**: not about other people, HbA1c, or
  long-term health.

## Storage

`Experiment` and `ExperimentDay` cascade from `User`, are cleared by "Delete all my
records", and are in the JSON export with the plan, the full schedule and the
stored result. The per-type CSV files do not include them.
Every query is scoped by owner. A unique key allows one running experiment per
person. One experiment can be deleted from its own page.

## Try it without an account

[`/demo`](../app/%28marketing%29/demo/page.tsx) runs the real assignment and
analysis over invented evenings. You choose what the walk really does; the
analysis is not told. It also runs each setting 200 times and counts the verdicts,
wrong ones included.
