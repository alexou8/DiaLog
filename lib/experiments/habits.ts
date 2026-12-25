/**
 * The habits a personal experiment may test.
 *
 * A closed list on purpose. Free text would let someone randomise a dose, a
 * missed medicine or a skipped meal, and no filter reliably catches every way
 * of writing that. Everything here is an everyday habit that a person can do
 * on one day and leave out the next. Never add medicines, insulin, fasting,
 * carbohydrate restriction or anything else a care team would manage.
 *
 * Ids are stored with each experiment: stop offering one if need be, but do
 * not delete it, or past experiments can no longer be read.
 */
import type { MealType } from '@prisma/client';

export const HABIT_IDS = ['walk-after-dinner', 'walk-after-lunch', 'carbs-last-dinner'] as const;
export type HabitId = (typeof HABIT_IDS)[number];

export interface Habit {
  id: HabitId;
  /** The meal whose response is the outcome. */
  mealType: MealType;
  /** "dinner", as it reads mid-sentence. */
  mealName: string;
  title: string;
  question: string;
  /** Who this comparison makes sense for. */
  suitedTo: string;
  /** What to do on each kind of day. */
  habitInstruction: string;
  usualInstruction: string;
  /** "walk days" / "usual days", for charts and results. */
  habitDays: string;
  usualDays: string;
  habitDay: string;
  usualDay: string;
  /**
   * Analyses elsewhere in the app that would show the running result early.
   * They are held back while the experiment is active (lib/analytics/engine.ts).
   */
  withholds: { findingKinds: readonly string[]; factors: readonly string[] };
}

const WALK_FACTORS = ['exerciseMinutesPrior3h', 'minutesSinceExercise'] as const;

export const HABITS: Record<HabitId, Habit> = {
  'walk-after-dinner': {
    id: 'walk-after-dinner',
    mealType: 'DINNER',
    mealName: 'dinner',
    title: 'A short walk after dinner',
    question: 'Does my glucose rise less after dinner on days I take a short walk?',
    suitedTo: 'For people who do not already walk after most dinners.',
    habitInstruction:
      'Take an easy 10 to 15 minute walk, starting within 45 minutes of finishing dinner.',
    usualInstruction:
      'Have your usual evening, with no added walk in the three hours after dinner.',
    habitDays: 'walk days',
    usualDays: 'usual days',
    habitDay: 'Walk day',
    usualDay: 'Usual day',
    withholds: { findingKinds: ['post-dinner-activity'], factors: WALK_FACTORS },
  },
  'walk-after-lunch': {
    id: 'walk-after-lunch',
    mealType: 'LUNCH',
    mealName: 'lunch',
    title: 'A short walk after lunch',
    question: 'Does my glucose rise less after lunch on days I take a short walk?',
    suitedTo: 'For people who do not already walk after most lunches.',
    habitInstruction:
      'Take an easy 10 to 15 minute walk, starting within 45 minutes of finishing lunch.',
    usualInstruction:
      'Have your usual afternoon, with no added walk in the three hours after lunch.',
    habitDays: 'walk days',
    usualDays: 'usual days',
    habitDay: 'Walk day',
    usualDay: 'Usual day',
    withholds: { findingKinds: [], factors: WALK_FACTORS },
  },
  'carbs-last-dinner': {
    id: 'carbs-last-dinner',
    mealType: 'DINNER',
    mealName: 'dinner',
    title: 'Vegetables and protein first at dinner',
    question: 'Does my glucose rise less after dinner when I eat the starchy part last?',
    suitedTo: 'For dinners where the parts can be eaten separately. Same food, different order.',
    habitInstruction:
      'Eat the vegetables and protein first, then the bread, rice, pasta or potatoes. Same food and amount as you would have anyway.',
    usualInstruction: 'Eat dinner in your usual order.',
    habitDays: 'vegetables-first days',
    usualDays: 'usual days',
    habitDay: 'Vegetables-first day',
    usualDay: 'Usual day',
    withholds: { findingKinds: [], factors: [] },
  },
};

export function isHabitId(value: string): value is HabitId {
  return (HABIT_IDS as readonly string[]).includes(value);
}

/** Shown before starting and on every day of an experiment. */
export const CARE_TEAM_PROMPT =
  'If you are on insulin or any other glucose-lowering medicine, are pregnant, or have been told to be careful with activity or food, talk to your care team before you begin. A small change in routine can bring glucose down further than you expect.';

export const SKIP_DAY_NOTE =
  'If you feel unwell or low, leave the plan for that day and follow what your care team has told you. Mark the day as not followed; it still counts, and one day will not spoil the experiment.';

export const NOT_ADVICE_NOTE =
  'This describes your own days during this experiment. It is not medical advice, and it does not say what you ought to do next.';
