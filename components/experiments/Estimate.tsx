import type { ResultText } from '@/lib/experiments/describe';
import type { Habit } from '@/lib/experiments/habits';

/** The answer to "how much, and how sure": the difference first, then its range. */
export function Estimate({ text, habit }: { text: ResultText; habit: Habit }) {
  return (
    <dl>
      <dt className="text-sm text-ink-muted">
        Difference in glucose change, {habit.habitDays} against {habit.usualDays}
      </dt>
      <dd className="dl-numeric text-3xl font-semibold tracking-tight">{text.estimate}</dd>
      <dt className="mt-2 text-sm text-ink-muted">Plausible range (95% interval)</dt>
      <dd className="dl-numeric font-semibold first-letter:uppercase">{text.range}</dd>
    </dl>
  );
}
