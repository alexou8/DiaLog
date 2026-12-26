import type { Arm } from '@/lib/experiments/design';
import { cn } from '@/lib/utils';

/**
 * The mark for each kind of day, the same in the plan, the charts and the
 * legend. A filled circle against a hollow square, so the two are told apart
 * by shape and fill and never by colour alone.
 */
export function ArmMark({ arm, className }: { arm: Arm; className?: string }) {
  return (
    <span
      aria-hidden="true"
      className={cn(
        'inline-block size-3 shrink-0',
        arm === 'HABIT'
          ? 'rounded-full border-2 border-brand bg-brand'
          : 'rounded-[2px] border-2 border-ink-muted bg-surface',
        className,
      )}
    />
  );
}
