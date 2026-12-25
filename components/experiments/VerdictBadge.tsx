import type { Verdict } from '@/lib/experiments/analysis';
import { VERDICT_LABELS } from '@/lib/experiments/describe';
import { Badge } from '@/components/ui';

/** No green for "supported": a verdict is an answer, not good or bad news. */
const LOOK = {
  supported: { tone: 'brand', icon: 'ok' },
  'not-supported': { tone: 'info', icon: 'steady' },
  inconclusive: { tone: 'neutral', icon: 'info' },
} as const;

export function VerdictBadge({ verdict }: { verdict: Verdict }) {
  return <Badge {...LOOK[verdict]}>{VERDICT_LABELS[verdict]}</Badge>;
}
