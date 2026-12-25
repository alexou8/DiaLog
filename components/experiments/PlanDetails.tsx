import type { GlucoseUnit } from '@prisma/client';
import type { ExperimentView } from '@/lib/services/experiment-service';
import { formatDelta } from '@/lib/analytics/format';
import { WhyThis } from '@/components/ui';

/** The plan exactly as it was stored before the first day. */
export function PlanDetails({
  view,
  locale,
  unit,
}: {
  view: ExperimentView;
  locale: string;
  unit: GlucoseUnit;
}) {
  const { plan } = view;
  const fixedAt = new Intl.DateTimeFormat(locale, {
    timeZone: view.timezone,
    dateStyle: 'long',
    timeStyle: 'short',
  }).format(view.createdAt);
  const rows = [
    ['Fixed on', `${fixedAt}, before the first day.`],
    ['Design', plan.design],
    ['Outcome', plan.outcome],
    ['Analysis', plan.analysis],
    [
      'Rules',
      `At least ${plan.requiredBlocks} of ${plan.blocks} pairs measured on both days. A p-value of ${plan.alpha} or less counts as a difference. Sized around a difference of ${formatDelta(plan.worthwhileDifferenceMgdl, unit)}.`,
    ],
  ];
  return (
    <WhyThis label="The plan, as it was fixed">
      <dl className="space-y-2">
        {rows.map(([term, text]) => (
          <div key={term}>
            <dt className="font-semibold text-ink">{term}</dt>
            <dd>{text}</dd>
          </div>
        ))}
      </dl>
    </WhyThis>
  );
}
