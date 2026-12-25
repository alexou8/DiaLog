'use client';

import { useState } from 'react';
import { Button, Icon, type IconName } from '@/components/ui';
import type { DemoImport, DemoOutcome } from '@/lib/demo/import-demo';

type Stage = 'file' | 'checked' | 'imported' | 'again';

const NEXT: Record<Stage, Stage> = {
  file: 'checked',
  checked: 'imported',
  imported: 'again',
  again: 'file',
};

const OUTCOME_ICON: Record<DemoOutcome['status'], IconName> = {
  new: 'add',
  duplicate: 'steady',
  issue: 'caution',
};

/**
 * Walks through two imports of one file. Both results arrive as props, already
 * computed by the real pipeline (see lib/demo/import-demo.ts); this component
 * only decides which of them is on screen.
 */
export function ImportDemo({ data }: { data: DemoImport }) {
  const [stage, setStage] = useState<Stage>('file');
  const { first, second } = data;

  const action: Record<Stage, string> = {
    file: 'Check this file',
    checked: `Add ${first.rowsImported} records`,
    imported: 'Import the same file again',
    again: 'Start over',
  };

  const status: Record<Stage, string> = {
    file: `${first.rowsTotal} rows, not read yet.`,
    checked: `Recognised as ${data.connectorName}. ${first.rowsImported} to add, ${first.rowsDuplicate} repeated in the file, ${first.rowsRejected} that cannot be trusted. Nothing is added until you say so.`,
    imported: `${first.rowsImported} records added. The ${first.rowsRejected} rejected rows stay listed with their reasons.`,
    again: `${second.rowsImported} to add. All ${second.rowsDuplicate} readable rows are already there, so importing the file twice changes nothing.`,
  };

  return (
    <section aria-labelledby="import" className="dl-rule mt-14 pt-10">
      <h2 id="import" className="text-xl font-bold sm:text-2xl">
        Import the same file twice
      </h2>
      <p className="dl-measure mt-3 text-ink-muted">
        A synthetic meter export with the faults real ones have: a repeated line, a missing time, a
        date that does not exist, a line that is not a reading. Check it, add it, then add it again.
      </p>

      <div className="mt-5 flex flex-wrap items-center gap-x-5 gap-y-3">
        <Button onClick={() => setStage(NEXT[stage])}>{action[stage]}</Button>
        <p role="status" className="dl-measure min-w-0 flex-1 basis-72">
          {status[stage]}
        </p>
      </div>

      <div className="mt-5 rounded-[var(--radius-card)] border border-line bg-surface">
        <p className="dl-meta border-b border-line px-4 py-2">
          {data.filename}, from row {data.headerLines + 1}
        </p>
        <ol>
          {data.rows.map((row) => {
            const outcome = stage === 'file' ? null : stage === 'again' ? row.second : row.first;
            return (
              <li
                key={row.rowNumber}
                className="grid gap-x-6 gap-y-1 border-b border-line px-4 py-2 text-sm last:border-0 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]"
              >
                <span className="flex min-w-0 gap-3">
                  <span className="w-6 shrink-0 text-right tabular-nums text-ink-muted">
                    <span className="sr-only">Row </span>
                    {row.rowNumber}
                  </span>
                  <code className="min-w-0 break-words font-mono">
                    {row.raw.replace(/,+$/, '')}
                  </code>
                </span>
                {outcome ? (
                  <span
                    className={`flex items-start gap-2 pl-9 sm:pl-0 ${
                      outcome.status === 'issue'
                        ? 'font-medium text-caution'
                        : outcome.status === 'duplicate'
                          ? 'text-ink-muted'
                          : ''
                    }`}
                  >
                    <Icon name={OUTCOME_ICON[outcome.status]} className="mt-0.5 shrink-0" />
                    <span>
                      {outcome.status === 'new' && stage === 'imported' ? 'Added: ' : ''}
                      {outcome.text}
                    </span>
                  </span>
                ) : null}
              </li>
            );
          })}
        </ol>
      </div>
    </section>
  );
}
