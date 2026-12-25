'use client';

import { useActionState } from 'react';
import {
  completeExperimentAction,
  deleteExperimentAction,
  endExperimentEarlyAction,
  recordAdherenceAction,
  type ExperimentActionState,
} from '@/lib/actions/experiments';
import { Button } from '@/components/ui';
import { ActionForm, SubmitButton } from '@/components/ui/form';
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from '@/components/ui/alert-dialog';

type Adherence = 'FOLLOWED' | 'NOT_FOLLOWED';

/**
 * Two real submit buttons rather than radios and a Save: one press records the
 * day, with or without JavaScript, and the pressed state shows what is stored.
 */
export function AdherenceForm({
  experimentId,
  dayKey,
  dayLabel,
  current,
}: {
  experimentId: string;
  dayKey: string;
  /** Names the day for screen readers, e.g. "Friday, December 26, walk day". */
  dayLabel: string;
  current: Adherence | null;
}) {
  const [state, action, pending] = useActionState<ExperimentActionState | null, FormData>(
    recordAdherenceAction,
    null,
  );
  const options: { value: Adherence; label: string }[] = [
    { value: 'FOLLOWED', label: 'Yes, as planned' },
    { value: 'NOT_FOLLOWED', label: 'No, not as planned' },
  ];
  return (
    <ActionForm
      action={action}
      state={state}
      pending={pending}
      aria-label={`Did ${dayLabel} go to plan?`}
    >
      <input type="hidden" name="experimentId" value={experimentId} />
      <input type="hidden" name="dayKey" value={dayKey} />
      <div className="flex flex-wrap gap-2">
        {options.map((option) => (
          <Button
            key={option.value}
            type="submit"
            name="adherence"
            value={option.value}
            size="sm"
            variant={current === option.value ? 'primary' : 'secondary'}
            aria-pressed={current === option.value}
            disabled={pending}
          >
            {option.label}
          </Button>
        ))}
      </div>
    </ActionForm>
  );
}

export function ShowResultForm({ experimentId }: { experimentId: string }) {
  const [state, action, pending] = useActionState<ExperimentActionState | null, FormData>(
    completeExperimentAction,
    null,
  );
  return (
    <ActionForm action={action} state={state} pending={pending} aria-label="Show my result">
      <input type="hidden" name="experimentId" value={experimentId} />
      <SubmitButton pendingLabel="Working it out…">Show my result</SubmitButton>
    </ActionForm>
  );
}

/**
 * The dialog's confirm button is a plain submit, not AlertDialogAction: that
 * one closes the dialog on press, and a refused request would then have
 * nowhere to say why.
 */
function ConfirmDialog({
  experimentId,
  action,
  trigger,
  title,
  description,
  cancel,
  confirm,
  pendingLabel,
}: {
  experimentId: string;
  action: (
    prev: ExperimentActionState | null,
    formData: FormData,
  ) => Promise<ExperimentActionState>;
  trigger: string;
  title: string;
  description: string;
  cancel: string;
  confirm: string;
  pendingLabel: string;
}) {
  const [state, dispatch, pending] = useActionState<ExperimentActionState | null, FormData>(
    action,
    null,
  );
  return (
    <AlertDialog>
      <AlertDialogTrigger asChild>
        <Button variant="secondary">{trigger}</Button>
      </AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{title}</AlertDialogTitle>
          <AlertDialogDescription>{description}</AlertDialogDescription>
        </AlertDialogHeader>
        <ActionForm action={dispatch} state={state} pending={pending} aria-label={title}>
          <input type="hidden" name="experimentId" value={experimentId} />
          <AlertDialogFooter>
            <AlertDialogCancel>{cancel}</AlertDialogCancel>
            <SubmitButton variant="danger" pendingLabel={pendingLabel}>
              {confirm}
            </SubmitButton>
          </AlertDialogFooter>
        </ActionForm>
      </AlertDialogContent>
    </AlertDialog>
  );
}

export function EndEarlyButton({ experimentId }: { experimentId: string }) {
  return (
    <ConfirmDialog
      experimentId={experimentId}
      action={endExperimentEarlyAction}
      trigger="End this experiment early"
      title="End this experiment early?"
      description="You will see the days measured so far, labelled as ended early. It cannot be called supported or not supported, and it cannot be restarted."
      cancel="Keep going"
      confirm="End it now"
      pendingLabel="Ending…"
    />
  );
}

export function DeleteExperimentButton({
  experimentId,
  title,
}: {
  experimentId: string;
  title: string;
}) {
  return (
    <ConfirmDialog
      experimentId={experimentId}
      action={deleteExperimentAction}
      trigger="Delete this experiment"
      title={`Delete "${title}"?`}
      description="This removes the plan, your answers and the result. Your meals and readings stay. It cannot be undone."
      cancel="Keep it"
      confirm="Delete it"
      pendingLabel="Deleting…"
    />
  );
}
