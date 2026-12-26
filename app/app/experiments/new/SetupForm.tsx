'use client';

import { useActionState, type ReactNode } from 'react';
import { createExperimentAction, type ExperimentActionState } from '@/lib/actions/experiments';
import { CARE_TEAM_PROMPT, type HabitId } from '@/lib/experiments/habits';
import { Callout } from '@/components/ui';
import { ActionForm, Checkbox, RadioCards, SubmitButton } from '@/components/ui/form';

export function SetupForm({
  habits,
  sizes,
  defaultHabit,
  defaultSize,
  children,
}: {
  habits: { value: HabitId; label: string; description: string }[];
  sizes: { value: string; label: string; description: string }[];
  defaultHabit?: HabitId;
  defaultSize: string;
  /** The fixed terms, shown between the choices and the button that accepts them. */
  children: ReactNode;
}) {
  const [state, action, pending] = useActionState<ExperimentActionState | null, FormData>(
    createExperimentAction,
    null,
  );
  return (
    <ActionForm
      action={action}
      state={state}
      pending={pending}
      labels={{
        habitId: 'What to try',
        blocks: 'How long to run it',
        careTeam: 'Checking with your care team',
      }}
    >
      <RadioCards
        name="habitId"
        legend="What do you want to try?"
        options={habits}
        defaultValue={defaultHabit}
        columns={1}
      />
      <RadioCards
        name="blocks"
        legend="How long can you run it?"
        hint="More pairs can pick up a smaller difference and leave room for missed days."
        options={sizes}
        defaultValue={defaultSize}
        columns={1}
      />
      {children}
      <Callout tone="caution" icon="caution" title="Before you start">
        {CARE_TEAM_PROMPT}
      </Callout>
      <div className="mt-5">
        <Checkbox
          name="careTeam"
          value="yes"
          required
          label="I have read this, and I have checked with my care team if it applies to me."
        />
      </div>
      <SubmitButton pendingLabel="Fixing the plan…">Fix the plan and start tomorrow</SubmitButton>
    </ActionForm>
  );
}
