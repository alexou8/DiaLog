/**
 * What counts as a believable home blood pressure reading, in mmHg and beats
 * per minute. Used by manual entry (lib/validation.ts) and by imports, so a
 * file cannot store a reading the form would refuse. These catch typing and
 * device errors; they say nothing about whether a reading is healthy.
 */
export const BLOOD_PRESSURE_LIMITS = {
  systolic: { min: 50, max: 300 },
  diastolic: { min: 30, max: 200 },
  pulse: { min: 20, max: 250 },
} as const;
