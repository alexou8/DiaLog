/**
 * Import orchestration: file → connector → normalised records → database.
 *
 * The import is a two-stage flow on purpose. Stage one parses and reports, and
 * saves nothing; stage two writes only after the user has seen what will
 * happen. Nothing about a user's file is ever altered silently — a row that
 * cannot be trusted becomes a visible issue rather than a corrected value.
 */
import type { DataSource, Prisma } from '@prisma/client';
import { prisma } from '@/lib/db/prisma';
import { setAsideOverlappingSleep, type KeyedRecord, type SleepSpan } from '@/lib/import/dedupe';
import { planImport, readImportFile, type PreparedImport } from '@/lib/import/pipeline';
import { summaryAfterSaving, type ImportSummary } from '@/lib/import/summary';
import type { NormalizedRecord } from '@/lib/import/types';

export { ImportError, type PreparedImport } from '@/lib/import/pipeline';

/** Parse and analyse an uploaded file without writing anything. */
export async function prepareImport(params: {
  userId: string;
  filename: string;
  mimeType: string;
  bytes: ArrayBuffer;
  timezone: string;
}): Promise<PreparedImport> {
  const read = await readImportFile(params);
  const [keys, sleep] = await Promise.all([
    existingKeysFor(params.userId, read.keyed),
    storedSleepDuring(params.userId, read.keyed),
  ]);
  return planImport(read, keys, sleep);
}

/** Stored sleep that could overlap any in the file, however either was entered. */
async function storedSleepDuring(
  userId: string,
  keyed: readonly KeyedRecord[],
  db: Prisma.TransactionClient = prisma,
): Promise<SleepSpan[]> {
  let from = Infinity;
  let to = -Infinity;
  for (const { record } of keyed) {
    if (record.kind !== 'sleep') continue;
    from = Math.min(from, record.takenAt.getTime());
    to = Math.max(to, record.endedAt.getTime());
  }
  if (from > to) return [];
  return db.sleepSession.findMany({
    where: { userId, takenAt: { lt: new Date(to) }, endedAt: { gt: new Date(from) } },
    select: { takenAt: true, endedAt: true },
  });
}

/** Keys per `IN (...)` query; well under Postgres' bind-parameter limit. */
const DEDUPE_LOOKUP_CHUNK = 1_000;

/**
 * Look up which of these records the user already has.
 *
 * Only the keys present in the file are queried (`dedupeKey IN (...)`, in
 * chunks, against the `@@unique([userId, dedupeKey])` index). This used to
 * fetch every key the user had ever stored, per kind — about 15 MB and 200k
 * rows for two years of CGM data, on every analyse and again on commit.
 * `createMany({ skipDuplicates })` at commit remains the backstop for a key
 * written concurrently after this lookup.
 */
async function existingKeysFor(
  userId: string,
  keyed: readonly KeyedRecord[],
): Promise<Set<string>> {
  const keysByKind = new Map<NormalizedRecord['kind'], Set<string>>();
  for (const { record, dedupeKey } of keyed) {
    let set = keysByKind.get(record.kind);
    if (!set) {
      set = new Set();
      keysByKind.set(record.kind, set);
    }
    set.add(dedupeKey);
  }

  const existing = new Set<string>();
  for (const [kind, keys] of keysByKind) {
    const all = [...keys];
    for (let i = 0; i < all.length; i += DEDUPE_LOOKUP_CHUNK) {
      const rows = await findExistingKeys(kind, userId, all.slice(i, i + DEDUPE_LOOKUP_CHUNK));
      for (const row of rows) existing.add(row.dedupeKey);
    }
  }
  return existing;
}

function findExistingKeys(
  kind: NormalizedRecord['kind'],
  userId: string,
  keys: string[],
): Promise<{ dedupeKey: string }[]> {
  const args = { where: { userId, dedupeKey: { in: keys } }, select: { dedupeKey: true } } as const;
  switch (kind) {
    case 'glucose':
      return prisma.glucoseReading.findMany(args);
    case 'meal':
      return prisma.meal.findMany(args);
    case 'medication':
      return prisma.medicationEvent.findMany(args);
    case 'exercise':
      return prisma.exerciseSession.findMany(args);
    case 'sleep':
      return prisma.sleepSession.findMany(args);
    case 'weight':
      return prisma.weightMeasurement.findMany(args);
    case 'bloodPressure':
      return prisma.bloodPressureMeasurement.findMany(args);
    case 'note':
      return prisma.noteEntry.findMany(args);
  }
}

/** Long enough for years of CGM readings, whose inserts are the slow part. */
const COMMIT_TIMEOUT_MS = 120_000;

/** Write a prepared import, recording the batch so it can be traced or undone. */
export async function commitImport(params: {
  userId: string;
  filename: string;
  mimeType: string;
  byteSize: number;
  prepared: PreparedImport;
}): Promise<{ batchId: string; imported: number; summary: ImportSummary }> {
  const { prepared } = params;
  const source: DataSource = 'IMPORT';

  const batch = await prisma.importBatch.create({
    data: {
      userId: params.userId,
      connectorId: prepared.connectorId,
      connectorName: prepared.connectorName,
      filename: params.filename,
      mimeType: params.mimeType,
      byteSize: params.byteSize,
      status: 'PENDING',
      rowsTotal: prepared.summary.rowsTotal,
      rowsDuplicate: prepared.summary.rowsDuplicate,
      rowsRejected: prepared.summary.rowsRejected,
      issues: {
        create: prepared.summary.issueGroups.flatMap((group) =>
          group.examples.slice(0, 20).map((issue) => ({
            rowNumber: issue.rowNumber,
            code: issue.code,
            message: issue.message,
            rawRow: issue.rawRow ?? null,
          })),
        ),
      },
    },
  });

  const glucose: Prisma.GlucoseReadingCreateManyInput[] = [];
  const meals: Prisma.MealCreateManyInput[] = [];
  const medications: Prisma.MedicationEventCreateManyInput[] = [];
  const exercise: Prisma.ExerciseSessionCreateManyInput[] = [];
  const sleep: Prisma.SleepSessionCreateManyInput[] = [];
  const weight: Prisma.WeightMeasurementCreateManyInput[] = [];
  const bloodPressure: Prisma.BloodPressureMeasurementCreateManyInput[] = [];
  const notes: Prisma.NoteEntryCreateManyInput[] = [];

  for (const { record, dedupeKey } of prepared.fresh) {
    const common = { userId: params.userId, takenAt: record.takenAt, source, dedupeKey };
    switch (record.kind) {
      case 'glucose':
        glucose.push({
          ...common,
          valueMgdl: record.valueMgdl,
          context: record.context,
          note: record.note ?? null,
          externalId: record.externalId ?? null,
          importBatchId: batch.id,
          rawPayload: record.raw as Prisma.InputJsonValue,
        });
        break;
      case 'meal':
        meals.push({
          ...common,
          description: record.description,
          mealType: record.mealType,
          carbsG: record.carbsG ?? null,
          proteinG: record.proteinG ?? null,
          fatG: record.fatG ?? null,
          fiberG: record.fiberG ?? null,
          calories: record.calories ?? null,
          estimateSource: 'IMPORTED',
          importBatchId: batch.id,
          rawPayload: record.raw as Prisma.InputJsonValue,
        });
        break;
      case 'medication':
        medications.push({
          ...common,
          name: record.name,
          dose: record.dose ?? null,
          importBatchId: batch.id,
          rawPayload: record.raw as Prisma.InputJsonValue,
        });
        break;
      case 'exercise':
        exercise.push({
          ...common,
          activity: record.activity,
          durationMin: record.durationMin,
          intensity: record.intensity ?? 'MODERATE',
          endedAt: new Date(record.takenAt.getTime() + record.durationMin * 60_000),
          distanceKm: record.distanceKm ?? null,
          steps: record.steps ?? null,
          importBatchId: batch.id,
          rawPayload: record.raw as Prisma.InputJsonValue,
        });
        break;
      case 'sleep':
        sleep.push({
          ...common,
          endedAt: record.endedAt,
          durationMin: record.durationMin,
          quality: record.quality ?? null,
          importBatchId: batch.id,
          rawPayload: record.raw as Prisma.InputJsonValue,
        });
        break;
      case 'weight':
        weight.push({
          ...common,
          weightKg: record.weightKg,
          importBatchId: batch.id,
          rawPayload: record.raw as Prisma.InputJsonValue,
        });
        break;
      case 'bloodPressure':
        bloodPressure.push({
          ...common,
          systolic: record.systolic,
          diastolic: record.diastolic,
          pulse: record.pulse ?? null,
          importBatchId: batch.id,
          rawPayload: record.raw as Prisma.InputJsonValue,
        });
        break;
      case 'note':
        notes.push({
          ...common,
          text: record.text,
          importBatchId: batch.id,
          rawPayload: record.raw as Prisma.InputJsonValue,
        });
        break;
    }
  }

  return prisma.$transaction(
    async (tx) => {
      // Overlap has no unique key for Postgres to enforce, so two imports
      // checked against the same history would both store the night. Imports
      // with sleep in them take turns per person, and look again once it is
      // their turn. Rows that only refer to the user are not held up.
      let sleepToAdd = sleep;
      if (sleep.length > 0) {
        await tx.$queryRaw`SELECT 1 FROM "User" WHERE "id" = ${params.userId} FOR NO KEY UPDATE`;
        const { fresh } = setAsideOverlappingSleep(
          { fresh: prepared.fresh, duplicates: [] },
          await storedSleepDuring(params.userId, prepared.fresh, tx),
        );
        const kept = new Set(fresh.map((entry) => entry.dedupeKey));
        sleepToAdd = sleep.filter((row) => kept.has(row.dedupeKey));
      }

      // `skipDuplicates` is belt-and-braces: the dedupe pass above should
      // already have removed anything the user has, but a concurrent import
      // must not fail the whole batch.
      const results = [
        await tx.glucoseReading.createMany({ data: glucose, skipDuplicates: true }),
        await tx.meal.createMany({ data: meals, skipDuplicates: true }),
        await tx.medicationEvent.createMany({ data: medications, skipDuplicates: true }),
        await tx.exerciseSession.createMany({ data: exercise, skipDuplicates: true }),
        await tx.sleepSession.createMany({ data: sleepToAdd, skipDuplicates: true }),
        await tx.weightMeasurement.createMany({ data: weight, skipDuplicates: true }),
        await tx.bloodPressureMeasurement.createMany({ data: bloodPressure, skipDuplicates: true }),
        await tx.noteEntry.createMany({ data: notes, skipDuplicates: true }),
      ];
      const summary = summaryAfterSaving(prepared.summary, {
        imported: results.reduce((total, result) => total + result.count, 0),
        overlapping: sleep.length - sleepToAdd.length,
      });

      await tx.importBatch.update({
        where: { id: batch.id },
        data: {
          status: 'COMPLETED',
          rowsImported: summary.rowsImported,
          rowsDuplicate: summary.rowsDuplicate,
          finishedAt: new Date(),
        },
      });
      return { batchId: batch.id, imported: summary.rowsImported, summary };
    },
    { maxWait: 10_000, timeout: COMMIT_TIMEOUT_MS },
  );
}

/**
 * Remove an entire import batch and every record it created.
 *
 * Each importable record type carries its `importBatchId`, so this covers all
 * of them — a partial undo that silently left rows behind would contradict
 * what the interface promises the user.
 */
export async function undoImport(userId: string, batchId: string): Promise<number> {
  const batch = await prisma.importBatch.findFirst({
    where: { id: batchId, userId },
    select: { id: true },
  });
  if (!batch) return 0;

  const where = { userId, importBatchId: batch.id };
  const results = await prisma.$transaction([
    prisma.glucoseReading.deleteMany({ where }),
    prisma.meal.deleteMany({ where }),
    prisma.medicationEvent.deleteMany({ where }),
    prisma.exerciseSession.deleteMany({ where }),
    prisma.sleepSession.deleteMany({ where }),
    prisma.weightMeasurement.deleteMany({ where }),
    prisma.bloodPressureMeasurement.deleteMany({ where }),
    prisma.noteEntry.deleteMany({ where }),
  ]);
  await prisma.importBatch.delete({ where: { id: batch.id } });
  return results.reduce((total, result) => total + result.count, 0);
}
