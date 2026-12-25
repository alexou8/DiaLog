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
import {
  DETAIL_FIELDS,
  type KeyedRecord,
  type RecordDetails,
  type SleepSpan,
} from '@/lib/import/dedupe';
import {
  planImport,
  readImportFile,
  type PreparedImport,
  type ReadImport,
} from '@/lib/import/pipeline';
import type { ImportSummary } from '@/lib/import/summary';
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
  return plan(params.userId, await readImportFile(params), prisma);
}

/** Compares a read file with what the person has stored right now. */
async function plan(
  userId: string,
  read: ReadImport,
  db: Prisma.TransactionClient,
): Promise<PreparedImport> {
  const stored = await storedMatches(userId, read.keyed, db);
  return planImport(read, stored, await storedSleepDuring(userId, read.keyed, db));
}

/** Stored sleep that could overlap any in the file, however either was entered. */
async function storedSleepDuring(
  userId: string,
  keyed: readonly KeyedRecord[],
  db: Prisma.TransactionClient,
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
 * Look up which of these records the user already has, with the details their
 * key does not cover.
 *
 * Only the keys present in the file are queried (`dedupeKey IN (...)`, in
 * chunks, against the `@@unique([userId, dedupeKey])` index). This used to
 * fetch every key the user had ever stored, per kind — about 15 MB and 200k
 * rows for two years of CGM data, on every analyse and again on commit.
 * `createMany({ skipDuplicates })` at commit remains the backstop for a key
 * written concurrently after this lookup.
 */
async function storedMatches(
  userId: string,
  keyed: readonly KeyedRecord[],
  db: Prisma.TransactionClient,
): Promise<Map<string, RecordDetails>> {
  const keysByKind = new Map<NormalizedRecord['kind'], Set<string>>();
  for (const { record, dedupeKey } of keyed) {
    let set = keysByKind.get(record.kind);
    if (!set) {
      set = new Set();
      keysByKind.set(record.kind, set);
    }
    set.add(dedupeKey);
  }

  const stored = new Map<string, RecordDetails>();
  for (const [kind, keys] of keysByKind) {
    const all = [...keys];
    for (let i = 0; i < all.length; i += DEDUPE_LOOKUP_CHUNK) {
      const chunk = all.slice(i, i + DEDUPE_LOOKUP_CHUNK);
      for (const { dedupeKey, ...details } of await findStored(kind, userId, chunk, db)) {
        stored.set(dedupeKey, details);
      }
    }
  }
  return stored;
}

function findStored(
  kind: NormalizedRecord['kind'],
  userId: string,
  keys: string[],
  db: Prisma.TransactionClient,
): Promise<({ dedupeKey: string } & RecordDetails)[]> {
  const where = { userId, dedupeKey: { in: keys } };
  const columns = <K extends NormalizedRecord['kind']>(of: K) =>
    ({
      dedupeKey: true,
      ...Object.fromEntries(DETAIL_FIELDS[of].map((name) => [name, true])),
    }) as { dedupeKey: true } & Record<(typeof DETAIL_FIELDS)[K][number], true>;
  switch (kind) {
    case 'glucose':
      return db.glucoseReading.findMany({ where, select: columns('glucose') });
    case 'meal':
      return db.meal.findMany({ where, select: columns('meal') });
    case 'medication':
      return db.medicationEvent.findMany({ where, select: columns('medication') });
    case 'exercise':
      return db.exerciseSession.findMany({ where, select: columns('exercise') });
    case 'sleep':
      return db.sleepSession.findMany({ where, select: columns('sleep') });
    case 'weight':
      return db.weightMeasurement.findMany({ where, select: columns('weight') });
    case 'bloodPressure':
      return db.bloodPressureMeasurement.findMany({ where, select: columns('bloodPressure') });
    case 'note':
      return db.noteEntry.findMany({ where, select: columns('note') });
  }
}

/** Long enough for years of CGM readings, whose inserts are the slow part. */
const COMMIT_TIMEOUT_MS = 120_000;

/**
 * One import or undo at a time per person. Without it, two imports compared
 * with the same history would both store a night, because Postgres has no
 * unique key for "overlaps". Rows that only refer to the user are not held up.
 */
async function lockImports(tx: Prisma.TransactionClient, userId: string): Promise<void> {
  await tx.$queryRaw`SELECT 1 FROM "User" WHERE "id" = ${userId} FOR NO KEY UPDATE`;
}

/**
 * Write a prepared import, recording the batch so it can be traced or undone.
 *
 * The file is compared with the stored records again under the lock, and that
 * comparison is what is saved and reported: the one the person was shown may be
 * out of date. The batch is created in the same transaction as its records, so
 * it can never be seen, or undone, without them.
 */
export async function commitImport(params: {
  userId: string;
  filename: string;
  mimeType: string;
  byteSize: number;
  prepared: PreparedImport;
}): Promise<{ batchId: string; imported: number; summary: ImportSummary }> {
  return prisma.$transaction(
    async (tx) => {
      await lockImports(tx, params.userId);
      return save(tx, params, await plan(params.userId, params.prepared.read, tx));
    },
    { maxWait: 10_000, timeout: COMMIT_TIMEOUT_MS },
  );
}

async function save(
  tx: Prisma.TransactionClient,
  params: { userId: string; filename: string; mimeType: string; byteSize: number },
  prepared: PreparedImport,
): Promise<{ batchId: string; imported: number; summary: ImportSummary }> {
  const source: DataSource = 'IMPORT';

  const batch = await tx.importBatch.create({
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

  // `skipDuplicates` covers a record typed in by hand since the comparison
  // above, which must not fail the whole batch.
  const results = [
    await tx.glucoseReading.createMany({ data: glucose, skipDuplicates: true }),
    await tx.meal.createMany({ data: meals, skipDuplicates: true }),
    await tx.medicationEvent.createMany({ data: medications, skipDuplicates: true }),
    await tx.exerciseSession.createMany({ data: exercise, skipDuplicates: true }),
    await tx.sleepSession.createMany({ data: sleep, skipDuplicates: true }),
    await tx.weightMeasurement.createMany({ data: weight, skipDuplicates: true }),
    await tx.bloodPressureMeasurement.createMany({ data: bloodPressure, skipDuplicates: true }),
    await tx.noteEntry.createMany({ data: notes, skipDuplicates: true }),
  ];
  const imported = results.reduce((total, result) => total + result.count, 0);
  const summary: ImportSummary = {
    ...prepared.summary,
    rowsImported: imported,
    rowsDuplicate: prepared.summary.rowsDuplicate + (prepared.fresh.length - imported),
  };

  await tx.importBatch.update({
    where: { id: batch.id },
    data: {
      status: 'COMPLETED',
      rowsImported: summary.rowsImported,
      rowsDuplicate: summary.rowsDuplicate,
      finishedAt: new Date(),
    },
  });
  return { batchId: batch.id, imported, summary };
}

/**
 * Remove an entire import batch and every record it created.
 *
 * Each importable record type carries its `importBatchId`, so this covers all
 * of them — a partial undo that silently left rows behind would contradict
 * what the interface promises the user.
 */
export async function undoImport(userId: string, batchId: string): Promise<number> {
  return prisma.$transaction(
    async (tx) => {
      await lockImports(tx, userId);
      const batch = await tx.importBatch.findFirst({
        where: { id: batchId, userId },
        select: { id: true },
      });
      if (!batch) return 0;

      const where = { userId, importBatchId: batch.id };
      const results = [
        await tx.glucoseReading.deleteMany({ where }),
        await tx.meal.deleteMany({ where }),
        await tx.medicationEvent.deleteMany({ where }),
        await tx.exerciseSession.deleteMany({ where }),
        await tx.sleepSession.deleteMany({ where }),
        await tx.weightMeasurement.deleteMany({ where }),
        await tx.bloodPressureMeasurement.deleteMany({ where }),
        await tx.noteEntry.deleteMany({ where }),
      ];
      await tx.importBatch.delete({ where: { id: batch.id } });
      return results.reduce((total, result) => total + result.count, 0);
    },
    { maxWait: 10_000, timeout: COMMIT_TIMEOUT_MS },
  );
}
