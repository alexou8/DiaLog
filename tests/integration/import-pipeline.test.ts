import { readFileSync } from 'node:fs';
import path from 'node:path';
import { afterAll, describe, expect, it, vi } from 'vitest';
import {
  commitImport,
  ImportError,
  prepareImport,
  undoImport,
} from '@/lib/services/import-service';
import { deleteAllHealthData } from '@/lib/db/health-records';
import { dedupeKey } from '@/lib/domain/dedupe';
import {
  prisma,
  createTestUser,
  deleteTestUser,
  toArrayBuffer,
  type SeededUser,
} from './test-helpers';

const createdUserIds: string[] = [];

afterAll(async () => {
  for (const id of createdUserIds) await deleteTestUser(id);
});

function readBytes(relPath: string): ArrayBuffer {
  const buf = readFileSync(path.join(process.cwd(), relPath));
  return toArrayBuffer(buf);
}

async function newUser(label: string): Promise<SeededUser> {
  const seeded = await createTestUser(label);
  createdUserIds.push(seeded.user.id);
  return seeded;
}

describe('end-to-end import: ml/data sample files', () => {
  it('imports ml/data/sample_logs.csv with correct sourcing, batch counts and provenance', async () => {
    const { user } = await newUser('import-logs');
    const bytes = readBytes('ml/data/sample_logs.csv');
    const prepared = await prepareImport({
      userId: user.id,
      filename: 'sample_logs.csv',
      mimeType: 'text/csv',
      bytes,
      timezone: 'UTC',
    });
    expect(prepared.connectorId).toBe('dialog-legacy');
    expect(prepared.summary.rowsImported).toBeGreaterThan(0);

    const { batchId, imported } = await commitImport({
      userId: user.id,
      filename: 'sample_logs.csv',
      mimeType: 'text/csv',
      byteSize: bytes.byteLength,
      prepared,
    });
    expect(imported).toBe(prepared.summary.rowsImported);

    const batch = await prisma.importBatch.findUniqueOrThrow({ where: { id: batchId } });
    expect(batch.status).toBe('COMPLETED');
    expect(batch.rowsImported).toBe(imported);
    expect(batch.rowsTotal).toBe(prepared.summary.rowsTotal);

    const rows = await prisma.glucoseReading.findMany({
      where: { userId: user.id, importBatchId: batchId },
    });
    expect(rows.length).toBeGreaterThan(0);
    for (const row of rows) {
      expect(row.source).toBe('IMPORT');
      expect(row.rawPayload).not.toBeNull();
    }

    const meds = await prisma.medicationEvent.findMany({
      where: { userId: user.id, source: 'IMPORT' },
    });
    expect(meds.length).toBeGreaterThan(0);
    const meals = await prisma.meal.findMany({ where: { userId: user.id, source: 'IMPORT' } });
    expect(meals.length).toBeGreaterThan(0);
  });

  it('imports ml/data/sample_glucose_data.csv (wide format) with correct sourcing', async () => {
    const { user } = await newUser('import-wide');
    const bytes = readBytes('ml/data/sample_glucose_data.csv');
    const prepared = await prepareImport({
      userId: user.id,
      filename: 'sample_glucose_data.csv',
      mimeType: 'text/csv',
      bytes,
      timezone: 'UTC',
    });
    expect(prepared.connectorId).toBe('dialog-legacy');

    const { batchId, imported } = await commitImport({
      userId: user.id,
      filename: 'sample_glucose_data.csv',
      mimeType: 'text/csv',
      byteSize: bytes.byteLength,
      prepared,
    });
    expect(imported).toBeGreaterThan(0);
    const glucoseRows = await prisma.glucoseReading.count({
      where: { userId: user.id, importBatchId: batchId, source: 'IMPORT' },
    });
    expect(glucoseRows).toBeGreaterThan(0);
  });
});

describe('re-importing the same file', () => {
  it('adds zero rows the second time and reports duplicates; total row count is unchanged', async () => {
    const { user } = await newUser('import-twice');
    const bytes = readBytes('ml/data/sample_logs.csv');

    const first = await prepareImport({
      userId: user.id,
      filename: 'sample_logs.csv',
      mimeType: 'text/csv',
      bytes,
      timezone: 'UTC',
    });
    const firstCommit = await commitImport({
      userId: user.id,
      filename: 'sample_logs.csv',
      mimeType: 'text/csv',
      byteSize: bytes.byteLength,
      prepared: first,
    });
    const countAfterFirst = await prisma.glucoseReading.count({ where: { userId: user.id } });
    expect(firstCommit.imported).toBeGreaterThan(0);

    const second = await prepareImport({
      userId: user.id,
      filename: 'sample_logs.csv',
      mimeType: 'text/csv',
      bytes,
      timezone: 'UTC',
    });
    expect(second.summary.rowsImported).toBe(0);
    expect(second.summary.rowsDuplicate).toBe(first.summary.rowsImported);

    const secondCommit = await commitImport({
      userId: user.id,
      filename: 'sample_logs.csv',
      mimeType: 'text/csv',
      byteSize: bytes.byteLength,
      prepared: second,
    });
    expect(secondCommit.imported).toBe(0);

    const countAfterSecond = await prisma.glucoseReading.count({ where: { userId: user.id } });
    expect(countAfterSecond).toBe(countAfterFirst);
  });
});

describe('malformed and all-invalid files', () => {
  it('fails gracefully (ImportError) for a corrupt/unrecognisable file, without writing anything', async () => {
    const { user } = await newUser('import-corrupt');
    const bytes = readBytes('tests/fixtures/integration/broken.json');
    await expect(
      prepareImport({
        userId: user.id,
        filename: 'broken.json',
        mimeType: 'application/json',
        bytes,
        timezone: 'UTC',
      }),
    ).rejects.toBeInstanceOf(ImportError);

    expect(await prisma.importBatch.count({ where: { userId: user.id } })).toBe(0);
    expect(await prisma.glucoseReading.count({ where: { userId: user.id } })).toBe(0);
  });

  it('rejects a file whose layout no connector recognises, without writing anything', async () => {
    const { user } = await newUser('import-unrecognised');
    const garbage = Buffer.from(
      'this is just some prose, not tabular health data at all\nmore prose here\n',
      'utf8',
    );
    const bytes = toArrayBuffer(garbage);
    await expect(
      prepareImport({
        userId: user.id,
        filename: 'notes.csv',
        mimeType: 'text/csv',
        bytes,
        timezone: 'UTC',
      }),
    ).rejects.toBeInstanceOf(ImportError);
    expect(await prisma.importBatch.count({ where: { userId: user.id } })).toBe(0);
  });

  it('a file where every row is invalid parses with zero fresh records and every row recorded as an issue — never a partial silent write', async () => {
    const { user } = await newUser('import-all-invalid');
    const bytes = readBytes('tests/fixtures/integration/all-invalid.csv');
    const prepared = await prepareImport({
      userId: user.id,
      filename: 'all-invalid.csv',
      mimeType: 'text/csv',
      bytes,
      timezone: 'UTC',
    });
    expect(prepared.fresh).toHaveLength(0);
    expect(prepared.summary.rowsImported).toBe(0);
    expect(prepared.summary.rowsRejected).toBe(prepared.summary.rowsTotal);
    expect(prepared.summary.issueGroups.length).toBeGreaterThan(0);

    const { batchId, imported } = await commitImport({
      userId: user.id,
      filename: 'all-invalid.csv',
      mimeType: 'text/csv',
      byteSize: bytes.byteLength,
      prepared,
    });
    expect(imported).toBe(0);
    expect(await prisma.glucoseReading.count({ where: { userId: user.id } })).toBe(0);
    const batch = await prisma.importBatch.findUniqueOrThrow({ where: { id: batchId } });
    expect(batch.status).toBe('COMPLETED');
    expect(batch.rowsImported).toBe(0);
    const issues = await prisma.importIssue.findMany({ where: { batchId } });
    expect(issues.length).toBeGreaterThan(0);
  });
});

describe('mmol/L file is converted to mg/dL on storage', () => {
  it('stores canonical mg/dL values converted from the mmol/L source file', async () => {
    const { user } = await newUser('import-mmol');
    const bytes = readBytes('tests/fixtures/integration/mmol-readings.csv');
    const prepared = await prepareImport({
      userId: user.id,
      filename: 'mmol-readings.csv',
      mimeType: 'text/csv',
      bytes,
      timezone: 'UTC',
    });
    expect(prepared.summary.detectedUnit).toBe('MMOLL');
    expect(prepared.fresh).toHaveLength(3);

    await commitImport({
      userId: user.id,
      filename: 'mmol-readings.csv',
      mimeType: 'text/csv',
      byteSize: bytes.byteLength,
      prepared,
    });

    const rows = await prisma.glucoseReading.findMany({
      where: { userId: user.id },
      orderBy: { takenAt: 'asc' },
    });
    expect(rows).toHaveLength(3);
    // 5.5 mmol/L * 18.0182 ≈ 99.1 mg/dL — stored value must be the converted mg/dL, not the raw 5.5.
    expect(rows[0]?.valueMgdl).toBeGreaterThan(90);
    expect(rows[0]?.valueMgdl).toBeLessThan(110);
    expect(rows[0]?.valueMgdl).toBeCloseTo(5.5 * 18.0182, 1);
    expect(rows[1]?.valueMgdl).toBeCloseTo(7.2 * 18.0182, 1);
    expect(rows[2]?.valueMgdl).toBeCloseTo(9.8 * 18.0182, 1);
  });
});

describe('undoImport', () => {
  it("removes exactly the batch's rows and nothing else, including nothing belonging to another user", async () => {
    const { user: owner } = await newUser('undo-owner');
    const { user: other } = await newUser('undo-other');

    // A pre-existing manual row for the owner that must survive the undo.
    await prisma.glucoseReading.create({
      data: { userId: owner.id, takenAt: new Date(), valueMgdl: 111, dedupeKey: 'undo-manual' },
    });
    // Another user's data that must never be touched by this undo.
    await prisma.glucoseReading.create({
      data: {
        userId: other.id,
        takenAt: new Date(),
        valueMgdl: 222,
        dedupeKey: 'undo-other-manual',
      },
    });

    // A pure-glucose fixture (no meals/medications) so "imported" and "removed"
    // are directly comparable — see the mixed-batch test below for the gap
    // where that is NOT true.
    const bytes = readBytes('tests/fixtures/integration/mmol-readings.csv');
    const prepared = await prepareImport({
      userId: owner.id,
      filename: 'mmol-readings.csv',
      mimeType: 'text/csv',
      bytes,
      timezone: 'UTC',
    });
    const { batchId, imported } = await commitImport({
      userId: owner.id,
      filename: 'mmol-readings.csv',
      mimeType: 'text/csv',
      byteSize: bytes.byteLength,
      prepared,
    });
    expect(imported).toBe(3);

    const removed = await undoImport(owner.id, batchId);
    expect(removed).toBe(imported);

    expect(await prisma.importBatch.findUnique({ where: { id: batchId } })).toBeNull();
    expect(
      await prisma.glucoseReading.count({ where: { userId: owner.id, importBatchId: batchId } }),
    ).toBe(0);

    // The pre-existing manual row for the owner survives.
    expect(await prisma.glucoseReading.count({ where: { userId: owner.id, valueMgdl: 111 } })).toBe(
      1,
    );
    // The other user's row is completely untouched.
    expect(await prisma.glucoseReading.count({ where: { userId: other.id, valueMgdl: 222 } })).toBe(
      1,
    );
  });

  it('undoImport for a batch owned by someone else does nothing and returns 0', async () => {
    const { user: owner } = await newUser('undo-owner-2');
    const { user: attacker } = await newUser('undo-attacker');

    const bytes = readBytes('tests/fixtures/integration/mmol-readings.csv');
    const prepared = await prepareImport({
      userId: owner.id,
      filename: 'mmol-readings.csv',
      mimeType: 'text/csv',
      bytes,
      timezone: 'UTC',
    });
    const { batchId, imported } = await commitImport({
      userId: owner.id,
      filename: 'mmol-readings.csv',
      mimeType: 'text/csv',
      byteSize: bytes.byteLength,
      prepared,
    });
    expect(imported).toBe(3);

    const removedByAttacker = await undoImport(attacker.id, batchId);
    expect(removedByAttacker).toBe(0);
    expect(await prisma.importBatch.findUnique({ where: { id: batchId } })).not.toBeNull();
    expect(
      await prisma.glucoseReading.count({ where: { userId: owner.id, importBatchId: batchId } }),
    ).toBe(imported);
  });

  // undoImport once deleted only glucose and meals, leaving imported medication
  // rows behind with nothing to trace them back to the file.
  it('undoImport removes every record type the batch created, not only glucose and meals', async () => {
    const { user: owner } = await newUser('undo-mixed-batch');

    const bytes = readBytes('ml/data/sample_logs.csv');
    const prepared = await prepareImport({
      userId: owner.id,
      filename: 'sample_logs.csv',
      mimeType: 'text/csv',
      bytes,
      timezone: 'UTC',
    });
    const { batchId, imported } = await commitImport({
      userId: owner.id,
      filename: 'sample_logs.csv',
      mimeType: 'text/csv',
      byteSize: bytes.byteLength,
      prepared,
    });

    // sample_logs.csv mixes glucose, meal and medication rows.
    const medsFromThisImport = await prisma.medicationEvent.count({
      where: { userId: owner.id, importBatchId: batchId },
    });
    expect(medsFromThisImport).toBeGreaterThan(0);

    const removed = await undoImport(owner.id, batchId);

    expect(await prisma.importBatch.findUnique({ where: { id: batchId } })).toBeNull();
    expect(await prisma.glucoseReading.count({ where: { userId: owner.id } })).toBe(0);
    expect(await prisma.meal.count({ where: { userId: owner.id } })).toBe(0);
    expect(await prisma.medicationEvent.count({ where: { userId: owner.id } })).toBe(0);
    // Everything the import wrote is accounted for in the returned count.
    expect(removed).toBe(imported);
  });

  it('never stores a night twice when two Apple Health exports overlap', async () => {
    const { user } = await newUser('import-sleep-overlap');
    const { user: other } = await newUser('import-sleep-overlap-other');
    const stage = (start: string, end: string) =>
      `<Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="Watch" startDate="${start} +0000" endDate="${end} +0000" value="HKCategoryValueSleepAnalysisAsleepCore"/>`;
    const importing = async (userId: string, filename: string, rows: string[]) => {
      const bytes = Buffer.from(
        `<?xml version="1.0" encoding="UTF-8"?><HealthData locale="en_CA">${rows.join('')}</HealthData>`,
      );
      const file = {
        userId,
        filename,
        mimeType: 'application/xml',
        bytes: new Uint8Array(bytes).buffer,
        timezone: 'UTC',
      };
      const prepared = await prepareImport(file);
      const { batchId } = await commitImport({ ...file, byteSize: bytes.byteLength, prepared });
      return { batchId, summary: prepared.summary };
    };
    const nights = (userId: string) =>
      prisma.sleepSession.findMany({
        where: { userId },
        orderBy: { takenAt: 'asc' },
        select: { takenAt: true, durationMin: true },
      });

    // Exported in the middle of the night, then again the next evening.
    const firstHalf = stage('2026-01-10 23:00:00', '2026-01-11 03:00:00');
    const secondHalf = stage('2026-01-11 03:00:00', '2026-01-11 07:00:00');
    const nextNight = stage('2026-01-11 23:30:00', '2026-01-12 06:30:00');
    const early = await importing(user.id, 'early.xml', [firstHalf]);
    const late = await importing(user.id, 'late.xml', [firstHalf, secondHalf, nextNight]);

    expect((await nights(user.id)).map((n) => n.durationMin)).toEqual([240, 420]);
    expect(late.summary).toMatchObject({ rowsImported: 1, rowsDuplicate: 1, rowsOverlapping: 1 });
    expect(late.summary.warnings.join(' ')).toMatch(/overlaps? sleep .* already in DiaLog/);

    // What the notice says to do, done: the fuller night takes its place.
    await undoImport(user.id, early.batchId);
    await importing(user.id, 'late.xml', [firstHalf, secondHalf, nextNight]);
    expect((await nights(user.id)).map((n) => n.durationMin)).toEqual([480, 420]);

    // An older, shorter export adds nothing over the fuller one either.
    await importing(user.id, 'early.xml', [firstHalf]);
    expect(await nights(user.id)).toHaveLength(2);

    // Someone else's nights have no say in it.
    const theirs = await importing(other.id, 'early.xml', [firstHalf]);
    expect(theirs.summary).toMatchObject({ rowsImported: 1, rowsOverlapping: 0 });
  });

  it('stores a night once when two overlapping files are saved at the same moment', async () => {
    const night = (end: string) =>
      Buffer.from(
        JSON.stringify([
          {
            type: 'sleep',
            timestamp: '2026-01-10T23:00:00Z',
            endedAt: end,
            // Different lengths, so different keys: the database alone would keep both.
            durationMin: (Date.parse(end) - Date.parse('2026-01-10T23:00:00Z')) / 60_000,
          },
        ]),
      );
    for (let round = 0; round < 5; round++) {
      const { user } = await newUser(`import-sleep-race-${round}`);
      const files = await Promise.all(
        ['2026-01-11T03:00:00Z', '2026-01-11T07:00:00Z'].map(async (end, i) => {
          const bytes = new Uint8Array(night(end)).buffer;
          const file = {
            userId: user.id,
            filename: `night-${i}.json`,
            mimeType: 'application/json',
            bytes,
            timezone: 'UTC',
          };
          return { ...file, byteSize: bytes.byteLength, prepared: await prepareImport(file) };
        }),
      );
      // Both were checked against an empty history, so both expect to be added.
      for (const { prepared } of files) expect(prepared.summary.rowsImported).toBe(1);
      const results = await Promise.all(files.map(commitImport));
      expect(await prisma.sleepSession.count({ where: { userId: user.id } })).toBe(1);

      // The one that lost says so, to the person and in the import history.
      expect(results.map((r) => r.imported).sort()).toEqual([0, 1]);
      const lost = results.find((r) => r.imported === 0)!;
      expect(lost.summary).toMatchObject({ rowsImported: 0, rowsDuplicate: 1, rowsOverlapping: 1 });
      expect(lost.summary.warnings.join(' ')).toMatch(/overlaps sleep .* already in DiaLog/);
      expect(
        await prisma.importBatch.findUniqueOrThrow({ where: { id: lost.batchId } }),
      ).toMatchObject({ rowsImported: 0, rowsDuplicate: 1, status: 'COMPLETED' });
    }
  });

  it('cannot be undone part-way through, so nothing is left without its import', async () => {
    const { user } = await newUser('import-undo-race');
    const bytes = new Uint8Array(
      Buffer.from(
        JSON.stringify([
          { type: 'glucose', timestamp: '2026-01-10T08:00:00Z', value: 120, unit: 'mg/dL' },
          {
            type: 'sleep',
            timestamp: '2026-01-10T23:00:00Z',
            endedAt: '2026-01-11T07:00:00Z',
            durationMin: 480,
          },
        ]),
      ),
    ).buffer;
    const file = {
      userId: user.id,
      filename: 'race.json',
      mimeType: 'application/json',
      bytes,
      timezone: 'UTC',
    };
    const prepared = await prepareImport(file);
    expect(prepared.summary.rowsImported).toBe(2);

    // Hold the person's import lock, so the import stops part-way.
    let release = () => {};
    const held = new Promise<void>((resolve) => (release = resolve));
    let locked = () => {};
    const isLocked = new Promise<void>((resolve) => (locked = resolve));
    const holder = prisma.$transaction(async (tx) => {
      await tx.$queryRaw`SELECT 1 FROM "User" WHERE "id" = ${user.id} FOR NO KEY UPDATE`;
      locked();
      await held;
    });
    await isLocked;
    const saving = commitImport({ ...file, byteSize: bytes.byteLength, prepared });
    try {
      await vi.waitFor(async () => {
        const [row] = await prisma.$queryRaw<{ waiting: bigint }[]>`
          SELECT count(*) AS waiting FROM pg_stat_activity
          WHERE datname = current_database() AND wait_event_type = 'Lock'`;
        expect(Number(row!.waiting)).toBeGreaterThan(0);
      }, 5_000);
      expect(await prisma.importBatch.findMany({ where: { userId: user.id } })).toEqual([]);
    } finally {
      release();
    }
    await holder;
    const { batchId } = await saving;

    // Two undos at once: one removes everything, the other finds nothing.
    const removed = await Promise.all([undoImport(user.id, batchId), undoImport(user.id, batchId)]);
    expect(removed.sort()).toEqual([0, 2]);
    expect(await prisma.glucoseReading.count({ where: { userId: user.id } })).toBe(0);
    expect(await prisma.sleepSession.count({ where: { userId: user.id } })).toBe(0);
  });

  it('leaves nothing behind when all records are deleted while an import is saving', async () => {
    const { user } = await newUser('import-erase-race');
    let release = () => {};
    const held = new Promise<void>((resolve) => (release = resolve));
    let written = () => {};
    const isWritten = new Promise<void>((resolve) => (written = resolve));
    // An import that has its lock and its rows, and has not committed yet.
    const importing = prisma.$transaction(async (tx) => {
      await tx.$queryRaw`SELECT 1 FROM "User" WHERE "id" = ${user.id} FOR NO KEY UPDATE`;
      const batch = await tx.importBatch.create({
        data: {
          userId: user.id,
          connectorId: 'generic-json',
          connectorName: 'JSON',
          filename: 'race.json',
          mimeType: 'application/json',
          byteSize: 1,
        },
      });
      await tx.glucoseReading.create({
        data: {
          userId: user.id,
          takenAt: new Date('2026-01-10T08:00:00Z'),
          valueMgdl: 120,
          source: 'IMPORT',
          importBatchId: batch.id,
          dedupeKey: 'erase-race',
        },
      });
      written();
      await held;
    });
    await Promise.race([isWritten, importing]);
    let erased = false;
    const erasing = deleteAllHealthData(user.id).then((removed) => {
      erased = true;
      return removed;
    });
    try {
      await vi.waitFor(async () => {
        const [row] = await prisma.$queryRaw<{ waiting: bigint }[]>`
          SELECT count(*) AS waiting FROM pg_stat_activity
          WHERE datname = current_database() AND wait_event_type = 'Lock'`;
        expect(erased || Number(row!.waiting) > 0).toBe(true);
      }, 5_000);
    } finally {
      release();
    }
    await importing;
    expect(await erasing).toMatchObject({ glucose: 1, importBatches: 1 });
    expect(await prisma.glucoseReading.count({ where: { userId: user.id } })).toBe(0);
  });

  it('chooses again within the file when another import has taken the longer night', async () => {
    const { user } = await newUser('import-reselect');
    const prepare = async (filename: string, spans: [string, string][]) => {
      const bytes = new Uint8Array(
        Buffer.from(
          JSON.stringify(
            spans.map(([timestamp, endedAt]) => ({
              type: 'sleep',
              timestamp,
              endedAt,
              durationMin: (Date.parse(endedAt) - Date.parse(timestamp)) / 60_000,
            })),
          ),
        ),
      ).buffer;
      const file = {
        userId: user.id,
        filename,
        mimeType: 'application/json',
        bytes,
        timezone: 'UTC',
      };
      return { ...file, byteSize: bytes.byteLength, prepared: await prepareImport(file) };
    };
    const first = await prepare('two.json', [
      ['2026-01-10T22:00:00Z', '2026-01-11T06:00:00Z'],
      ['2026-01-11T04:00:00Z', '2026-01-11T07:00:00Z'],
    ]);
    expect(first.prepared.summary).toMatchObject({ rowsImported: 1, rowsOverlapping: 0 });
    await commitImport(
      await prepare('other.json', [['2026-01-10T22:00:00Z', '2026-01-11T03:00:00Z']]),
    );

    const { imported, summary } = await commitImport(first);
    expect(imported).toBe(1);
    expect(summary).toMatchObject({ rowsImported: 1, rowsDuplicate: 1, rowsOverlapping: 1 });
    expect(summary.warnings.join(' ')).not.toMatch(/longer/);
    const stored = await prisma.sleepSession.findMany({
      where: { userId: user.id },
      orderBy: { takenAt: 'asc' },
    });
    expect(stored.map((s) => s.endedAt.toISOString())).toEqual([
      '2026-01-11T03:00:00.000Z',
      '2026-01-11T07:00:00.000Z',
    ]);
  });

  it('stores Omron blood pressure as blood pressure, once, and undoes it', async () => {
    const { user: owner } = await newUser('import-omron');
    const { user: other } = await newUser('import-omron-other');
    // Typed in by hand before the file was imported: the same reading, so the
    // file must not add it again and undoing the file must not remove it.
    const takenAt = new Date('2026-01-20T08:00:00Z');
    await prisma.bloodPressureMeasurement.create({
      data: {
        userId: owner.id,
        takenAt,
        systolic: 120,
        diastolic: 80,
        dedupeKey: dedupeKey({ type: 'bp', takenAt, value: 120, discriminator: '80' }),
      },
    });

    const bytes = readBytes('tests/fixtures/import/omron.csv');
    const file = {
      filename: 'omron.csv',
      mimeType: 'text/csv',
      bytes,
      timezone: 'UTC',
    };
    const prepared = await prepareImport({ userId: owner.id, ...file });
    expect(prepared.connectorId).toBe('omron');
    expect(prepared.summary).toMatchObject({ rowsImported: 1, rowsDuplicate: 1, rowsRejected: 0 });
    // The stored reading has no pulse and the file does, so it is not "already
    // in DiaLog" in full.
    expect(prepared.summary.rowsWithUnstoredDetails).toBe(1);
    expect(prepared.summary.warnings.join(' ')).toMatch(/such as a pulse/);

    const { batchId, imported } = await commitImport({
      userId: owner.id,
      filename: file.filename,
      mimeType: file.mimeType,
      byteSize: bytes.byteLength,
      prepared,
    });
    expect(imported).toBe(1);
    expect(await prisma.noteEntry.count({ where: { userId: owner.id } })).toBe(0);
    const stored = await prisma.bloodPressureMeasurement.findFirstOrThrow({
      where: { userId: owner.id, importBatchId: batchId },
    });
    expect(stored).toMatchObject({ systolic: 118, diastolic: 78, pulse: 70, source: 'IMPORT' });

    // Someone else's undo of this batch changes nothing.
    expect(await undoImport(other.id, batchId)).toBe(0);
    expect(await prisma.bloodPressureMeasurement.count({ where: { userId: owner.id } })).toBe(2);

    expect(await undoImport(owner.id, batchId)).toBe(1);
    const left = await prisma.bloodPressureMeasurement.findMany({ where: { userId: owner.id } });
    expect(left.map((r) => r.systolic)).toEqual([120]);
  });
});
