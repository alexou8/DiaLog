/**
 * The import pipeline without a database: file → connector → normalised,
 * keyed records → what would be added.
 *
 * Split out of `lib/services/import-service.ts` so the public demo runs the
 * very code the product runs. The service supplies the two things that need a
 * database — which keys the user already has, and the write.
 */
import { isValidTimeZone } from '@/lib/domain/time';
import { detectConnector } from './connectors/registry';
import {
  countUnstoredDetails,
  dedupeKeyedRecords,
  keyRecord,
  setAsideOverlappingSleep,
  type KeyedRecord,
  type RecordDetails,
  type SleepSpan,
} from './dedupe';
import { ImportLimitError, MAX_IMPORT_BYTES, fileTooLargeMessage } from './limits';
import { enforceStorageConstraints } from './normalize';
import { parseFile } from './parse';
import { buildImportSummary, type ImportSummary } from './summary';
import type { NormalizedRecord, ParseResult } from './types';

export interface PreparedImport {
  connectorId: string;
  connectorName: string;
  summary: ImportSummary;
  fresh: KeyedRecord[];
  /** A handful of records shown to the user as a preview before committing. */
  preview: NormalizedRecord[];
  /** The file itself, so that saving can compare it with the records of that moment. */
  read: ReadImport;
}

export class ImportError extends Error {}

/** A file that has been read and keyed, but not yet compared with stored records. */
export interface ReadImport {
  connectorId: string;
  connectorName: string;
  parseResult: ParseResult;
  keyed: KeyedRecord[];
}

/** Parse, recognise and normalise one file. Throws `ImportError` with user-facing copy. */
export async function readImportFile(params: {
  filename: string;
  mimeType: string;
  bytes: ArrayBuffer;
  timezone: string;
  /** Reference "now" for future-timestamp rejection. Defaults to the real one. */
  now?: Date;
}): Promise<ReadImport> {
  if (params.bytes.byteLength === 0) {
    throw new ImportError(
      'That file is empty. Please check you exported the right file and try again.',
    );
  }
  if (params.bytes.byteLength > MAX_IMPORT_BYTES) {
    throw new ImportError(fileTooLargeMessage());
  }
  // Checked here rather than per row: an unrecognised zone used to be read
  // silently as UTC, shifting every imported reading by the zone's offset.
  if (!isValidTimeZone(params.timezone)) {
    throw new ImportError(
      'Your time zone setting is not recognised, so imported times could not be placed correctly. Please choose your time zone again in Settings, then retry the import.',
    );
  }

  let parsedFile;
  try {
    parsedFile = await parseFile(params.filename, params.mimeType, Buffer.from(params.bytes));
  } catch (error) {
    throw importErrorFor(error);
  }

  const detection = detectConnector(parsedFile);
  if (!detection) {
    throw new ImportError(
      'DiaLog could not recognise the layout of that file. The supported formats are listed on this page. A plain CSV with a date column and a glucose column always works.',
    );
  }

  // The backstop runs on every connector's output, so no connector can send a
  // value Prisma or Postgres would refuse (which fails the whole commit).
  const parseResult = enforceStorageConstraints(
    await detection.connector.parse(parsedFile, {
      timezone: params.timezone,
      now: params.now,
    }),
  );

  return {
    connectorId: detection.connector.id,
    connectorName: detection.connector.name,
    parseResult,
    keyed: parseResult.records.map(keyRecord),
  };
}

/**
 * Split a read file into new records and ones already stored. `stored` has the
 * details of each saved record that matches one in the file, by its key.
 */
export function planImport(
  read: ReadImport,
  stored: ReadonlyMap<string, RecordDetails>,
  storedSleep: readonly SleepSpan[] = [],
): PreparedImport {
  const byKey = dedupeKeyedRecords(read.keyed, stored.keys());
  const dedupe = {
    ...setAsideOverlappingSleep(byKey, storedSleep),
    withUnstoredDetails: countUnstoredDetails(byKey, stored),
  };
  return {
    connectorId: read.connectorId,
    connectorName: read.connectorName,
    summary: buildImportSummary(read.parseResult, dedupe),
    fresh: dedupe.fresh,
    preview: dedupe.fresh.slice(0, 5).map((entry) => entry.record),
    read,
  };
}

/** Maps a parse failure to the message the user sees. Never echoes file contents. */
function importErrorFor(error: unknown): ImportError {
  if (error instanceof ImportLimitError) {
    switch (error.reason) {
      case 'FILE_TOO_LARGE':
        return new ImportError(fileTooLargeMessage());
      case 'WORKBOOK_TOO_LARGE':
        // The limit's own message is fixed, user-facing copy.
        return new ImportError(error.message);
      case 'UNSAFE_XML':
        return new ImportError(
          'That XML file declares entities or an external DTD, which DiaLog does not accept because they can be used to exhaust memory. Exports from Apple Health and other supported apps do not need them.',
        );
    }
  }
  return new ImportError(
    'DiaLog could not read that file. It may be corrupted, or it may be a format DiaLog does not understand yet.',
  );
}
