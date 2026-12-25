import { describe, expect, it } from 'vitest';
import { runDemoImport } from '@/lib/demo/import-demo';

describe('runDemoImport', () => {
  it('accounts for every row of the bundled file, once', async () => {
    const { rows, first } = await runDemoImport();
    const count = (status: string) => rows.filter((r) => r.first.status === status).length;
    expect(rows).toHaveLength(first.rowsTotal);
    expect(count('new')).toBe(first.rowsImported);
    expect(count('duplicate')).toBe(first.rowsDuplicate);
    expect(count('issue')).toBe(first.rowsRejected);
    expect(first.rowsImported + first.rowsDuplicate + first.rowsRejected).toBe(first.rowsTotal);
    // The faults the page says the file contains.
    expect(first.rowsDuplicate).toBe(1);
    expect(first.rowsRejected).toBe(3);
  });

  it('adds nothing when the same file is imported again', async () => {
    const { rows, first, second } = await runDemoImport();
    expect(second.rowsImported).toBe(0);
    expect(second.rowsDuplicate).toBe(first.rowsImported + first.rowsDuplicate);
    expect(rows.some((r) => r.second.status === 'new')).toBe(false);
  });

  it('labels the file as synthetic in its own first line', async () => {
    const { readFileSync } = await import('node:fs');
    const text = readFileSync('public/demo/synthetic-libreview-export.csv', 'utf8');
    expect(text.split('\n')[0]).toMatch(/SYNTHETIC/);
  });
});
