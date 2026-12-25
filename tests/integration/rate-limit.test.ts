/**
 * The rate limiter against a real Postgres, as two server instances see it.
 *
 * Budgets used to live in a Map per process, so every warm serverless instance
 * gave an attacker a fresh one. Each "instance" here is its own copy of the
 * module with its own Prisma client, sharing only the database.
 */
import { randomUUID } from 'node:crypto';
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import type { PrismaClient } from '@prisma/client';
import { prisma } from './test-helpers';

type Instance = typeof import('@/lib/auth/rate-limit') & { prisma: PrismaClient };

async function startInstance(): Promise<Instance> {
  vi.resetModules();
  // Outside production the client is cached here across reloads.
  const cache = globalThis as { prisma?: PrismaClient };
  const shared = cache.prisma;
  delete cache.prisma;
  const limiter = await import('@/lib/auth/rate-limit');
  const { prisma: client } = await import('@/lib/db/prisma');
  cache.prisma = shared;
  return { ...limiter, prisma: client };
}

let a: Instance;
let b: Instance;
let key: string;

beforeAll(async () => {
  a = await startInstance();
  b = await startInstance();
  expect(a.prisma).not.toBe(b.prisma);
});
beforeEach(() => {
  key = `test:${randomUUID()}`;
});
afterAll(async () => {
  await prisma.rateLimitBucket.deleteMany();
  await Promise.all([a.prisma.$disconnect(), b.prisma.$disconnect()]);
});

describe('one budget across two instances', () => {
  it('counts attempts made on either', async () => {
    for (let i = 0; i < 2; i++) {
      expect((await a.rateLimit(key, 4, 60_000)).ok).toBe(true);
      expect((await b.rateLimit(key, 4, 60_000)).ok).toBe(true);
    }
    const blocked = await b.rateLimit(key, 4, 60_000);
    expect(blocked).toMatchObject({ ok: false, remaining: 0 });
    expect(blocked.retryAfterSeconds).toBeGreaterThan(55);
    expect(blocked.retryAfterSeconds).toBeLessThanOrEqual(60);
    expect((await a.rateLimit(key, 4, 60_000)).ok).toBe(false);
  });

  it('lets exactly the limit through when attempts arrive at once', async () => {
    const attempts = Array.from({ length: 40 }, (_, i) =>
      (i % 2 ? a : b).rateLimit(key, 10, 60_000),
    );
    const allowed = (await Promise.all(attempts)).filter((result) => result.ok);
    expect(allowed).toHaveLength(10);
    // Each allowed attempt was told a different number of attempts left.
    expect(allowed.map((r) => r.remaining).sort((x, y) => x - y)).toEqual([
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    ]);
  });

  it('forgets a refunded budget on both', async () => {
    await a.rateLimit(key, 1, 60_000);
    expect((await b.rateLimit(key, 1, 60_000)).ok).toBe(false);
    await b.resetRateLimit(key);
    expect((await a.rateLimit(key, 1, 60_000)).ok).toBe(true);
  });
});

describe('what is stored', () => {
  it('never holds the address, email or user id behind a budget', async () => {
    await prisma.rateLimitBucket.deleteMany();
    await a.rateLimit('signin:203.0.113.9', 5, 60_000);
    await a.rateLimit('write:person@example.com', 5, 60_000);
    const rows = await prisma.rateLimitBucket.findMany();
    expect(rows).toHaveLength(2);
    for (const row of rows) expect(row.key).toMatch(/^[0-9a-f]{64}$/);
  });

  it('deletes expired budgets and leaves running ones alone', async () => {
    await prisma.rateLimitBucket.deleteMany();
    await a.rateLimit(`${key}-expired`, 5, 60_000);
    await prisma.rateLimitBucket.updateMany({ data: { resetAt: new Date(Date.now() - 1) } });
    await b.rateLimit(`${key}-running`, 5, 60_000);
    // A fresh instance has not cleaned up recently, so its first use does.
    const c = await startInstance();
    await c.rateLimit(`${key}-another`, 5, 60_000);
    await c.prisma.$disconnect();
    expect(await prisma.rateLimitBucket.count()).toBe(2);
    expect((await a.rateLimit(`${key}-running`, 5, 60_000)).remaining).toBe(3);
  });
});

describe('when the store cannot be reached', () => {
  it('refuses the attempt instead of letting it through unlimited', async () => {
    const down = await startInstance();
    vi.spyOn(down.prisma, '$queryRaw').mockRejectedValue(new Error('connection refused'));
    await expect(down.rateLimit(key, 5, 60_000)).rejects.toBeInstanceOf(
      down.RateLimitUnavailableError,
    );
    await down.prisma.$disconnect();
  });
});
