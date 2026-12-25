/**
 * Shared by the two capture scripts: serve the current production build on a
 * private port with fixed, throwaway configuration, and stop it afterwards.
 *
 * Run `npm run build` first. `CAPTURE_BASE` points the scripts at an app that
 * is already running instead.
 */
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';

const PORT = process.env.CAPTURE_PORT ?? '3105';

export async function withApp(run) {
  if (process.env.CAPTURE_BASE) return run(process.env.CAPTURE_BASE);
  if (!existsSync('.next/BUILD_ID')) {
    throw new Error('No production build found. Run `npm run build` first.');
  }

  const base = `http://localhost:${PORT}`;
  const next = createRequire(import.meta.url).resolve('next/dist/bin/next');
  // The current Node binary rather than `npx`, which cannot be spawned without
  // a shell on Windows.
  const server = spawn(process.execPath, [next, 'start', '-p', PORT], {
    stdio: ['ignore', 'ignore', 'inherit'],
    env: {
      ...process.env,
      AUTH_SECRET: process.env.AUTH_SECRET ?? 'capture-only-secret-never-used-in-a-deployment',
      AI_PROVIDER: 'local',
      NEXT_PUBLIC_APP_URL: base,
    },
  });
  let exited = false;
  server.once('exit', () => (exited = true));

  try {
    const deadline = Date.now() + 60_000;
    for (;;) {
      if (exited) throw new Error(`next start exited; is port ${PORT} in use?`);
      const ready = await fetch(`${base}/demo`).then(
        (r) => r.ok,
        () => false,
      );
      if (ready) break;
      if (Date.now() > deadline) throw new Error('The app did not start within a minute.');
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
    return await run(base);
  } finally {
    server.kill();
  }
}
