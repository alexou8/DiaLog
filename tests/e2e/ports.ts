/**
 * The three loopback ports the suite listens on. CI and the docs use the
 * defaults; a machine where one is taken can move them without editing specs.
 */
export const APP_PORT = Number(process.env.E2E_PORT ?? 3100);
export const FAKE_GOOGLE_PORT = Number(process.env.FAKE_GOOGLE_PORT ?? 3210);
export const MAIL_PORT = Number(process.env.E2E_MAIL_PORT ?? 3211);

export const APP_URL = `http://localhost:${APP_PORT}`;
