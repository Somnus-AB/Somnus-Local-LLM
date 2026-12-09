import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { afterAll, describe, expect, it, vi } from 'vitest';

vi.mock('../../src/server/agent/loop', () => ({
  runSession: async () => ({ reason: 'completed' }),
}));
vi.mock('../../src/server/agent/context', () => ({
  compactSession: async () => {},
  estimateTokens: (text: string) => Math.ceil(text.length / 3.5),
}));
vi.mock('../../src/server/tools/processes', async (importOriginal) => ({
  // The real tool definitions pass through (tools/index imports them); only processManager is faked.
  ...(await importOriginal<typeof import('../../src/server/tools/processes')>()),
  processManager: {
    start: () => {
      throw new Error('not used');
    },
    list: () => [],
    get: () => undefined,
    readOutput: () => '',
    waitFor: async () => 'exited',
    stop: async () => undefined,
    stopAllForSession: async () => {},
    stopAll: async () => {},
    onChange: () => () => {},
  },
}));

import { startServer } from '../../src/server/app';
import { getDataDir, getDataDirOverride, setDataDir } from '../../src/server/config';

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-datadir-'));

afterAll(() => {
  fs.rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
});

describe('data dir handling across server instances', () => {
  it('uses the dataDir option while running and restores the previous override on close', async () => {
    const outer = path.join(root, 'outer');
    const first = path.join(root, 'first');
    const second = path.join(root, 'second');
    setDataDir(outer);

    const a = await startServer({ port: 0, dataDir: first });
    expect(getDataDir()).toBe(path.resolve(first));
    expect(fs.existsSync(path.join(first, 'sessions'))).toBe(true);

    const b = await startServer({ port: 0, dataDir: second });
    expect(getDataDir()).toBe(path.resolve(second));

    await b.close();
    expect(getDataDir()).toBe(path.resolve(first));
    await a.close();
    expect(getDataDir()).toBe(path.resolve(outer));
    expect(getDataDirOverride()).toBe(path.resolve(outer));

    // close() is idempotent.
    await a.close();
    expect(getDataDir()).toBe(path.resolve(outer));
  });

  it('restores the override when listening fails', async () => {
    const blocker = net.createServer();
    await new Promise<void>((resolve) => blocker.listen(0, '127.0.0.1', resolve));
    const busyPort = (blocker.address() as net.AddressInfo).port;
    const before = getDataDirOverride();
    try {
      await expect(startServer({ port: busyPort, dataDir: path.join(root, 'busy') })).rejects.toThrow(/already in use/);
      expect(getDataDirOverride()).toBe(before);
    } finally {
      await new Promise<void>((resolve) => blocker.close(() => resolve()));
    }
  });
});
