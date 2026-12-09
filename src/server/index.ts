import { startServer, type RunningServer } from './app';
import { getDataDir } from './config';

/** CLI entry: `node dist/server/index.js [--port <n>] [--open] [--data-dir <dir>]` (SPEC.md §3). */

interface CliOptions {
  port?: number;
  open: boolean;
  dataDir?: string;
  host?: string;
}

const HELP = `Usage: localclaude [options]

Options:
  -p, --port <n>       Port to listen on (default: $LOCALCLAUDE_PORT or 3737; 0 = random free port)
      --open           Open the app in the default browser
      --data-dir <dir> Data directory (default: $LOCALCLAUDE_DATA_DIR or ~/.localclaude)
      --host <host>    Loopback address to bind: 127.0.0.1 (default), localhost or ::1
  -h, --help           Show this help`;

function parseArgs(argv: string[]): CliOptions {
  const opts: CliOptions = { open: false };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const eq = arg.startsWith('--') ? arg.indexOf('=') : -1;
    const flag = eq >= 0 ? arg.slice(0, eq) : arg;
    const inline = eq >= 0 ? arg.slice(eq + 1) : undefined;
    const value = (): string => {
      if (inline !== undefined) return inline;
      const next = argv[i + 1];
      if (next === undefined || next.startsWith('-')) throw new Error(`${flag} requires a value`);
      i++;
      return next;
    };
    switch (flag) {
      case '-p':
      case '--port': {
        const v = value();
        if (!/^\d{1,5}$/.test(v) || Number(v) > 65535) throw new Error(`Invalid port: ${v}`);
        opts.port = Number(v);
        break;
      }
      case '--open':
        opts.open = true;
        break;
      case '--no-open':
        opts.open = false;
        break;
      case '--data-dir':
        opts.dataDir = value();
        break;
      case '--host':
        opts.host = value();
        break;
      case '-h':
      case '--help':
        console.log(HELP);
        process.exit(0);
      default:
        throw new Error(`Unknown argument: ${arg}`);
    }
  }
  return opts;
}

async function main(): Promise<void> {
  let cli: CliOptions;
  try {
    cli = parseArgs(process.argv.slice(2));
  } catch (err) {
    console.error(`localclaude: ${(err as Error).message}\n\n${HELP}`);
    process.exit(2);
  }

  let server: RunningServer;
  try {
    server = await startServer({ port: cli.port, host: cli.host, open: cli.open, dataDir: cli.dataDir });
  } catch (err) {
    console.error(`Somnus failed to start: ${err instanceof Error ? err.message : String(err)}`);
    process.exit(1);
  }

  console.log(`Somnus is running at ${server.url}`);
  console.log(`Data directory: ${getDataDir()}`);
  console.log('Press Ctrl+C to stop.');

  let shuttingDown = false;
  const shutdown = (reason: string, exitCode = 0) => {
    if (shuttingDown) {
      console.log('Forcing exit.');
      process.exit(exitCode || 1);
    }
    shuttingDown = true;
    console.log(`\nShutting down (${reason})…`);
    const force = setTimeout(() => {
      console.error('Shutdown took too long; exiting.');
      process.exit(exitCode || 1);
    }, 15000);
    force.unref();
    server
      .close()
      .catch((err) => console.error('Error during shutdown:', err))
      .finally(() => process.exit(exitCode));
  };

  process.on('SIGINT', () => shutdown('SIGINT'));
  process.on('SIGTERM', () => shutdown('SIGTERM'));
  process.on('SIGHUP', () => shutdown('SIGHUP'));
  if (process.platform === 'win32') process.on('SIGBREAK', () => shutdown('SIGBREAK'));
  process.on('unhandledRejection', (reason) => {
    console.error('[localclaude] unhandled promise rejection:', reason);
  });
  process.on('uncaughtException', (err) => {
    console.error('[localclaude] uncaught exception:', err);
    shutdown('uncaught exception', 1);
  });
}

void main();
