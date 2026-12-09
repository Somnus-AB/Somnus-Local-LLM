// Calls one function of the run's environment interface (env_client.mjs), e.g. reset() to wipe the paper account —
// same semantics as python/localclaude_live/env_call.py.
// Usage: node env_call.mjs --client .localclaude/live/env_client.mjs --fn reset [--args "[1000]"]
// Imports the client by file URL and calls fn(...args), awaiting a returned promise. This is a deliberate action the
// user or the engine asked for: unlike dryrun / replay / reward_test, NO order guard is installed, so the requests the
// function makes reach the environment as they are.
// Prints {"ok","missing","error","result"} as the last line:
//   function missing (or not callable) → ok false, missing true, error "env_client has no <fn>() function"; exit 1
//   the call throws / rejects → ok false, missing false, error = the short error ("Type: message"); exit 1
//   otherwise result = the JSON-safe return value; ok is false when it is an object with ok === false or a non-empty
//   "error" (error = that text), else true; exit 0 when ok, 1 otherwise.

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { exitWhenFlushed, jsonable, parseArgs, setupStdio, shortError } from './protocol.mjs';

const FN_NAME = /^[A-Za-z][A-Za-z0-9_]{0,99}$/;
const MAX_ERROR_CHARS = 600;

function clip(text) {
  const t = String(text).replace(/\s+/g, ' ').trim();
  return t.length <= MAX_ERROR_CHARS ? t : `${t.slice(0, MAX_ERROR_CHARS - 1)}…`;
}

/** "Type: message" on one line (plus the cause of a failed fetch, e.g. ECONNREFUSED) — the detail the user sees. */
function oneLineError(err) {
  if (!(err instanceof Error)) return clip(typeof err === 'string' ? err : JSON.stringify(jsonable(err)) ?? String(err));
  let text = err.message ? `${err.name}: ${err.message}` : err.name;
  const cause = err.cause;
  if (cause && typeof cause === 'object') {
    const detail = cause.code || cause.message;
    if (detail && !text.includes(String(detail))) text += ` (${detail})`;
  }
  return clip(text);
}

/** The failure a returned object reports (ok === false or a non-empty "error"), else null. */
function returnedError(value, fn) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const error = value.error;
  if (error !== undefined && error !== null && error !== '' && error !== false) {
    return clip(typeof error === 'string' ? error : error instanceof Error ? oneLineError(error) : JSON.stringify(jsonable(error)));
  }
  if (value.ok === false) {
    for (const key of ['message', 'detail', 'reason']) {
      if (typeof value[key] === 'string' && value[key].trim()) return clip(value[key]);
    }
    return clip(`${fn}() returned ${JSON.stringify(jsonable(value))}`);
  }
  return null;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const out = setupStdio();
  const result = { ok: false, missing: false, error: null, result: null };
  const fnName = String(args.fn ?? '').trim();
  if (!args.client) {
    result.error = '--client is required';
    out.emit(result);
    return 2;
  }
  if (!FN_NAME.test(fnName)) {
    result.error = `--fn must be a function name, not ${JSON.stringify(fnName)}`;
    out.emit(result);
    return 2;
  }
  let callArgs = [];
  if (args.args !== undefined && args.args !== '') {
    try {
      callArgs = JSON.parse(args.args);
    } catch (err) {
      result.error = `--args is not valid JSON: ${err.message}`;
      out.emit(result);
      return 2;
    }
    if (!Array.isArray(callArgs)) {
      result.error = '--args must be a JSON array, e.g. [1000]';
      out.emit(result);
      return 2;
    }
  }

  let mod;
  try {
    const abs = path.resolve(args.client);
    if (!fs.existsSync(abs)) throw new Error(`${abs} does not exist`);
    mod = await import(pathToFileURL(abs).href);
  } catch (err) {
    result.error = `env_client failed to import: ${oneLineError(err)}`;
    out.emit(result);
    return 1;
  }

  // export function reset() … or export default { reset() … }
  const holder = typeof mod[fnName] === 'function' ? mod : mod.default && typeof mod.default === 'object' ? mod.default : mod;
  const target = holder[fnName];
  if (typeof target !== 'function') {
    result.missing = true;
    result.error = `env_client has no ${fnName}() function`;
    out.emit(result);
    return 1;
  }

  let value;
  try {
    value = await target.apply(holder, callArgs);
  } catch (err) {
    result.error = oneLineError(err);
    out.emit(result);
    return 1;
  }

  const error = returnedError(value, fnName);
  result.result = jsonable(value);
  result.error = error;
  result.ok = error === null;
  out.emit(result);
  return result.ok ? 0 : 1;
}

main().then(
  (code) => exitWhenFlushed(code),
  (err) => {
    process.stderr.write(`${shortError(err)}\n`);
    process.exit(2);
  },
);
