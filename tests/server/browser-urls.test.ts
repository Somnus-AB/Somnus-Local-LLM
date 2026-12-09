import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { describe, expect, it } from 'vitest';
import { cdpKeyDetails, MODIFIER_CTRL, normalizePlaywrightKey } from '../../src/server/browser/keys';
import {
  cleanPlaywrightMessage,
  describeNavigationError,
  isClosedError,
  isLocalBrowserUrl,
  isTimeoutError,
  normalizeBrowserUrl,
  playwrightCallLog,
  shortUrl,
  stripHash,
} from '../../src/server/browser/urls';

const IS_WIN = process.platform === 'win32';

function href(raw: unknown, base?: string): string {
  const r = normalizeBrowserUrl(raw, base);
  if ('error' in r) throw new Error(r.error);
  return r.url.href;
}

function err(raw: unknown, base?: string): string {
  const r = normalizeBrowserUrl(raw, base);
  if (!('error' in r)) throw new Error(`expected an error for ${String(raw)}, got ${r.url.href}`);
  return r.error;
}

describe('normalizeBrowserUrl', () => {
  it('adds schemes: http for local hosts and IPs, https otherwise; ":port" means localhost', () => {
    expect(href('localhost:5173')).toBe('http://localhost:5173/');
    expect(href(':3000/items')).toBe('http://localhost:3000/items');
    expect(href('127.0.0.1:8080/x?y=1')).toBe('http://127.0.0.1:8080/x?y=1');
    expect(href('192.168.1.20:3000')).toBe('http://192.168.1.20:3000/');
    expect(href('example.com')).toBe('https://example.com/');
    expect(href('  "http://localhost:3000/app"  ')).toBe('http://localhost:3000/app');
    expect(href('https://example.com/a#b')).toBe('https://example.com/a#b');
    expect(href('about:blank')).toBe('about:blank');
  });

  it('maps 0.0.0.0 to 127.0.0.1 (Chromium refuses 0.0.0.0)', () => {
    expect(href('0.0.0.0:8080')).toBe('http://127.0.0.1:8080/');
    expect(href('http://0.0.0.0:5173/')).toBe('http://127.0.0.1:5173/');
  });

  it('resolves relative file paths against the workspace but keeps host-like paths as hosts', () => {
    const base = path.resolve('/tmp/project-ws');
    expect(href('index.html', base)).toBe(pathToFileURL(path.join(base, 'index.html')).href);
    expect(href('./dist/index.html', base)).toBe(pathToFileURL(path.join(base, 'dist', 'index.html')).href);
    expect(href('dist/index.html', base)).toBe(pathToFileURL(path.join(base, 'dist', 'index.html')).href);
    expect(href('example.com/app.js', base)).toBe('https://example.com/app.js');
    expect(href('localhost/x.html', base)).toBe('http://localhost/x.html');
    // without a base a bare file name is a host name
    expect(href('index.html')).toBe('https://index.html/');
  });

  it.runIf(IS_WIN)('accepts Windows paths and sloppy file URLs', () => {
    expect(href('C:\\site\\index.html')).toBe('file:///C:/site/index.html');
    expect(href('file://C:/x/y.html')).toBe('file:///C:/x/y.html');
    expect(href('file:///C:\\x\\y.html')).toBe('file:///C:/x/y.html');
  });

  it('rejects empty, script and unsupported URLs with actionable messages', () => {
    expect(err('')).toContain('"url" is required');
    expect(err(undefined)).toContain('"url" is required');
    expect(err('javascript:alert(1)')).toContain('"javascript:" URLs can\'t be opened');
    expect(err('javascript:alert(1)')).toContain('eval action');
    expect(err('ftp://files.example.com/x')).toContain('unsupported URL scheme');
    expect(err('data:text/html,<p>x</p>')).toContain('"data:" URLs');
  });
});

describe('url helpers', () => {
  it('classifies local URLs', () => {
    expect(isLocalBrowserUrl('http://localhost:5173/')).toBe(true);
    expect(isLocalBrowserUrl('http://127.0.0.1:3000/')).toBe(true);
    expect(isLocalBrowserUrl('http://[::1]:3000/')).toBe(true);
    expect(isLocalBrowserUrl('http://app.localhost/')).toBe(true);
    expect(isLocalBrowserUrl('file:///C:/x/index.html')).toBe(true);
    expect(isLocalBrowserUrl('about:blank')).toBe(true);
    expect(isLocalBrowserUrl(null)).toBe(true);
    expect(isLocalBrowserUrl('https://example.com/')).toBe(false);
    expect(isLocalBrowserUrl('http://192.168.1.2/')).toBe(false);
    expect(isLocalBrowserUrl('not a url')).toBe(false);
  });

  it('shortens URLs for UI summaries and strips hashes', () => {
    expect(shortUrl('http://localhost:5173/')).toBe('localhost:5173');
    expect(shortUrl('http://localhost:5173/login?next=1')).toBe('localhost:5173/login?next=1');
    expect(shortUrl(pathToFileURL(path.resolve('/tmp/site/index.html')).href)).toBe('site/index.html');
    expect(shortUrl(null)).toBe('');
    expect(stripHash('http://a/b#c')).toBe('http://a/b');
    expect(stripHash('http://a/b')).toBe('http://a/b');
  });

  it('cleans Playwright messages and extracts call logs', () => {
    const e = new Error(
      'locator.click: Timeout 10000ms exceeded.\nCall log:\n  - waiting for getByRole(\'button\')\n  - element is not visible\n  - element is not visible\n  - retrying click action',
    );
    e.name = 'TimeoutError';
    expect(cleanPlaywrightMessage(e)).toBe('Timeout 10000ms exceeded.');
    expect(playwrightCallLog(e)).toEqual(["waiting for getByRole('button')", 'element is not visible', 'retrying click action']);
    expect(isTimeoutError(e)).toBe(true);
    expect(isClosedError(new Error('page.goto: Target page, context or browser has been closed'))).toBe(true);
    expect(isClosedError(new Error('something else'))).toBe(false);
  });

  it('explains navigation failures in terms a model can act on', () => {
    const refused = describeNavigationError(new Error('page.goto: net::ERR_CONNECTION_REFUSED at http://localhost:4321/'), new URL('http://localhost:4321/'));
    expect(refused).toContain('Nothing is listening on port 4321');
    expect(refused).toContain('start_process');
    expect(describeNavigationError(new Error('net::ERR_CONNECTION_REFUSED'), new URL('https://example.com/'))).toContain('Connection refused by example.com:443');
    expect(describeNavigationError(new Error('net::ERR_NAME_NOT_RESOLVED'), new URL('https://nope.invalid/'))).toContain('Could not resolve host "nope.invalid"');
    expect(describeNavigationError(new Error('net::ERR_UNSAFE_PORT'), new URL('http://localhost:6000/'))).toContain('unsafe');
    const file = pathToFileURL(path.resolve('/tmp/missing.html'));
    expect(describeNavigationError(new Error('net::ERR_FILE_NOT_FOUND'), file)).toContain('File not found');
    const timeout = new Error('page.goto: Timeout 30000ms exceeded.');
    timeout.name = 'TimeoutError';
    expect(describeNavigationError(timeout, new URL('http://localhost:3000/'))).toContain('did not finish loading within 30 s');
    expect(describeNavigationError(new Error('weird failure'), new URL('http://localhost:3000/'))).toBe('Could not open http://localhost:3000/: weird failure.');
  });
});

describe('keys', () => {
  it('normalizes model key names to Playwright syntax', () => {
    expect(normalizePlaywrightKey('enter')).toBe('Enter');
    expect(normalizePlaywrightKey('ESC')).toBe('Escape');
    expect(normalizePlaywrightKey('ctrl+a')).toBe('Control+a');
    expect(normalizePlaywrightKey('Shift + Tab')).toBe('Shift+Tab');
    expect(normalizePlaywrightKey('cmd+shift+p')).toBe('Meta+Shift+p');
    expect(normalizePlaywrightKey('f5')).toBe('F5');
    expect(normalizePlaywrightKey('down')).toBe('ArrowDown');
    expect(normalizePlaywrightKey('Control++')).toBe('Control++');
    expect(normalizePlaywrightKey('+')).toBe('+');
    expect(normalizePlaywrightKey('pagedown')).toBe('PageDown');
    expect(normalizePlaywrightKey('')).toBeNull();
    expect(normalizePlaywrightKey(undefined)).toBeNull();
  });

  it('computes CDP key details for passthrough', () => {
    expect(cdpKeyDetails('a', 'KeyA', undefined, 0)).toEqual({ windowsVirtualKeyCode: 65, text: 'a', location: 0, isKeypad: false });
    expect(cdpKeyDetails('A', 'KeyA', 'A', 8)).toMatchObject({ windowsVirtualKeyCode: 65, text: 'A' });
    expect(cdpKeyDetails('a', 'KeyA', 'a', MODIFIER_CTRL).text).toBeUndefined();
    expect(cdpKeyDetails('Enter', 'Enter', undefined, 0)).toMatchObject({ windowsVirtualKeyCode: 13, text: '\r' });
    expect(cdpKeyDetails('ArrowLeft', 'ArrowLeft', undefined, 0)).toMatchObject({ windowsVirtualKeyCode: 37, text: undefined });
    expect(cdpKeyDetails('Backspace', 'Backspace', undefined, 0)).toMatchObject({ windowsVirtualKeyCode: 8, text: undefined });
    expect(cdpKeyDetails('1', 'Numpad1', undefined, 0)).toEqual({ windowsVirtualKeyCode: 97, text: '1', location: 3, isKeypad: true });
    expect(cdpKeyDetails('Shift', 'ShiftRight', undefined, 0)).toMatchObject({ windowsVirtualKeyCode: 16, location: 2 });
    expect(cdpKeyDetails('F5', 'F5', undefined, 0)).toMatchObject({ windowsVirtualKeyCode: 116, text: undefined });
    expect(cdpKeyDetails('ä', '', 'ä', 0)).toMatchObject({ text: 'ä' });
  });
});
