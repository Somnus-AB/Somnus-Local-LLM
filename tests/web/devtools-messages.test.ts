import { beforeAll, describe, expect, it, vi } from 'vitest';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import type { ImageRef, ToolCall, ToolDisplay, ToolResultMessage, UserMessage } from '../../src/shared/protocol';
import {
  browserHeadline,
  formatKeyLabel,
  summarizeTool,
  terminalHeadline,
  toolResultImages,
} from '../../src/web/components/messages/toolSummary';
import { userImageItems } from '../../src/web/components/messages/ImageLightbox';

vi.mock('../../src/web/api/rest', () => {
  class ApiError extends Error {
    status: number;
    constructor(message: string, status: number) {
      super(message);
      this.status = status;
    }
  }
  return { api: {}, request: vi.fn(() => Promise.reject(new ApiError('offline', 0))), ApiError };
});
vi.mock('../../src/web/api/ws', () => ({
  socket: {
    connect: vi.fn(),
    send: vi.fn(),
    onEvent: vi.fn(() => () => {}),
    onStatus: vi.fn(() => () => {}),
    isConnected: vi.fn(() => false),
  },
}));

const WS = 'C:\\Users\\me\\proj';

const call = (name: string, args: Record<string, unknown> = {}): ToolCall => ({ id: 'c1', name, arguments: args });

const result = (
  name: string,
  display: ToolDisplay | null,
  patch: Partial<ToolResultMessage> = {},
): ToolResultMessage => ({
  id: 't1',
  createdAt: 0,
  role: 'tool',
  toolCallId: 'c1',
  toolName: name,
  content: '',
  status: 'ok',
  display,
  durationMs: 12,
  ...patch,
});

const img = (id: string, patch: Partial<ImageRef> = {}): ImageRef => ({
  id,
  url: `/api/images/${id}.png`,
  mimeType: 'image/png',
  width: 1280,
  height: 800,
  source: 'browser',
  origin: 'http://localhost:5173/',
  ...patch,
});

const termDisplay = (action: string, input: string | null, patch: Partial<Extract<ToolDisplay, { kind: 'terminal' }>> = {}) =>
  ({ kind: 'terminal', terminalId: 't1', name: 'Terminal 1', action, input, screen: 'PS C:\\proj> ', ...patch }) as const;

const browserDisplay = (action: string, patch: Partial<Extract<ToolDisplay, { kind: 'browser' }>> = {}) =>
  ({
    kind: 'browser',
    action,
    url: 'http://localhost:5173/',
    title: 'Todo',
    screenshot: null,
    consoleErrors: 0,
    summary: '',
    ...patch,
  }) as const;

describe('formatKeyLabel', () => {
  it('formats key names', () => {
    expect(formatKeyLabel('ctrl+c')).toBe('Ctrl+C');
    expect(formatKeyLabel('enter')).toBe('Enter');
    expect(formatKeyLabel('y')).toBe('Y');
    expect(formatKeyLabel('Control+A')).toBe('Ctrl+A');
    expect(formatKeyLabel('escape')).toBe('Esc');
    expect(formatKeyLabel('ArrowDown')).toBe('ArrowDown');
    expect(formatKeyLabel('+')).toBe('+');
  });
});

describe('summarizeTool — terminal', () => {
  it('open with a command', () => {
    expect(summarizeTool(call('terminal', { action: 'open', command: 'npm init' }), null, 'running', WS)).toMatchObject({
      icon: 'terminal',
      verb: 'Running',
      target: 'npm init',
      meta: null,
    });
    const done = summarizeTool(call('terminal', { action: 'open', command: 'npm init' }), result('terminal', termDisplay('open', 'npm init')), 'done', WS);
    expect(done).toMatchObject({ verb: 'Ran', target: 'npm init', meta: 'in Terminal 1', badge: null, durationMs: 12 });
  });

  it('open without a command', () => {
    const s = summarizeTool(call('terminal', { action: 'open' }), result('terminal', termDisplay('open', null, { name: 'Terminal 2' })), 'done', WS);
    expect(s).toMatchObject({ verb: 'Opened terminal', target: null, meta: 'Terminal 2' });
  });

  it('typing and keys', () => {
    expect(
      summarizeTool(call('terminal', { action: 'send', terminal_id: 't1', input: 'Ada' }), result('terminal', termDisplay('send', 'Ada')), 'done', WS),
    ).toMatchObject({ verb: 'Typed', target: 'Ada', meta: 'in Terminal 1' });
    expect(
      summarizeTool(call('terminal', { action: 'send', terminal_id: 't1', key: 'ctrl+c' }), result('terminal', termDisplay('key', 'Ctrl+C')), 'done', WS),
    ).toMatchObject({ verb: 'Pressed', target: 'Ctrl+C', meta: 'in Terminal 1' });
    expect(summarizeTool(call('terminal', { action: 'send', terminal_id: 't1', key: 'ctrl+c' }), null, 'running', WS)).toMatchObject({
      verb: 'Pressing',
      target: 'Ctrl+C',
      meta: 'in t1',
    });
    expect(summarizeTool(call('terminal', { action: 'send', terminal_id: 't2', input: 'yes', key: 'enter' }), null, 'awaiting_approval', WS)).toMatchObject({
      verb: 'Type',
      target: 'yes + Enter',
      badge: { text: 'Awaiting approval', tone: 'warning' },
    });
  });

  it('read / close / list / errors', () => {
    expect(summarizeTool(call('terminal', { action: 'read', terminal_id: 't1' }), result('terminal', termDisplay('read', null)), 'done', WS)).toMatchObject({
      verb: 'Read',
      target: 'Terminal 1',
      targetStyle: 'text',
    });
    expect(summarizeTool(call('terminal', { action: 'close', terminal_id: 't1' }), null, 'running', WS)).toMatchObject({
      verb: 'Closing',
      target: 't1',
    });
    expect(summarizeTool(call('terminal', { action: 'list' }), result('terminal', null), 'done', WS)).toMatchObject({
      verb: 'Listed terminals',
      target: null,
    });
    const failed = summarizeTool(
      call('terminal', { action: 'send', terminal_id: 't9', input: 'x' }),
      result('terminal', null, { status: 'error', content: 'Error: no terminal t9\nmore' }),
      'done',
      WS,
    );
    expect(failed).toMatchObject({ verb: 'Type', badge: { text: 'Failed', tone: 'danger' }, meta: 'Error: no terminal t9 …' });
  });

  it('card headline', () => {
    expect(terminalHeadline(termDisplay('send', 'npm init'))).toEqual({ verb: 'Typed', code: 'npm init', context: 'in Terminal 1' });
    expect(terminalHeadline(termDisplay('key', 'Ctrl+C'))).toEqual({ verb: 'Pressed', code: 'Ctrl+C', context: 'in Terminal 1' });
    expect(terminalHeadline(termDisplay('open', null))).toEqual({ verb: 'Opened', code: null, context: 'Terminal 1' });
    expect(terminalHeadline(termDisplay('open', 'python'))).toEqual({ verb: 'Ran', code: 'python', context: 'in Terminal 1' });
    expect(terminalHeadline(termDisplay('close', null))).toEqual({ verb: 'Closed', code: null, context: 'Terminal 1' });
  });
});

describe('summarizeTool — browser', () => {
  it('open shows the URL, title and console errors', () => {
    const s = summarizeTool(
      call('browser', { action: 'open', url: 'localhost:5173' }),
      result('browser', browserDisplay('open', { consoleErrors: 2 })),
      'done',
      WS,
    );
    expect(s).toMatchObject({
      icon: 'browser',
      verb: 'Opened',
      target: 'localhost:5173',
      meta: 'Todo',
      badge: { text: '2 console errors', tone: 'danger' },
    });
    expect(summarizeTool(call('browser', { action: 'open', url: 'http://localhost:3000/app' }), null, 'running', WS)).toMatchObject({
      verb: 'Opening',
      target: 'localhost:3000/app',
    });
  });

  it('click / type / press / wait / eval / tabs targets', () => {
    expect(summarizeTool(call('browser', { action: 'click', text: 'Add' }), null, 'running', WS)).toMatchObject({
      verb: 'Clicking',
      target: '“Add”',
      targetStyle: 'text',
    });
    expect(summarizeTool(call('browser', { action: 'click', role: 'button', name: 'Save' }), result('browser', browserDisplay('click')), 'done', WS)).toMatchObject({
      verb: 'Clicked',
      target: 'button “Save”',
    });
    expect(summarizeTool(call('browser', { action: 'click', selector: '#go' }), null, 'running', WS)).toMatchObject({
      target: '#go',
      targetStyle: 'code',
    });
    expect(summarizeTool(call('browser', { action: 'click', x: 10.4, y: 20.6 }), null, 'running', WS).target).toBe('(10, 21)');
    expect(
      summarizeTool(call('browser', { action: 'type', text: 'hello', label: 'Email', submit: true }), result('browser', browserDisplay('type')), 'done', WS),
    ).toMatchObject({ verb: 'Typed', target: 'hello', meta: 'into “Email”, then Enter' });
    expect(summarizeTool(call('browser', { action: 'press', key: 'Control+A' }), null, 'running', WS)).toMatchObject({
      verb: 'Pressing',
      target: 'Ctrl+A',
    });
    expect(summarizeTool(call('browser', { action: 'wait', text: 'Saved' }), null, 'running', WS)).toMatchObject({
      verb: 'Waiting for',
      target: '“Saved”',
    });
    expect(summarizeTool(call('browser', { action: 'eval', script: 'document.title\n' }), null, 'running', WS)).toMatchObject({
      verb: 'Running script',
      target: 'document.title',
    });
    expect(summarizeTool(call('browser', { action: 'tabs', tab_action: 'switch', index: 1 }), null, 'running', WS)).toMatchObject({
      verb: 'Switching to tab',
      target: '#1',
    });
    expect(summarizeTool(call('browser', { action: 'tabs' }), null, 'running', WS).verb).toBe('Listing tabs');
    expect(summarizeTool(call('browser', { action: 'close' }), null, 'running', WS).verb).toBe('Closing browser');
  });

  it('console and screenshot meta', () => {
    expect(summarizeTool(call('browser', { action: 'console' }), result('browser', browserDisplay('console', { consoleErrors: 2 })), 'done', WS)).toMatchObject({
      verb: 'Read console',
      meta: '2 errors',
      badge: null,
    });
    expect(summarizeTool(call('browser', { action: 'console' }), result('browser', browserDisplay('console')), 'done', WS).meta).toBe('no errors');
    const shot = summarizeTool(
      call('browser', { action: 'screenshot' }),
      result('browser', browserDisplay('screenshot', { screenshot: img('img_1') })),
      'done',
      WS,
    );
    expect(shot).toMatchObject({ verb: 'Took a screenshot', meta: 'localhost:5173 · 1280×800' });
    expect(browserHeadline(browserDisplay('screenshot'))).toBe('Took a screenshot');
    expect(browserHeadline(browserDisplay('open'))).toBe('Opened');
    expect(browserHeadline(browserDisplay('mystery'))).toBe('Mystery');
  });
});

describe('summarizeTool — images', () => {
  it('view_image', () => {
    const r = result('view_image', { kind: 'image', images: [img('img_2', { width: 640, height: 480, source: 'file' })], caption: 'shots/a.png' }, {
      imageDescriptions: [{ imageId: 'img_2', model: 'qwen3-vl:latest', text: 'A chart' }],
    });
    expect(summarizeTool(call('view_image', { path: `${WS}\\shots\\a.png` }), r, 'done', WS)).toMatchObject({
      icon: 'image',
      verb: 'Viewed image',
      target: 'shots/a.png',
      meta: '640×480 · described by qwen3-vl',
    });
    expect(summarizeTool(call('view_image', { path: 'x.png' }), null, 'running', WS).verb).toBe('Viewing image');
  });

  it('take_screenshot of the browser and the screen', () => {
    const browser = result('take_screenshot', { kind: 'image', images: [img('img_3', { height: 2400 })], caption: 'Todo · http://localhost:5173/' });
    expect(summarizeTool(call('take_screenshot', { target: 'browser', full_page: true }), browser, 'done', WS)).toMatchObject({
      icon: 'screenshot',
      verb: 'Took a screenshot',
      meta: 'localhost:5173 · full page · 1280×2400',
    });
    const screen = result('take_screenshot', { kind: 'image', images: [img('img_4', { width: 1920, height: 1080, source: 'screen', origin: null })], caption: 'Screen' });
    expect(summarizeTool(call('take_screenshot', { target: 'screen' }), screen, 'done', WS)).toMatchObject({
      icon: 'screen',
      verb: 'Captured the screen',
      meta: '1920×1080',
    });
    expect(summarizeTool(call('take_screenshot', { target: 'screen' }), null, 'awaiting_approval', WS)).toMatchObject({
      verb: 'Capture the screen',
      badge: { text: 'Awaiting approval', tone: 'warning' },
    });
  });

  it('toolResultImages prefers display refs, then result.images', () => {
    const a = img('img_a');
    const b = img('img_b');
    expect(toolResultImages(result('view_image', { kind: 'image', images: [a], caption: null }, { images: [b] }))).toEqual([a]);
    expect(toolResultImages(result('view_image', { kind: 'image', images: [], caption: null }, { images: [b] }))).toEqual([b]);
    expect(toolResultImages(result('browser', browserDisplay('screenshot', { screenshot: a }), { images: [b] }))).toEqual([a]);
    expect(toolResultImages(result('browser', browserDisplay('open'), { images: [{ ...b, url: '' }] }))).toEqual([]);
    expect(toolResultImages(null)).toEqual([]);
  });
});

describe('userImageItems', () => {
  const base: Pick<UserMessage, 'images' | 'imageRefs' | 'imageDescriptions'> = {};

  it('uses stored refs with attachment names', () => {
    const items = userImageItems({
      ...base,
      images: [{ name: 'shot.png', mimeType: 'image/png', dataBase64: '' }],
      imageRefs: [img('img_u1', { source: 'user', origin: null })],
      imageDescriptions: [{ imageId: 'img_u1', model: 'qwen3-vl:latest', text: 'A button' }],
    });
    expect(items).toHaveLength(1);
    expect(items[0]).toMatchObject({ key: 'img_u1', src: '/api/images/img_u1.png', caption: 'shot.png', href: '/api/images/img_u1.png' });
    expect(items[0].descriptions).toHaveLength(1);
  });

  it('falls back to inline base64 for old messages and skips stored-but-unreferenced data', () => {
    const items = userImageItems({
      images: [
        { name: 'a.png', mimeType: 'image/png', dataBase64: 'AAAA' },
        { name: 'b.png', mimeType: 'image/png', dataBase64: '' },
      ],
    });
    expect(items).toEqual([
      { key: 'inline-0', src: 'data:image/png;base64,AAAA', alt: 'a.png', caption: 'a.png', href: null, descriptions: [] },
    ]);
    expect(userImageItems({})).toEqual([]);
  });
});

describe('rendering', () => {
  let ToolDisplayView: typeof import('../../src/web/components/messages/ToolDisplayView').ToolDisplayView;
  let UserMessageView: typeof import('../../src/web/components/messages/UserMessage').UserMessage;
  let panelLinkAvailable: typeof import('../../src/web/components/messages/ToolDisplayView').panelLinkAvailable;

  beforeAll(async () => {
    ({ ToolDisplayView, panelLinkAvailable } = await import('../../src/web/components/messages/ToolDisplayView'));
    ({ UserMessage: UserMessageView } = await import('../../src/web/components/messages/UserMessage'));
  });

  it('offers panel links only for the Code conversation on screen', () => {
    expect(panelLinkAvailable({ section: 'code', activeSessionId: 's1' }, 's1')).toBe(true);
    expect(panelLinkAvailable({ section: 'code', activeSessionId: 's2' }, 's1')).toBe(false);
    expect(panelLinkAvailable({ section: 'reinforce', activeSessionId: 's1' }, 's1')).toBe(false);
    expect(panelLinkAvailable({ section: 'code', activeSessionId: null }, 's1')).toBe(false);
  });

  it('image results show thumbnails and what the model saw', () => {
    const html = renderToStaticMarkup(
      createElement(ToolDisplayView, {
        display: { kind: 'image', images: [], caption: 'shots/a.png' },
        content: 'Image shots/a.png (640×480)',
        status: 'ok',
        images: [img('img_r1', { width: 640, height: 480 })],
        imageDescriptions: [{ imageId: 'img_r1', model: 'qwen3-vl:latest', text: 'A red button' }],
      }),
    );
    expect(html).toContain('class="lc-img-thumb"');
    expect(html).toContain('src="/api/images/img_r1.png"');
    expect(html).toContain('What the model saw');
    expect(html).toContain('A red button');
    expect(html).toContain('shots/a.png');
  });

  it('terminal results show the action and the screen', () => {
    const html = renderToStaticMarkup(
      createElement(ToolDisplayView, {
        display: termDisplay('send', 'npm init', { screen: 'package name: (proj)' }),
        content: 'Typed "npm init"',
        status: 'ok',
        sessionId: 's1',
      }),
    );
    expect(html).toContain('Typed');
    expect(html).toContain('<code class="lc-dt-card-code" title="npm init">npm init</code>');
    expect(html).toContain('in Terminal 1');
    expect(html).toContain('package name: (proj)');
    expect(html).toContain('>t1</span>');

    const failed = renderToStaticMarkup(
      createElement(ToolDisplayView, {
        display: termDisplay('send', 'x', { screen: '' }),
        content: 'Error: terminal t1 has exited',
        status: 'error',
        sessionId: 'other',
      }),
    );
    expect(failed).toContain('lc-longtext is-error');
    expect(failed).toContain('Error: terminal t1 has exited');
    expect(failed).not.toContain('Show terminal');
  });

  it('browser results show the URL, errors, screenshot and the read content', () => {
    const html = renderToStaticMarkup(
      createElement(ToolDisplayView, {
        display: browserDisplay('screenshot', { screenshot: img('img_b1'), consoleErrors: 1, summary: 'Took a screenshot of Todo' }),
        content: 'Screenshot of http://localhost:5173/',
        status: 'ok',
        sessionId: 's1',
      }),
    );
    expect(html).toContain('Took a screenshot');
    expect(html).toContain('localhost:5173');
    expect(html).toContain('1 console error');
    expect(html).toContain('src="/api/images/img_b1.png"');
    expect(html).toContain('Took a screenshot of Todo');
    expect(html).toContain('What the agent read');
  });

  it('user messages show stored images by URL', () => {
    const message: UserMessage = {
      id: 'u1',
      role: 'user',
      createdAt: 0,
      content: 'What is this?',
      images: [{ name: 'shot.png', mimeType: 'image/png', dataBase64: '' }],
      imageRefs: [img('img_u2', { source: 'user', origin: null })],
      imageDescriptions: [{ imageId: 'img_u2', model: 'qwen3-vl:latest', text: 'A login form' }],
    };
    const html = renderToStaticMarkup(createElement(UserMessageView, { message }));
    expect(html).toContain('src="/api/images/img_u2.png"');
    expect(html).toContain('aria-label="Open shot.png"');
    expect(html).toContain('What the model saw');
    expect(html).toContain('What is this?');
  });
});
