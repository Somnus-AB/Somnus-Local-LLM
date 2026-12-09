import fsp from 'node:fs/promises';
import path from 'node:path';
import type { BrowserState } from '../../shared/protocol';
import type { PermissionTarget, ToolContext, ToolDefinition, ToolResult } from './types';
import { resolveInWorkspace, toDisplayPath } from './paths';
import { abortError, argBool, argString, errorMessage, formatBytes, oneLine } from './shell';
import { imageDimensions, mimeTypeForExtension, sniffImageMimeType } from '../vision/images';
import { captureScreen, DEFAULT_SCREEN_MAX_WIDTH, type CaptureScreenOptions, type ScreenCapture } from '../vision/screen';

/** view_image and take_screenshot (SPEC-PHASE2 §P5). The agent loop stores the returned images. */

type Args = Record<string, unknown>;

export const MAX_VIEW_IMAGE_BYTES = 20 * 1024 * 1024;
export const SCREEN_RULE = 'screen';
export const SCREEN_ALWAYS_ALLOW_LABEL = 'Always allow screen captures in this session';
export const SCREEN_PERMISSION_TITLE = 'Capture your screen';

/** The parts of browser/manager.ts browserManager that take_screenshot uses. */
export interface BrowserScreenshotSource {
  getState(sessionId: string): BrowserState;
  screenshot(
    sessionId: string,
    opts?: { fullPage?: boolean; selector?: string },
  ): Promise<{ data: Buffer; width: number; height: number; url: string }>;
}

export interface ImageToolDeps {
  /** Loaded lazily so importing the tool registry does not load playwright */
  getBrowser(): Promise<BrowserScreenshotSource>;
  captureScreen(opts: CaptureScreenOptions): Promise<ScreenCapture>;
}

const defaultDeps: ImageToolDeps = {
  getBrowser: async () => (await import('../browser/manager')).browserManager,
  captureScreen: (opts) => captureScreen(opts),
};

function questionOf(args: Args): string | null {
  const q = argString(args?.question);
  return q && q.trim() ? q.trim() : null;
}

function dimsText(width: number | null | undefined, height: number | null | undefined): string {
  return width && height ? `${width}×${height}` : 'unknown size';
}

// ───────────────────────────── view_image ─────────────────────────────

export function createViewImageTool(): ToolDefinition<Args> {
  return {
    name: 'view_image',
    description:
      'Look at an image file (PNG, JPEG, WebP or GIF, at most 20 MB), e.g. a screenshot, a design mockup, a chart or an icon in the project. ' +
      'The image is shown to you (or described to you by a vision model if you cannot see images). ' +
      'Optionally pass a question about the image, e.g. {"path": "docs/mockup.png", "question": "Which fields does the form have?"}.',
    parameters: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Image file path, relative to the workspace or absolute.' },
        question: { type: 'string', description: 'Optional: what you want to find out from the image.' },
      },
      required: ['path'],
    },
    permission: 'read',
    allowedInPlanMode: true,
    describe: (args) => `View ${oneLine(args?.path ?? '')}`.trim(),
    permissionTarget: (args, ctx) => {
      const given = argString(args?.path)?.trim();
      return given ? { cls: 'read', path: resolveInWorkspace(ctx.workspace, given) } : { cls: 'read' };
    },
    async execute(args, ctx): Promise<ToolResult> {
      const given = (argString(args.path) ?? '').trim();
      if (!given) return { content: 'Error: "path" is required, e.g. {"path": "screenshots/home.png"}.', isError: true };
      const abs = resolveInWorkspace(ctx.workspace, given);
      const display = toDisplayPath(ctx.workspace, abs);

      let stat;
      try {
        stat = await fsp.stat(abs);
      } catch {
        return { content: `Error: file not found: ${display}. Check the path with list_directory or glob.`, isError: true };
      }
      if (stat.isDirectory()) {
        return { content: `Error: ${display} is a directory, not an image. Use glob (e.g. "**/*.png") to find image files.`, isError: true };
      }
      if (stat.size === 0) return { content: `Error: ${display} is empty.`, isError: true };
      if (stat.size > MAX_VIEW_IMAGE_BYTES) {
        return { content: `Error: ${display} is too large (${formatBytes(stat.size)}; at most 20 MB).`, isError: true };
      }
      if (ctx.signal.aborted) throw abortError();

      const data = await fsp.readFile(abs);
      const sniffed = sniffImageMimeType(data);
      if (!sniffed) {
        const byExt = mimeTypeForExtension(path.extname(abs));
        return {
          content: byExt
            ? `Error: ${display} does not contain valid ${byExt.slice(6).toUpperCase()} image data.`
            : `Error: ${display} is not a supported image. view_image reads PNG, JPEG, WebP and GIF files; use read_file for text files.`,
          isError: true,
        };
      }
      const dims = imageDimensions(data, sniffed);
      const question = questionOf(args);
      const lines = [`Image ${display} (${dimsText(dims?.width, dims?.height)}, ${formatBytes(data.length)})`];
      if (question) lines.push(`Question: ${question}`);
      return {
        content: lines.join('\n'),
        display: { kind: 'image', images: [], caption: display },
        images: [{ data, mimeType: sniffed, source: 'file', origin: abs }],
      };
    },
  };
}

// ───────────────────────────── take_screenshot ─────────────────────────────

function targetOf(args: Args): 'browser' | 'screen' | null {
  const t = (argString(args?.target) ?? '').trim().toLowerCase();
  if (t === 'browser' || t === 'page' || t === 'web') return 'browser';
  if (t === 'screen' || t === 'desktop' || t === 'display') return 'screen';
  return null;
}

async function browserScreenshot(args: Args, ctx: ToolContext, deps: ImageToolDeps): Promise<ToolResult> {
  let browser: BrowserScreenshotSource;
  try {
    browser = await deps.getBrowser();
  } catch (err) {
    return { content: `Error: the browser is not available: ${errorMessage(err)}`, isError: true };
  }
  const state = browser.getState(ctx.sessionId);
  if (!state?.open) {
    return {
      content: 'Error: no page is open in the browser — open a page with the browser tool first (action "open"), then take the screenshot.',
      isError: true,
    };
  }
  const fullPage = argBool(args.full_page, false);
  let shot: { data: Buffer; width: number; height: number; url: string };
  try {
    shot = await browser.screenshot(ctx.sessionId, { fullPage });
  } catch (err) {
    if (ctx.signal.aborted) throw abortError();
    return { content: `Error: could not take a screenshot of the page: ${errorMessage(err)}`, isError: true };
  }
  if (ctx.signal.aborted) throw abortError();
  const mimeType = sniffImageMimeType(shot.data) ?? 'image/png';
  const after = browser.getState(ctx.sessionId);
  const title = after?.title?.trim() || state.title?.trim() || '';
  const url = shot.url || after?.url || state.url || '';
  const errors = after?.consoleErrorCount ?? state.consoleErrorCount ?? 0;
  const lines = [
    `Screenshot of ${url || 'the page'}${title ? ` — "${title}"` : ''} (${dimsText(shot.width, shot.height)}${fullPage ? ', full page' : ''}).`,
  ];
  if (errors > 0) {
    lines.push(`The page has ${errors} console error${errors === 1 ? '' : 's'} — read them with the browser tool (action "console").`);
  }
  const question = questionOf(args);
  if (question) lines.push(`Question: ${question}`);
  return {
    content: lines.join('\n'),
    display: { kind: 'image', images: [], caption: title ? `${title} · ${url}` : url || 'Browser' },
    images: [{ data: shot.data, mimeType, source: 'browser', origin: url || null }],
  };
}

async function screenScreenshot(args: Args, ctx: ToolContext, deps: ImageToolDeps): Promise<ToolResult> {
  let shot: ScreenCapture;
  try {
    shot = await deps.captureScreen({ maxWidth: DEFAULT_SCREEN_MAX_WIDTH, signal: ctx.signal });
  } catch (err) {
    if (ctx.signal.aborted) throw abortError();
    return { content: `Error: ${errorMessage(err)}`, isError: true };
  }
  const lines = [`Screenshot of the screen (${dimsText(shot.width, shot.height)}).`];
  const question = questionOf(args);
  if (question) lines.push(`Question: ${question}`);
  return {
    content: lines.join('\n'),
    display: { kind: 'image', images: [], caption: 'Screen' },
    images: [{ data: shot.data, mimeType: sniffImageMimeType(shot.data) ?? 'image/png', source: 'screen', origin: null }],
  };
}

export function createTakeScreenshotTool(deps: ImageToolDeps = defaultDeps): ToolDefinition<Args> {
  return {
    name: 'take_screenshot',
    description:
      'Take a screenshot and look at it. target "browser": the page currently open in your browser (open it with the browser tool first) — use it to check how a web app looks after a change. ' +
      'target "screen": the whole computer screen, for desktop apps and games (the user is asked first). ' +
      'Optional: full_page (browser only, capture the whole scrollable page) and a question about what to look for, e.g. {"target": "browser", "question": "Is the new button visible and aligned?"}.',
    parameters: {
      type: 'object',
      properties: {
        target: { type: 'string', enum: ['browser', 'screen'], description: '"browser" (the open page) or "screen" (the whole screen).' },
        full_page: { type: 'boolean', description: 'Browser only: capture the full scrollable page (default false).' },
        question: { type: 'string', description: 'Optional: what you want to find out from the screenshot.' },
      },
      required: ['target'],
    },
    // Static fallback when permissionTarget is not consulted: treat as a screen capture (always asks unless bypass).
    permission: 'screen',
    allowedInPlanMode: true,
    describe: (args) => (targetOf(args) === 'screen' ? 'Screenshot of the screen' : 'Screenshot of the browser page'),
    permissionTarget: (args): PermissionTarget =>
      targetOf(args) === 'screen'
        ? { cls: 'screen', rule: SCREEN_RULE, label: SCREEN_ALWAYS_ALLOW_LABEL, description: SCREEN_PERMISSION_TITLE }
        : { cls: 'read' },
    async execute(args, ctx): Promise<ToolResult> {
      const target = targetOf(args);
      if (!target) {
        return { content: 'Error: "target" must be "browser" (the page open in your browser) or "screen" (the whole screen).', isError: true };
      }
      return target === 'browser' ? browserScreenshot(args, ctx, deps) : screenScreenshot(args, ctx, deps);
    },
  };
}

export const viewImageTool: ToolDefinition = createViewImageTool();
export const takeScreenshotTool: ToolDefinition = createTakeScreenshotTool();
