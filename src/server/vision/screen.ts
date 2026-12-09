import { execFile, spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { killProcessTree } from '../tools/shell';
import { imageDimensions } from './images';

/** Screen capture for the take_screenshot tool (SPEC-PHASE2 §P5 screen.ts). */

export interface ScreenCapture {
  /** PNG bytes */
  data: Buffer;
  width: number;
  height: number;
}

export interface CaptureScreenOptions {
  /** Scale down so the width is at most this (default 1920) */
  maxWidth?: number;
  signal?: AbortSignal;
  /** Default 30 s */
  timeoutMs?: number;
}

export const DEFAULT_SCREEN_MAX_WIDTH = 1920;
const DEFAULT_TIMEOUT_MS = 30_000;

function abortError(): DOMException {
  return new DOMException('Aborted', 'AbortError');
}

/**
 * PowerShell script: DPI aware (physical pixels), whole virtual screen (all monitors), optional high-quality bicubic
 * downscale, saved as PNG to $env:LC_SCREEN_OUT. Prints "<width>x<height>".
 */
export function buildWindowsCaptureScript(): string {
  return [
    "$ErrorActionPreference = 'Stop'",
    "$ProgressPreference = 'SilentlyContinue'",
    "Add-Type -Namespace LocalClaudeScreen -Name Dpi -MemberDefinition '[DllImport(\"user32.dll\")] public static extern bool SetProcessDPIAware();'",
    '[void][LocalClaudeScreen.Dpi]::SetProcessDPIAware()',
    'Add-Type -AssemblyName System.Windows.Forms',
    'Add-Type -AssemblyName System.Drawing',
    '$out = $env:LC_SCREEN_OUT',
    '$maxWidth = [int]$env:LC_SCREEN_MAX_WIDTH',
    '$vs = [System.Windows.Forms.SystemInformation]::VirtualScreen',
    "if ($vs.Width -le 0 -or $vs.Height -le 0) { throw 'No screen is available.' }",
    '$bmp = New-Object System.Drawing.Bitmap -ArgumentList $vs.Width, $vs.Height',
    'try {',
    '  $g = [System.Drawing.Graphics]::FromImage($bmp)',
    '  try { $g.CopyFromScreen($vs.Left, $vs.Top, 0, 0, $bmp.Size, [System.Drawing.CopyPixelOperation]::SourceCopy) } finally { $g.Dispose() }',
    '  $final = $bmp',
    '  if ($maxWidth -gt 0 -and $vs.Width -gt $maxWidth) {',
    '    $w = $maxWidth',
    '    $h = [int][Math]::Max(1, [Math]::Round($vs.Height * $maxWidth / $vs.Width))',
    '    $final = New-Object System.Drawing.Bitmap -ArgumentList $w, $h',
    '    $g2 = [System.Drawing.Graphics]::FromImage($final)',
    '    try {',
    '      $g2.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic',
    '      $g2.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::HighQuality',
    '      $g2.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality',
    '      $g2.CompositingQuality = [System.Drawing.Drawing2D.CompositingQuality]::HighQuality',
    '      $g2.DrawImage($bmp, 0, 0, $w, $h)',
    '    } finally { $g2.Dispose() }',
    '  }',
    '  $final.Save($out, [System.Drawing.Imaging.ImageFormat]::Png)',
    '  Write-Output ("{0}x{1}" -f $final.Width, $final.Height)',
    '  if (-not [object]::ReferenceEquals($final, $bmp)) { $final.Dispose() }',
    '} finally { $bmp.Dispose() }',
  ].join('\n');
}

function powershellPath(): string {
  const root = process.env.SystemRoot ?? process.env.windir;
  if (root) {
    const candidate = path.win32.join(root, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe');
    try {
      if (fs.existsSync(candidate)) return candidate;
    } catch {
      /* fall back to PATH */
    }
  }
  return 'powershell.exe';
}

interface RunResult {
  code: number | null;
  stdout: string;
  stderr: string;
}

/** Runs a program we start ourselves; on timeout/abort only that process tree is killed. */
function runOwnProcess(
  file: string,
  args: string[],
  opts: { env?: NodeJS.ProcessEnv; timeoutMs: number; signal?: AbortSignal },
): Promise<RunResult> {
  return new Promise<RunResult>((resolve, reject) => {
    if (opts.signal?.aborted) {
      reject(abortError());
      return;
    }
    let stdout = '';
    let stderr = '';
    let settled = false;
    const child = spawn(file, args, {
      env: opts.env ?? process.env,
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
    });
    const finish = (fn: () => void) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      opts.signal?.removeEventListener('abort', onAbort);
      fn();
    };
    const kill = () => {
      if (child.pid) void killProcessTree(child.pid);
    };
    const onAbort = () => {
      kill();
      finish(() => reject(abortError()));
    };
    const timer = setTimeout(() => {
      kill();
      finish(() => reject(new Error(`Screen capture timed out after ${Math.round(opts.timeoutMs / 1000)} s.`)));
    }, opts.timeoutMs);
    timer.unref?.();
    opts.signal?.addEventListener('abort', onAbort, { once: true });
    child.stdout?.setEncoding('utf8');
    child.stderr?.setEncoding('utf8');
    child.stdout?.on('data', (d: string) => {
      if (stdout.length < 64_000) stdout += d;
    });
    child.stderr?.on('data', (d: string) => {
      if (stderr.length < 64_000) stderr += d;
    });
    child.on('error', (err) => finish(() => reject(err)));
    child.on('close', (code) => finish(() => resolve({ code, stdout, stderr })));
  });
}

function execQuiet(file: string, args: string[], timeoutMs: number): Promise<boolean> {
  return new Promise((resolve) => {
    try {
      execFile(file, args, { timeout: timeoutMs, windowsHide: true }, (err) => resolve(!err));
    } catch {
      resolve(false);
    }
  });
}

/** First meaningful line of a PowerShell error record (drops the "At line:…" position details). */
export function summarizePowerShellError(stderr: string): string {
  const lines = stderr
    .replace(/\r/g, '')
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l && !/^(At line:|\+|CategoryInfo|FullyQualifiedErrorId|~)/.test(l));
  return (lines[0] ?? '').replace(/^Exception calling "[^"]+" with "\d+" argument\(s\): /, '').replace(/^"|"$/g, '');
}

async function readCapture(file: string): Promise<ScreenCapture> {
  const data = await fsp.readFile(file);
  const dims = imageDimensions(data, 'image/png');
  if (!dims) throw new Error('The screen capture did not produce a valid PNG image.');
  return { data, width: dims.width, height: dims.height };
}

async function captureWindows(out: string, maxWidth: number, timeoutMs: number, signal?: AbortSignal): Promise<ScreenCapture> {
  const encoded = Buffer.from(buildWindowsCaptureScript(), 'utf16le').toString('base64');
  const result = await runOwnProcess(
    powershellPath(),
    ['-NoLogo', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', encoded],
    { env: { ...process.env, LC_SCREEN_OUT: out, LC_SCREEN_MAX_WIDTH: String(maxWidth) }, timeoutMs, signal },
  );
  if (result.code !== 0 || !fs.existsSync(out)) {
    const detail = summarizePowerShellError(result.stderr) || `PowerShell exited with code ${result.code}`;
    const hint = /handle is invalid|desktop|access is denied/i.test(detail)
      ? ' The screen may be locked or not available to this process.'
      : '';
    throw new Error(`Screen capture failed: ${detail}.${hint}`);
  }
  return readCapture(out);
}

async function captureMac(out: string, maxWidth: number, timeoutMs: number, signal?: AbortSignal): Promise<ScreenCapture> {
  const result = await runOwnProcess('screencapture', ['-x', '-t', 'png', out], { timeoutMs, signal });
  if (result.code !== 0 || !fs.existsSync(out)) {
    throw new Error(
      `Screen capture failed: ${result.stderr.trim() || `screencapture exited with code ${result.code}`}. Allow screen recording for this app in System Settings → Privacy & Security.`,
    );
  }
  let capture = await readCapture(out);
  if (capture.width > maxWidth && (await execQuiet('sips', ['--resampleWidth', String(maxWidth), out], timeoutMs))) {
    capture = await readCapture(out);
  }
  return capture;
}

async function captureLinux(out: string, maxWidth: number, timeoutMs: number, signal?: AbortSignal): Promise<ScreenCapture> {
  const attempts: [string, string[]][] = [
    ['gnome-screenshot', ['-f', out]],
    ['grim', [out]],
    ['import', ['-window', 'root', out]],
    ['scrot', ['--overwrite', out]],
  ];
  const problems: string[] = [];
  for (const [file, args] of attempts) {
    try {
      const result = await runOwnProcess(file, args, { timeoutMs, signal });
      if (result.code === 0 && fs.existsSync(out)) {
        let capture = await readCapture(out);
        if (capture.width > maxWidth && (await execQuiet('convert', [out, '-resize', `${maxWidth}x`, out], timeoutMs))) {
          capture = await readCapture(out);
        }
        return capture;
      }
      problems.push(`${file}: exit code ${result.code}`);
    } catch (err) {
      if ((err as { name?: string })?.name === 'AbortError') throw err;
      problems.push(`${file}: ${(err as Error).message}`);
    }
  }
  throw new Error(
    `Screen capture failed: no screenshot tool worked (${problems.join('; ')}). Install gnome-screenshot, grim, ImageMagick (import) or scrot.`,
  );
}

/** Captures the whole screen (all monitors) as PNG, scaled so width ≤ maxWidth. Throws a friendly Error. */
export async function captureScreen(opts: CaptureScreenOptions = {}): Promise<ScreenCapture> {
  const maxWidth = Number.isFinite(opts.maxWidth) && (opts.maxWidth ?? 0) > 0 ? Math.floor(opts.maxWidth!) : DEFAULT_SCREEN_MAX_WIDTH;
  const timeoutMs = Number.isFinite(opts.timeoutMs) && (opts.timeoutMs ?? 0) > 0 ? opts.timeoutMs! : DEFAULT_TIMEOUT_MS;
  if (opts.signal?.aborted) throw abortError();
  const out = path.join(os.tmpdir(), `localclaude-screen-${process.pid}-${randomBytes(6).toString('hex')}.png`);
  try {
    switch (process.platform) {
      case 'win32':
        return await captureWindows(out, maxWidth, timeoutMs, opts.signal);
      case 'darwin':
        return await captureMac(out, maxWidth, timeoutMs, opts.signal);
      default:
        return await captureLinux(out, maxWidth, timeoutMs, opts.signal);
    }
  } finally {
    await fsp.rm(out, { force: true }).catch(() => {});
  }
}
