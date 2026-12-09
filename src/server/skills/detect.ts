import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

/**
 * Detects the creative and developer tools installed on this machine (SPEC-PHASE3 §23.1) so skills can carry the
 * exact executable paths. Pure file-system checks (known install roots + PATH), no process is started. Cached in
 * `<dataDir>/skills/_detected.json` and refreshed when older than a day or when asked.
 */

export interface DetectedApp {
  path: string | null;
  /** e.g. the version folder the path was found in */
  version?: string | null;
  /** Plain-words hint when something related but not the app itself was found */
  note?: string | null;
}

export interface DetectedApps {
  detectedAt: number;
  platform: string;
  apps: Record<string, DetectedApp>;
}

export const DETECTED_FILE = '_detected.json';
const ONE_DAY = 24 * 60 * 60 * 1000;

function exists(p: string): boolean {
  try {
    return fs.existsSync(p);
  } catch {
    return false;
  }
}

function listDirs(dir: string): string[] {
  try {
    return fs
      .readdirSync(dir, { withFileTypes: true })
      .filter((e) => e.isDirectory())
      .map((e) => e.name);
  } catch {
    return [];
  }
}

/** Newest-looking version folder name first (numeric-aware, e.g. "6000.1.0f1" > "2022.3.5f1", "UE_5.8" > "UE_5.7"). */
export function sortVersionsDesc(names: string[]): string[] {
  const key = (n: string) => n.match(/\d+/g)?.map(Number) ?? [];
  return [...names].sort((a, b) => {
    const ka = key(a), kb = key(b);
    for (let i = 0; i < Math.max(ka.length, kb.length); i++) {
      const d = (kb[i] ?? -1) - (ka[i] ?? -1);
      if (d !== 0) return d;
    }
    return b.localeCompare(a);
  });
}

function onPath(exe: string, env: NodeJS.ProcessEnv = process.env): string | null {
  const dirs = (env.PATH ?? env.Path ?? '').split(path.delimiter).filter(Boolean);
  const names = process.platform === 'win32' && !/\.[a-z]+$/i.test(exe) ? [`${exe}.exe`, `${exe}.cmd`, `${exe}.bat`] : [exe];
  for (const d of dirs) for (const n of names) {
    const p = path.join(d, n);
    if (exists(p)) return p;
  }
  return null;
}

/** First existing path among candidates (each may contain a `*` version segment resolved newest-first). */
function firstExisting(candidates: string[]): { path: string; version: string | null } | null {
  for (const c of candidates) {
    const star = c.indexOf('*');
    if (star < 0) {
      if (exists(c)) return { path: c, version: null };
      continue;
    }
    const base = c.slice(0, star), rest = c.slice(star + 1);
    const parent = path.dirname(`${base}x`);
    const prefix = path.basename(`${base}x`).slice(0, -1);
    for (const v of sortVersionsDesc(listDirs(parent).filter((n) => n.startsWith(prefix)))) {
      const p = path.join(parent, v) + rest;
      if (exists(p)) return { path: p, version: v };
    }
  }
  return null;
}

export interface DetectOptions {
  env?: NodeJS.ProcessEnv;
  programFiles?: string;
  programFilesX86?: string;
  localAppData?: string;
  home?: string;
  platform?: NodeJS.Platform;
  now?: number;
}

/** Runs every check and returns the result (does not write anything). */
export function detectApps(opts: DetectOptions = {}): DetectedApps {
  const env = opts.env ?? process.env;
  const pf = opts.programFiles ?? env.ProgramFiles ?? 'C:\\Program Files';
  const pf86 = opts.programFilesX86 ?? env['ProgramFiles(x86)'] ?? 'C:\\Program Files (x86)';
  const local = opts.localAppData ?? env.LOCALAPPDATA ?? path.join(os.homedir(), 'AppData', 'Local');
  const home = opts.home ?? os.homedir();
  const apps: Record<string, DetectedApp> = {};
  const put = (key: string, hit: { path: string; version?: string | null } | null, note?: string | null) => {
    apps[key] = { path: hit?.path ?? null, version: hit?.version ?? null, note: note ?? null };
  };

  put('unity_hub', firstExisting([path.join(pf, 'Unity Hub', 'Unity Hub.exe')]));
  put('unity_editor', firstExisting([path.join(pf, 'Unity', 'Hub', 'Editor', '*', 'Editor', 'Unity.exe')]));
  const hython = firstExisting([path.join(pf, 'Side Effects Software', 'Houdini *', 'bin', 'hython.exe'), path.join('C:\\', 'Houdini *', 'bin', 'hython.exe')]);
  const hengine = exists(path.join(pf, 'Side Effects Software', 'Houdini Engine'));
  put('houdini_hython', hython, !hython && hengine ? 'Only Houdini Engine (for Unreal) and the SideFX Launcher are installed — Houdini itself (hython/houdini.exe) was not found. Install Houdini from the Launcher.' : null);
  put('houdini_app', firstExisting([path.join(pf, 'Side Effects Software', 'Houdini *', 'bin', 'houdini.exe')]));
  put('houdini_launcher', firstExisting([path.join(pf, 'Side Effects Software', 'Launcher', 'bin', 'houdini_launcher.exe'), path.join(pf, 'Side Effects Software', 'Launcher', 'bin')]));
  put('blender', firstExisting([path.join(pf, 'Blender Foundation', 'Blender *', 'blender.exe')]) ?? (onPath('blender', env) ? { path: onPath('blender', env)! } : null));
  put('unreal_editor_cmd', firstExisting([path.join(pf, 'Epic Games', 'UE_*', 'Engine', 'Binaries', 'Win64', 'UnrealEditor-Cmd.exe')]));
  put('unreal_editor', firstExisting([path.join(pf, 'Epic Games', 'UE_*', 'Engine', 'Binaries', 'Win64', 'UnrealEditor.exe')]));
  put('unreal_build', firstExisting([path.join(pf, 'Epic Games', 'UE_*', 'Engine', 'Build', 'BatchFiles', 'Build.bat')]));
  put('unreal_uat', firstExisting([path.join(pf, 'Epic Games', 'UE_*', 'Engine', 'Build', 'BatchFiles', 'RunUAT.bat')]));
  put('comfyui', firstExisting([path.join(local, 'Programs', 'ComfyUI', 'ComfyUI.exe'), path.join(local, 'Programs', 'Comfy Desktop', 'ComfyUI.exe'), path.join(home, 'Documents', 'ComfyUI', 'main.py'), path.join(home, 'ComfyUI', 'main.py')]));
  put('docker', onPath('docker', env) ? { path: onPath('docker', env)! } : firstExisting([path.join(pf, 'Docker', 'Docker', 'resources', 'bin', 'docker.exe')]));
  put('vscode', onPath('code', env) ? { path: onPath('code', env)! } : firstExisting([path.join(local, 'Programs', 'Microsoft VS Code', 'bin', 'code.cmd'), path.join(pf, 'Microsoft VS Code', 'bin', 'code.cmd')]));
  put('cursor', firstExisting([path.join(local, 'Programs', 'cursor', 'Cursor.exe')]));
  put('python', onPath('python', env) ? { path: onPath('python', env)! } : firstExisting([path.join(local, 'Programs', 'Python', 'Python3*', 'python.exe')]));
  put('py_launcher', onPath('py', env) ? { path: onPath('py', env)! } : null);
  put('node', onPath('node', env) ? { path: onPath('node', env)! } : null);
  put('npm', onPath('npm', env) ? { path: onPath('npm', env)! } : null);
  put('git', onPath('git', env) ? { path: onPath('git', env)! } : firstExisting([path.join(pf, 'Git', 'cmd', 'git.exe')]));
  put('git_bash', firstExisting([path.join(pf, 'Git', 'bin', 'bash.exe'), path.join(pf86, 'Git', 'bin', 'bash.exe')]));
  put('powershell', onPath('pwsh', env) ? { path: onPath('pwsh', env)! } : onPath('powershell', env) ? { path: onPath('powershell', env)! } : null);
  put('ollama', onPath('ollama', env) ? { path: onPath('ollama', env)! } : firstExisting([path.join(local, 'Programs', 'Ollama', 'ollama.exe')]));
  put('dotnet', onPath('dotnet', env) ? { path: onPath('dotnet', env)! } : null);
  put('msbuild', firstExisting([path.join(pf, 'Microsoft Visual Studio', '*', 'Community', 'MSBuild', 'Current', 'Bin', 'MSBuild.exe'), path.join(pf, 'Microsoft Visual Studio', '*', 'Professional', 'MSBuild', 'Current', 'Bin', 'MSBuild.exe')]));

  return { detectedAt: opts.now ?? Date.now(), platform: opts.platform ?? process.platform, apps };
}

export function detectedFile(dataDir: string): string {
  return path.join(dataDir, 'skills', DETECTED_FILE);
}

/** Cached detection (refreshed when missing, older than `maxAgeMs`, or `force`). Never throws. */
export function loadDetectedApps(dataDir: string | null, opts: { maxAgeMs?: number; force?: boolean; detect?: () => DetectedApps } = {}): DetectedApps | null {
  const run = opts.detect ?? (() => detectApps());
  if (!dataDir) {
    try {
      return run();
    } catch {
      return null;
    }
  }
  const file = detectedFile(dataDir);
  if (!opts.force) {
    try {
      const cached = JSON.parse(fs.readFileSync(file, 'utf8')) as DetectedApps;
      if (cached && typeof cached.detectedAt === 'number' && Date.now() - cached.detectedAt < (opts.maxAgeMs ?? ONE_DAY) && cached.apps) return cached;
    } catch {
      /* re-detect */
    }
  }
  try {
    const fresh = run();
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, JSON.stringify(fresh, null, 2));
    return fresh;
  } catch {
    return null;
  }
}

/** One line per app for logs and the Skills panel. */
export function describeDetected(d: DetectedApps): string[] {
  return Object.entries(d.apps).map(([k, v]) => `${k}: ${v.path ?? 'not found'}${v.version ? ` (${v.version})` : ''}${v.note ? ` — ${v.note}` : ''}`);
}
