import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import type { TrainingEnvStatus } from '../../shared/protocol';
import { HttpError } from '../security';
import { probeCommand, runProcess, venvPython, type PythonRunner } from './python';
import type { TrainingPaths } from './types';
import { createThrottle, isPlainObject, readJsonSync, removePath, writeJson } from './util';

/**
 * Training environment (SPEC-PHASE3.md §5.2 "env.ts"): fast cached detection and a user-initiated, resumable setup:
 *  1. uv  2. `uv venv <venv> --python 3.12 --seed`  3. PyTorch (AMD ROCm Windows wheels exactly as AMD documents,
 *  CUDA or CPU wheels)  4. training packages with torch pinned by a constraints file (never replaces torch)
 *  5. llama.cpp GGUF converter  6. probe_env.py → TrainingEnvStatus.
 */

// ───────────────────────────── constants ─────────────────────────────

/** Packages reported in TrainingEnvStatus.packages. */
export const ENV_PACKAGES = ['torch', 'transformers', 'peft', 'trl', 'datasets', 'accelerate', 'safetensors', 'huggingface_hub', 'gguf', 'unsloth'] as const;

/** Needed to run LoRA / RL jobs. */
export const REQUIRED_PACKAGES = ['torch', 'transformers', 'peft', 'trl', 'datasets', 'accelerate', 'safetensors'] as const;

/** Installed after torch (with torch pinned). */
export const TRAINING_PACKAGES = ['transformers', 'peft', 'trl', 'datasets', 'accelerate', 'safetensors', 'huggingface_hub', 'sentencepiece', 'protobuf'];

/**
 * AMD's native Windows PyTorch wheels for Radeon RX 7000/9000 — commands exactly as documented at
 * https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html
 * (ROCm 7.2.1; Python 3.12; AMD Software: Adrenalin Edition 26.2.2 or newer).
 *   Step 1: pip install --no-cache-dir <ROCm SDK wheels>      Step 2: pip install --no-cache-dir <torch wheels>
 *   Verify: torch.cuda.is_available() and torch.cuda.get_device_name(0)
 */
export const ROCM_WINDOWS = {
  rocmVersion: '7.2.1',
  pythonVersion: '3.12',
  minDriver: '26.2.2',
  docsUrl: 'https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html',
  sdkWheels: [
    'https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl',
    'https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl',
    'https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl',
    'https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm-7.2.1.tar.gz',
  ],
  torchWheels: [
    'https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl',
    'https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchaudio-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl',
    'https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl',
  ],
} as const;

export const PYTORCH_CPU_INDEX = 'https://download.pytorch.org/whl/cpu';
export const PYTORCH_CUDA_INDEX = 'https://download.pytorch.org/whl/cu128';
export const PYTORCH_ROCM_LINUX_INDEX = 'https://download.pytorch.org/whl/rocm6.4';
export const LLAMA_CPP_REPO = 'https://github.com/ggml-org/llama.cpp';
const VENV_PYTHON_VERSION = '3.12';
const LOW_DISK_GB = 20;
const STATUS_STALE_MS = 10 * 60 * 1000;
const PROBE_TIMEOUT_MS = 180_000;

// ───────────────────────────── probe parsing ─────────────────────────────

export interface ProbeTorch {
  importable: boolean;
  version: string | null;
  cudaAvailable: boolean;
  hipVersion: string | null;
  cudaVersion: string | null;
  deviceName: string | null;
  memoryGb: number | null;
  gpuWorks: boolean;
}

export interface ProbeResult {
  python: string | null;
  executable: string | null;
  packages: Record<string, string | null>;
  torch: ProbeTorch;
  converter: { path: string | null; available: boolean };
  errors: string[];
}

const str = (v: unknown): string | null => (typeof v === 'string' && v ? v : null);
const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);

/** Parses probe_env.py's `result` event (tolerant of missing fields). */
export function parseProbeResult(raw: unknown): ProbeResult | null {
  if (!isPlainObject(raw)) return null;
  const packages: Record<string, string | null> = {};
  if (isPlainObject(raw.packages)) {
    for (const [k, v] of Object.entries(raw.packages)) packages[k] = str(v);
  }
  const t = isPlainObject(raw.torch) ? raw.torch : {};
  const c = isPlainObject(raw.converter) ? raw.converter : {};
  return {
    python: str(raw.python),
    executable: str(raw.executable),
    packages,
    torch: {
      importable: t.importable === true,
      version: str(t.version),
      cudaAvailable: t.cuda_available === true,
      hipVersion: str(t.hip_version),
      cudaVersion: str(t.cuda_version),
      deviceName: str(t.device_name),
      memoryGb: num(t.memory_gb),
      gpuWorks: t.gpu_works === true,
    },
    converter: { path: str(c.path), available: c.available === true },
    errors: Array.isArray(raw.errors) ? raw.errors.filter((e): e is string => typeof e === 'string') : [],
  };
}

export type TorchFlavor = 'rocm' | 'cuda' | 'cpu';

/** Which PyTorch build is installed (from the version string / torch.version). */
export function installedTorchFlavor(torch: Pick<ProbeTorch, 'version' | 'hipVersion' | 'cudaVersion'>): TorchFlavor | null {
  if (!torch.version) return null;
  if (torch.hipVersion || /\+rocm/i.test(torch.version)) return 'rocm';
  if (torch.cudaVersion || /\+cu\d/i.test(torch.version)) return 'cuda';
  return 'cpu';
}

/** What torch actually uses right now. */
export function torchDevice(torch: ProbeTorch): TrainingEnvStatus['device'] {
  if (!torch.importable) return null;
  if (torch.cudaAvailable) return torch.hipVersion ? 'rocm' : 'cuda';
  return 'cpu';
}

export function parsePyvenvCfg(text: string): { version: string | null; home: string | null } {
  let version: string | null = null;
  let home: string | null = null;
  for (const line of text.split(/\r?\n/)) {
    const m = /^\s*([\w-]+)\s*=\s*(.*?)\s*$/.exec(line);
    if (!m) continue;
    const key = m[1].toLowerCase();
    if (key === 'version_info' || (key === 'version' && !version)) version = m[2];
    if (key === 'home') home = m[2];
  }
  return { version, home };
}

// ───────────────────────────── GPU detection ─────────────────────────────

export interface SystemGpu {
  vendor: 'amd' | 'nvidia' | 'intel' | 'apple' | 'other';
  name: string;
  memoryGb: number | null;
  integrated: boolean;
}

export function gpuVendor(name: string): SystemGpu['vendor'] {
  if (/nvidia|geforce|quadro|tesla|\brtx\b/i.test(name)) return 'nvidia';
  if (/\bamd\b|radeon|advanced micro devices/i.test(name)) return 'amd';
  if (/intel|\barc\b/i.test(name)) return 'intel';
  return 'other';
}

const VIRTUAL_ADAPTER = /displaylink|basic display|basic render|parsec|virtual|remote|citrix|vmware|hyper-v|idd/i;

/** The discrete GPU to train on (largest memory among NVIDIA/AMD), else any adapter. */
export function pickPrimaryGpu(names: string[], memory: { name: string; bytes: number }[]): SystemGpu | null {
  const gpus: SystemGpu[] = [];
  for (const name of [...new Set(names.map((n) => n.trim()).filter(Boolean))]) {
    if (VIRTUAL_ADAPTER.test(name)) continue;
    const mem = memory.find((m) => m.name.trim().toLowerCase() === name.toLowerCase());
    const memoryGb = mem && mem.bytes > 0 ? Math.round((mem.bytes / 1024 ** 3) * 10) / 10 : null;
    const vendor = gpuVendor(name);
    const integrated =
      (vendor === 'amd' && /radeon\(tm\) graphics|radeon graphics|vega \d+ graphics/i.test(name) && !/rx\s?\d/i.test(name)) ||
      (vendor === 'intel' && !/\barc\b/i.test(name)) ||
      (memoryGb !== null && memoryGb < 2);
    gpus.push({ vendor, name, memoryGb, integrated });
  }
  if (gpus.length === 0) return null;
  const score = (g: SystemGpu) => (g.integrated ? 0 : 1000) + (g.vendor === 'nvidia' || g.vendor === 'amd' ? 100 : 0) + (g.memoryGb ?? 0);
  return gpus.sort((a, b) => score(b) - score(a))[0];
}

const WINDOWS_GPU_SCRIPT = [
  "$ErrorActionPreference='SilentlyContinue'",
  '$names = @(Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name })',
  "$mem = @(Get-ItemProperty -Path 'HKLM:\\SYSTEM\\ControlSet001\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' | Where-Object { $_.'HardwareInformation.qwMemorySize' } | ForEach-Object { [pscustomobject]@{ name = [string]$_.DriverDesc; bytes = [int64]$_.'HardwareInformation.qwMemorySize' } })",
  '[pscustomobject]@{ names = $names; memory = $mem } | ConvertTo-Json -Compress -Depth 4',
].join('; ');

/**
 * Apple Silicon: the GPU shares the main memory. macOS lets it use about two thirds of it on smaller Macs and about
 * three quarters on larger ones; that share is what Ollama can put model weights in.
 */
export function appleSiliconGpu(chip: string, ramGb: number): SystemGpu {
  const share = ramGb > 36 ? 0.75 : 0.67;
  return { vendor: 'apple', name: chip, memoryGb: Math.round(ramGb * share * 10) / 10, integrated: false };
}

export async function detectSystemGpu(): Promise<SystemGpu | null> {
  if (process.platform === 'darwin') {
    const brand = probeCommand('sysctl', ['-n', 'machdep.cpu.brand_string'], 5000);
    const chip = brand && brand.code === 0 ? brand.output.trim() : '';
    // Intel Macs: Ollama runs models on the processor there.
    return /^Apple/.test(chip) ? appleSiliconGpu(chip, os.totalmem() / 1024 ** 3) : null;
  }
  if (process.platform === 'win32') {
    let output = '';
    const res = await runProcess('powershell.exe', ['-NoLogo', '-NoProfile', '-NonInteractive', '-Command', WINDOWS_GPU_SCRIPT], {
      timeoutMs: 20000,
      onStdout: (line) => {
        output += line;
      },
    });
    if (res.exitCode !== 0 || !output.trim()) return null;
    try {
      const parsed = JSON.parse(output) as { names?: unknown; memory?: unknown };
      const names = (Array.isArray(parsed.names) ? parsed.names : [parsed.names]).filter((n): n is string => typeof n === 'string');
      const memRaw = Array.isArray(parsed.memory) ? parsed.memory : parsed.memory ? [parsed.memory] : [];
      const memory = memRaw
        .filter(isPlainObject)
        .map((m) => ({ name: String(m.name ?? ''), bytes: Number(m.bytes ?? 0) }))
        .filter((m) => m.name && Number.isFinite(m.bytes));
      return pickPrimaryGpu(names, memory);
    } catch {
      return null;
    }
  }
  if (process.platform === 'linux') {
    const out = probeCommand('lspci', [], 5000);
    if (!out || out.code !== 0) return null;
    const names = out.output
      .split('\n')
      .filter((l) => /vga compatible|3d controller|display controller/i.test(l))
      .map((l) => l.replace(/^.*?:\s*/, '').replace(/^.*?controller:\s*/i, ''));
    return pickPrimaryGpu(names, []);
  }
  return null;
}

// ───────────────────────────── install planning ─────────────────────────────

export type SetupDevice = 'auto' | 'gpu' | 'cpu';

export function chooseTorchFlavor(
  device: SetupDevice,
  gpu: SystemGpu | null,
  platform: NodeJS.Platform = process.platform,
): { flavor: TorchFlavor; note: string | null } | { error: string } {
  const discrete = gpu && !gpu.integrated ? gpu : null;
  const gpuFlavor: TorchFlavor | null =
    discrete?.vendor === 'nvidia' && (platform === 'win32' || platform === 'linux')
      ? 'cuda'
      : discrete?.vendor === 'amd' && (platform === 'win32' || platform === 'linux')
        ? 'rocm'
        : null;
  if (device === 'cpu') return { flavor: 'cpu', note: null };
  if (device === 'gpu') {
    if (!gpuFlavor) {
      return {
        error: discrete
          ? `GPU training is not supported for ${discrete.name} on this platform. Choose CPU (or Auto).`
          : 'No supported NVIDIA or AMD GPU was detected. Choose CPU (or Auto).',
      };
    }
    return { flavor: gpuFlavor, note: null };
  }
  if (gpuFlavor) return { flavor: gpuFlavor, note: `Detected ${discrete!.name} → PyTorch ${gpuFlavor === 'rocm' ? 'ROCm' : 'CUDA'}.` };
  return { flavor: 'cpu', note: discrete ? `${discrete.name} is not supported for training; using the CPU build.` : 'No supported GPU detected; using the CPU build.' };
}

export interface InstallStep {
  label: string;
  /** 'pip' = `<venv python> -m pip …`; 'uv' = `uv pip install --python <venv python> …` */
  tool: 'pip' | 'uv';
  /** arguments after `pip` (pip tool) or after `uv pip install --python <py>` (uv tool) */
  args: string[];
}

export function planTorchInstall(flavor: TorchFlavor, platform: NodeJS.Platform = process.platform): InstallStep[] {
  if (flavor === 'rocm' && platform === 'win32') {
    return [
      { label: `ROCm ${ROCM_WINDOWS.rocmVersion} SDK for Windows`, tool: 'pip', args: ['install', '--no-cache-dir', ...ROCM_WINDOWS.sdkWheels] },
      { label: `PyTorch for ROCm ${ROCM_WINDOWS.rocmVersion}`, tool: 'pip', args: ['install', '--no-cache-dir', ...ROCM_WINDOWS.torchWheels] },
    ];
  }
  if (flavor === 'rocm') {
    return [{ label: 'PyTorch for ROCm (Linux)', tool: 'uv', args: ['torch', 'torchvision', 'torchaudio', '--index-url', PYTORCH_ROCM_LINUX_INDEX] }];
  }
  if (flavor === 'cuda') {
    return [{ label: 'PyTorch for CUDA', tool: 'uv', args: ['torch', 'torchvision', 'torchaudio', '--index-url', PYTORCH_CUDA_INDEX] }];
  }
  if (platform === 'darwin') return [{ label: 'PyTorch', tool: 'uv', args: ['torch'] }];
  return [{ label: 'PyTorch (CPU)', tool: 'uv', args: ['torch', '--index-url', PYTORCH_CPU_INDEX] }];
}

/** constraints.txt content pinning the installed torch family (and optionally more packages) to exact versions. */
export function buildConstraints(packages: Record<string, string | null>, names: readonly string[]): string {
  return (
    names
      .filter((n) => packages[n])
      .map((n) => `${n}==${packages[n]}`)
      .join('\n') + '\n'
  );
}

const TORCH_FAMILY = /^(torch|torchvision|torchaudio|triton)(\[|$)/i;

/**
 * Package names from a pip requirements file (recursively following `-r`), with versions, markers and the torch
 * family removed — so installing them can't replace the installed torch or downgrade training packages.
 */
export function collectRequirementNames(entryFile: string, readFile: (file: string) => string | null, seen = new Set<string>()): string[] {
  const key = path.resolve(entryFile).toLowerCase();
  if (seen.has(key)) return [];
  seen.add(key);
  const text = readFile(entryFile);
  if (text === null) return [];
  const names: string[] = [];
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.replace(/\s+#.*$/, '').trim();
    if (!line || line.startsWith('#')) continue;
    const include = /^(?:-r|--requirement)\s*=?\s*(.+)$/.exec(line);
    if (include) {
      names.push(...collectRequirementNames(path.resolve(path.dirname(entryFile), include[1].trim()), readFile, seen));
      continue;
    }
    if (line.startsWith('-')) continue;
    const m = /^([A-Za-z0-9][A-Za-z0-9._-]*(?:\[[^\]]*\])?)/.exec(line);
    if (!m) continue;
    if (TORCH_FAMILY.test(m[1])) continue;
    names.push(m[1]);
  }
  return [...new Set(names)];
}

// ───────────────────────────── status composition ─────────────────────────────

export interface EnvStatusInput {
  paths: TrainingPaths;
  checkedAt: number;
  systemPython: { path: string; version: string } | null;
  venvExists: boolean;
  venvPythonVersion: string | null;
  probe: ProbeResult | null;
  systemGpu: SystemGpu | null;
  diskFreeGb: number | null;
  setupRunning: boolean;
  setupError: string | null;
}

export function composeEnvStatus(input: EnvStatusInput): TrainingEnvStatus {
  const probe = input.venvExists ? input.probe : null;
  const packages: Record<string, string | null> = {};
  for (const name of ENV_PACKAGES) packages[name] = probe?.packages[name] ?? null;
  const device = probe ? torchDevice(probe.torch) : null;
  const issues: string[] = [];

  if (!input.venvExists) {
    if (!input.systemPython) {
      issues.push('Python was not found. Install Python 3.10 or newer (python.org) — setup uses it to install uv, which downloads Python 3.12 for the training environment.');
    }
    issues.push('The training environment is not set up yet. Click "Set up training environment" (downloads several GB).');
  } else if (!probe) {
    issues.push('The training environment has not been checked yet. Click Refresh.');
  } else {
    const missing = REQUIRED_PACKAGES.filter((p) => !packages[p]);
    if (missing.length) issues.push(`Missing Python packages: ${missing.join(', ')}. Run the setup again.`);
    if (packages.torch && !probe.torch.importable) issues.push('PyTorch is installed but fails to import. Run the setup again.');
    const gpu = input.systemGpu && !input.systemGpu.integrated ? input.systemGpu : null;
    if (device === 'cpu' && gpu && (gpu.vendor === 'amd' || gpu.vendor === 'nvidia')) {
      const flavor = probe ? installedTorchFlavor(probe.torch) : null;
      if (flavor === 'rocm') {
        issues.push(
          `PyTorch ROCm is installed but cannot use ${gpu.name} (torch.cuda.is_available() is False). Update AMD Software: Adrenalin Edition to ${ROCM_WINDOWS.minDriver} or newer and restart.`,
        );
      } else if (flavor === 'cuda') {
        issues.push(`PyTorch CUDA is installed but cannot use ${gpu.name}. Update the NVIDIA driver and restart.`);
      } else {
        issues.push(`PyTorch is using the CPU although ${gpu.name} was detected. Run the setup with device GPU for much faster training.`);
      }
    }
    if (probe.torch.cudaAvailable && !probe.torch.gpuWorks) {
      issues.push('The GPU is visible to PyTorch but a test computation failed. Training will likely fail on the GPU.');
    }
    if (!probe.converter.available) {
      issues.push(
        'The llama.cpp GGUF converter is not installed: models whose architecture Ollama cannot import directly (e.g. Qwen2) cannot be exported. Run the setup again (needs git).',
      );
    }
    for (const e of probe.errors) issues.push(e);
  }
  if (input.diskFreeGb !== null && input.diskFreeGb < LOW_DISK_GB) {
    issues.push(`Only ${input.diskFreeGb} GB of disk space is free. Training needs room for models and checkpoints (20 GB+ recommended).`);
  }
  if (input.setupError) issues.push(`Setup failed: ${input.setupError}`);

  const ready =
    input.venvExists && !!probe && probe.torch.importable && REQUIRED_PACKAGES.every((p) => !!packages[p]) && !input.setupRunning;
  return {
    checkedAt: input.checkedAt,
    python: {
      found: !!input.systemPython || !!probe?.python,
      version: input.systemPython?.version ?? null,
      path: input.systemPython?.path ?? null,
    },
    venv: { exists: input.venvExists, path: input.paths.venv, pythonVersion: input.venvPythonVersion ?? probe?.python ?? null },
    packages,
    device,
    gpuName: probe?.torch.deviceName ?? input.systemGpu?.name ?? null,
    gpuMemoryGb: probe?.torch.memoryGb ?? input.systemGpu?.memoryGb ?? null,
    converter: { available: !!probe?.converter.available, path: probe?.converter.path ?? null },
    diskFreeGb: input.diskFreeGb,
    setupRunning: input.setupRunning,
    ready,
    issues,
  };
}

// ───────────────────────────── system helpers ─────────────────────────────

export function diskFreeGb(dir: string): number | null {
  let probeDir = dir;
  while (!fs.existsSync(probeDir)) {
    const parent = path.dirname(probeDir);
    if (parent === probeDir) return null;
    probeDir = parent;
  }
  try {
    const s = fs.statfsSync(probeDir);
    return Math.round(((Number(s.bavail) * Number(s.bsize)) / 1024 ** 3) * 10) / 10;
  } catch {
    return null;
  }
}

interface PythonCommand {
  file: string;
  prefix: string[];
  path: string;
  version: string;
}

/** A system Python ≥ 3.8 (py launcher, python, python3), skipping the Microsoft Store alias. */
export function findSystemPython(): PythonCommand | null {
  const candidates: [string, string[]][] =
    process.platform === 'win32' ? [['py', ['-3']], ['python', []], ['python3', []]] : [['python3', []], ['python', []]];
  for (const [file, prefix] of candidates) {
    const res = probeCommand(file, [...prefix, '-c', 'import sys; print(sys.executable); print(sys.version.split()[0])'], 15000);
    if (!res || res.code !== 0) continue;
    const [exe, version] = res.output.split(/\r?\n/).map((s) => s.trim());
    if (!exe || !version || /windowsapps/i.test(exe)) continue;
    const [maj, min] = version.split('.').map(Number);
    if (maj < 3 || (maj === 3 && min < 8)) continue;
    return { file, prefix, path: exe, version };
  }
  return null;
}

function quoteArg(a: string): string {
  return /[\s"]/.test(a) ? `"${a.replace(/"/g, '\\"')}"` : a;
}

// ───────────────────────────── manager ─────────────────────────────

export interface EnvManagerOptions {
  paths: TrainingPaths;
  /** python/ folder (null → probe_env.py unavailable) */
  pythonDir: string | null;
  /** runs modules with the venv interpreter */
  python: PythonRunner;
  emitStatus(status: TrainingEnvStatus): void;
  emitLog(chunk: string): void;
  detectGpu?(): Promise<SystemGpu | null>;
  findPython?(): PythonCommand | null;
  /** test seam for setup commands */
  exec?: typeof runProcess;
  platform?: NodeJS.Platform;
}

interface PersistedEnv {
  checkedAt: number;
  probe: ProbeResult | null;
  systemGpu: SystemGpu | null;
}

export class EnvManager {
  private probe: ProbeResult | null = null;
  private checkedAt = 0;
  private systemGpu: SystemGpu | null | undefined;
  private systemPython: PythonCommand | null | undefined;
  private setupAbort: AbortController | null = null;
  private setupPromise: Promise<void> | null = null;
  private setupError: string | null = null;
  private refreshing: Promise<TrainingEnvStatus> | null = null;
  private readonly logBuffer: string[] = [];
  private readonly logFlush = createThrottle(200, () => this.flushLog());
  private closed = false;

  constructor(private readonly opts: EnvManagerOptions) {
    const saved = readJsonSync<PersistedEnv>(opts.paths.envStatusFile);
    if (saved && typeof saved.checkedAt === 'number') {
      this.probe = saved.probe ? parseProbeResult(rawProbe(saved.probe)) ?? saved.probe : null;
      this.checkedAt = saved.checkedAt;
      this.systemGpu = saved.systemGpu ?? undefined;
    }
  }

  get platform(): NodeJS.Platform {
    return this.opts.platform ?? process.platform;
  }

  venvPythonPath(): string {
    return venvPython(this.opts.paths.venv, this.platform);
  }

  venvExists(): boolean {
    return fs.existsSync(this.venvPythonPath());
  }

  isSetupRunning(): boolean {
    return this.setupPromise !== null;
  }

  /** llama.cpp's convert_hf_to_gguf.py when present and gguf imports. */
  converterPath(): string | null {
    const script = path.join(this.opts.paths.llamaCpp, 'convert_hf_to_gguf.py');
    if (!fs.existsSync(script)) return null;
    return this.probe?.converter.available === false && this.checkedAt > 0 ? null : script;
  }

  private venvVersion(): string | null {
    try {
      return parsePyvenvCfg(fs.readFileSync(path.join(this.opts.paths.venv, 'pyvenv.cfg'), 'utf8')).version;
    } catch {
      return null;
    }
  }

  private pythonCmd(): PythonCommand | null {
    if (this.systemPython === undefined) this.systemPython = (this.opts.findPython ?? findSystemPython)();
    return this.systemPython;
  }

  /** Current status (cheap; never spawns Python synchronously). */
  status(): TrainingEnvStatus {
    const venvExists = this.venvExists();
    return composeEnvStatus({
      paths: this.opts.paths,
      checkedAt: this.checkedAt || Date.now(),
      systemPython: this.systemPython ? { path: this.systemPython.path, version: this.systemPython.version } : null,
      venvExists,
      venvPythonVersion: venvExists ? this.venvVersion() : null,
      probe: this.probe,
      systemGpu: this.systemGpu ?? null,
      diskFreeGb: diskFreeGb(this.opts.paths.root),
      setupRunning: this.isSetupRunning(),
      setupError: this.setupError,
    });
  }

  /** The system GPU (detected once and persisted; cheap afterwards). */
  async systemGpuInfo(): Promise<SystemGpu | null> {
    if (this.systemGpu === undefined) {
      this.systemGpu = await (this.opts.detectGpu ?? detectSystemGpu)().catch(() => null);
      await this.persist();
    }
    return this.systemGpu;
  }

  /** True when the cached probe is missing/stale and a background refresh would help. */
  isStale(): boolean {
    return !this.isSetupRunning() && (this.checkedAt === 0 || Date.now() - this.checkedAt > STATUS_STALE_MS || this.systemPython === undefined);
  }

  /** Full detection: system python, GPU, probe_env.py in the venv. Concurrent calls share one run. */
  refresh(): Promise<TrainingEnvStatus> {
    if (!this.refreshing) {
      this.refreshing = (async () => {
        try {
          this.systemPython = (this.opts.findPython ?? findSystemPython)();
          if (this.systemGpu === undefined || this.checkedAt === 0 || Date.now() - this.checkedAt > STATUS_STALE_MS) {
            this.systemGpu = await (this.opts.detectGpu ?? detectSystemGpu)().catch(() => null);
          }
          this.probe = this.venvExists() ? await this.runProbe() : null;
          this.checkedAt = Date.now();
          await this.persist();
        } finally {
          this.refreshing = null;
        }
        const status = this.status();
        this.opts.emitStatus(status);
        return status;
      })();
    }
    return this.refreshing;
  }

  private async persist(): Promise<void> {
    try {
      await writeJson(this.opts.paths.envStatusFile, { checkedAt: this.checkedAt, probe: this.probe, systemGpu: this.systemGpu ?? null });
    } catch (err) {
      console.error('[localclaude] could not save the training environment status:', (err as Error).message);
    }
  }

  private async runProbe(signal?: AbortSignal): Promise<ProbeResult | null> {
    if (!this.opts.pythonDir) {
      return {
        python: null,
        executable: null,
        packages: {},
        torch: { importable: false, version: null, cudaAvailable: false, hipVersion: null, cudaVersion: null, deviceName: null, memoryGb: null, gpuWorks: false },
        converter: { path: null, available: false },
        errors: ['The python/localclaude_train folder was not found next to Somnus.'],
      };
    }
    const res = await this.opts.python({
      module: 'probe_env',
      args: ['--llama-cpp', this.opts.paths.llamaCpp],
      signal,
      timeoutMs: PROBE_TIMEOUT_MS,
    });
    const parsed = res.result ? parseProbeResult(res.result) : null;
    if (parsed) return parsed;
    return {
      python: null,
      executable: null,
      packages: {},
      torch: { importable: false, version: null, cudaAvailable: false, hipVersion: null, cudaVersion: null, deviceName: null, memoryGb: null, gpuWorks: false },
      converter: { path: null, available: false },
      errors: [`Checking the Python environment failed: ${res.error?.message ?? `exit code ${res.exitCode}`}`],
    };
  }

  // ───────── setup ─────────

  /** Starts the setup in the background (409 when already running). Returns the status with setupRunning=true. */
  startSetup(device: SetupDevice): TrainingEnvStatus {
    if (this.setupPromise) throw new HttpError(409, 'The training environment setup is already running.');
    if (this.closed) throw new HttpError(503, 'Somnus is shutting down.');
    const controller = new AbortController();
    this.setupAbort = controller;
    this.setupError = null;
    this.setupPromise = this.runSetup(device, controller.signal)
      .catch((err) => {
        const aborted = controller.signal.aborted;
        this.setupError = aborted ? 'Setup was cancelled.' : (err as Error).message;
        this.log(aborted ? '\nSetup cancelled.' : `\nSetup failed: ${(err as Error).message}`);
      })
      .finally(async () => {
        this.setupPromise = null;
        this.setupAbort = null;
        this.logFlush.flush();
        if (!this.closed) {
          try {
            await this.refresh();
          } catch {
            this.opts.emitStatus(this.status());
          }
        }
      });
    const status = this.status();
    this.opts.emitStatus(status);
    return status;
  }

  /** Waits for a running setup to finish (tests / shutdown). */
  async waitForSetup(): Promise<void> {
    await this.setupPromise;
  }

  async cancelSetup(): Promise<void> {
    this.setupAbort?.abort();
    await this.setupPromise?.catch(() => {});
  }

  async shutdown(): Promise<void> {
    this.closed = true;
    await this.cancelSetup();
    this.logFlush.flush();
  }

  private log(text: string): void {
    const chunk = text.endsWith('\n') ? text : `${text}\n`;
    this.logBuffer.push(chunk);
    try {
      fs.mkdirSync(path.dirname(this.opts.paths.envSetupLog), { recursive: true });
      fs.appendFileSync(this.opts.paths.envSetupLog, chunk, 'utf8');
    } catch {
      /* the stream to the UI still works */
    }
    this.logFlush.schedule();
  }

  private flushLog(): void {
    if (this.logBuffer.length === 0) return;
    const chunk = this.logBuffer.splice(0).join('');
    this.opts.emitLog(chunk);
  }

  private async exec(file: string, args: string[], opts: { signal: AbortSignal; cwd?: string; timeoutMs?: number; env?: NodeJS.ProcessEnv }): Promise<void> {
    const display = [path.basename(file), ...args].map(quoteArg).join(' ');
    this.log(`$ ${display}`);
    const run = await (this.opts.exec ?? runProcess)(file, args, {
      cwd: opts.cwd,
      signal: opts.signal,
      timeoutMs: opts.timeoutMs,
      env: { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', UV_LINK_MODE: 'copy', UV_NO_PROGRESS: '1', PIP_DISABLE_PIP_VERSION_CHECK: '1', ...opts.env },
      onStdout: (line) => this.log(`  ${line}`),
      onStderr: (line) => this.log(`  ${line}`),
    });
    if (run.aborted) throw new DOMException('Aborted', 'AbortError');
    if (run.spawnError) throw new Error(`Could not run ${path.basename(file)}: ${run.spawnError}`);
    if (run.timedOut) throw new Error(`${path.basename(file)} timed out.`);
    if (run.exitCode !== 0) {
      const tail = run.tail.filter((l) => l.trim()).slice(-6).join('\n');
      throw new Error(`\`${display.slice(0, 200)}\` exited with code ${run.exitCode}${tail ? `\n${tail}` : ''}`);
    }
  }

  private async runSetup(device: SetupDevice, signal: AbortSignal): Promise<void> {
    const { paths } = this.opts;
    await fsp.mkdir(paths.root, { recursive: true });
    this.log(`\n=== Training environment setup (${new Date().toISOString()}) — device: ${device} ===`);
    if (!this.opts.pythonDir) throw new Error('The python/localclaude_train folder was not found next to Somnus.');
    const gpu = (this.systemGpu = await (this.opts.detectGpu ?? detectSystemGpu)().catch(() => null));
    this.log(gpu ? `GPU: ${gpu.name}${gpu.memoryGb ? ` (${gpu.memoryGb} GB)` : ''}${gpu.integrated ? ' — integrated' : ''}` : 'GPU: none detected');
    const choice = chooseTorchFlavor(device, gpu, this.platform);
    if ('error' in choice) throw new Error(choice.error);
    if (choice.note) this.log(choice.note);
    const flavor = choice.flavor;

    // 1. uv
    this.log('\n[1/6] uv (Python package manager)');
    const uv = await this.ensureUv(signal);
    const uvRun = (args: string[], timeoutMs = 60 * 60 * 1000) => this.exec(uv.file, [...uv.prefix, ...args], { signal, timeoutMs });
    const py = this.venvPythonPath();
    const uvInstall = (args: string[], timeoutMs?: number) => uvRun(['pip', 'install', '--python', py, ...args], timeoutMs);

    // 2. venv
    this.log(`\n[2/6] Python ${VENV_PYTHON_VERSION} virtual environment (${paths.venv})`);
    const existingVersion = this.venvExists() ? this.venvVersion() : null;
    if (existingVersion && existingVersion.startsWith(VENV_PYTHON_VERSION)) {
      this.log(`Already exists (Python ${existingVersion}).`);
    } else {
      if (fs.existsSync(paths.venv)) {
        this.log(existingVersion ? `Existing environment uses Python ${existingVersion}; recreating it with ${VENV_PYTHON_VERSION}.` : 'Removing an incomplete environment.');
        await removePath(paths.venv);
      }
      await uvRun(['venv', paths.venv, '--python', VENV_PYTHON_VERSION, '--seed'], 20 * 60 * 1000);
    }
    const pipRun = async (args: string[], timeoutMs = 2 * 60 * 60 * 1000) => {
      if (!fs.existsSync(path.join(paths.venv, this.platform === 'win32' ? 'Lib' : 'lib'))) throw new Error('The virtual environment is broken.');
      await this.exec(py, ['-m', 'pip', ...args], { signal, timeoutMs });
    };
    const ensurePip = async () => {
      const check = await (this.opts.exec ?? runProcess)(py, ['-m', 'pip', '--version'], { signal, timeoutMs: 60000 });
      if (check.exitCode !== 0) await uvInstall(['pip']);
    };

    // 3. torch
    this.log('\n[3/6] PyTorch');
    let probe = await this.probeOrThrow(signal);
    const installed = installedTorchFlavor(probe.torch);
    if (installed === flavor) {
      this.log(`PyTorch ${probe.torch.version} (${flavor}) is already installed.`);
    } else if (installed && installed !== 'cpu' && flavor === 'cpu') {
      this.log(`Keeping the installed GPU build PyTorch ${probe.torch.version} (it also runs on the CPU).`);
    } else {
      if (installed) {
        this.log(`Replacing PyTorch ${probe.torch.version} (${installed}) with the ${flavor} build.`);
        await uvRun(['pip', 'uninstall', '--python', py, 'torch', 'torchvision', 'torchaudio']);
      }
      if (flavor === 'rocm' && this.platform === 'win32') {
        this.log(`Installing AMD ROCm ${ROCM_WINDOWS.rocmVersion} PyTorch wheels as documented at ${ROCM_WINDOWS.docsUrl}`);
        this.log('This downloads several GB and can take a while.');
      }
      for (const step of planTorchInstall(flavor, this.platform)) {
        this.log(`→ ${step.label}`);
        if (step.tool === 'pip') {
          await ensurePip();
          await pipRun(step.args);
        } else {
          await uvInstall(step.args);
        }
      }
      probe = await this.probeOrThrow(signal);
    }
    if (!probe.torch.importable) throw new Error(`PyTorch does not import: ${probe.errors.join('; ') || 'unknown error'}`);
    if (flavor !== 'cpu') {
      this.log(`torch.cuda.is_available(): ${probe.torch.cudaAvailable ? 'True' : 'False'}`);
      if (probe.torch.deviceName) this.log(`torch.cuda.get_device_name(0): ${probe.torch.deviceName}`);
      if (!probe.torch.cudaAvailable) {
        this.log(
          flavor === 'rocm'
            ? `Warning: PyTorch ROCm cannot see the GPU. AMD requires Adrenalin ${ROCM_WINDOWS.minDriver} or newer — update the driver, restart, then click Refresh.`
            : 'Warning: PyTorch cannot see the GPU. Update the GPU driver, restart, then click Refresh.',
        );
      }
    }
    const torchVersion = probe.torch.version;
    const constraintsFile = path.join(paths.root, 'torch-constraints.txt');
    await fsp.writeFile(constraintsFile, buildConstraints(probe.packages, ['torch', 'torchvision', 'torchaudio']), 'utf8');

    // 4. training packages (torch pinned)
    this.log('\n[4/6] Training packages (torch stays pinned)');
    await uvInstall(['--constraint', constraintsFile, ...TRAINING_PACKAGES]);
    probe = await this.probeOrThrow(signal);
    if (probe.torch.version !== torchVersion) {
      throw new Error(`Installing the training packages changed PyTorch (${torchVersion} → ${probe.torch.version}). Run the setup again.`);
    }
    if (flavor !== 'cpu') {
      const pinsFile = path.join(paths.root, 'training-constraints.txt');
      await fsp.writeFile(
        pinsFile,
        buildConstraints(probe.packages, ['torch', 'torchvision', 'torchaudio', 'transformers', 'peft', 'trl', 'accelerate', 'datasets']),
        'utf8',
      );
      const spec = flavor === 'rocm' ? 'unsloth[amd]' : 'unsloth';
      this.log(`→ Optional: ${spec} (faster GPU training; failure is not a problem)`);
      try {
        await uvInstall(['--constraint', pinsFile, spec], 30 * 60 * 1000);
      } catch (err) {
        if (signal.aborted) throw err;
        this.log(`Unsloth was not installed (${(err as Error).message.split('\n')[0]}). Training uses transformers + peft.`);
      }
    }

    // 5. converter
    this.log('\n[5/6] llama.cpp GGUF converter');
    try {
      await this.ensureConverter(signal, uvInstall, constraintsFile);
    } catch (err) {
      if (signal.aborted) throw err;
      this.log(`The GGUF converter could not be installed: ${(err as Error).message}`);
    }

    // 6. check
    this.log('\n[6/6] Checking the environment');
    this.probe = await this.probeOrThrow(signal);
    this.checkedAt = Date.now();
    await this.persist();
    const final = this.probe;
    if (final.torch.version !== torchVersion) {
      throw new Error(`PyTorch changed during setup (${torchVersion} → ${final.torch.version}). Run the setup again.`);
    }
    const dev = torchDevice(final.torch);
    this.log(`PyTorch ${final.torch.version} · device ${dev}${final.torch.deviceName ? ` · ${final.torch.deviceName}` : ''}`);
    for (const name of ENV_PACKAGES) this.log(`  ${name}: ${final.packages[name] ?? '—'}`);
    this.log(`Converter: ${final.converter.available ? final.converter.path : 'not available'}`);
    this.log('Setup finished.');
  }

  private async probeOrThrow(signal: AbortSignal): Promise<ProbeResult> {
    const probe = await this.runProbe(signal);
    if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
    if (!probe) throw new Error('Could not check the Python environment.');
    return probe;
  }

  private async ensureUv(signal: AbortSignal): Promise<{ file: string; prefix: string[] }> {
    const exec = this.opts.exec ?? runProcess;
    const onPath = await exec('uv', ['--version'], { signal, timeoutMs: 30000 });
    if (onPath.exitCode === 0) {
      this.log(`Using ${onPath.tail.join(' ').trim() || 'uv'} from PATH.`);
      return { file: 'uv', prefix: [] };
    }
    const python = this.pythonCmd();
    if (!python) {
      throw new Error('Python was not found. Install Python 3.10+ from python.org (tick "Add python.exe to PATH"), then run the setup again.');
    }
    this.log(`System Python ${python.version} (${python.path}).`);
    const viaModule = await exec(python.file, [...python.prefix, '-m', 'uv', '--version'], { signal, timeoutMs: 30000 });
    if (viaModule.exitCode !== 0) {
      await this.exec(python.file, [...python.prefix, '-m', 'pip', 'install', '--user', 'uv'], { signal, timeoutMs: 10 * 60 * 1000 });
      const again = await exec(python.file, [...python.prefix, '-m', 'uv', '--version'], { signal, timeoutMs: 30000 });
      if (again.exitCode !== 0) throw new Error('uv was installed but cannot be started with "python -m uv".');
      this.log(again.tail.join(' ').trim());
    } else {
      this.log(`Using ${viaModule.tail.join(' ').trim()}.`);
    }
    return { file: python.file, prefix: [...python.prefix, '-m', 'uv'] };
  }

  private async ensureConverter(signal: AbortSignal, uvInstall: (args: string[], timeoutMs?: number) => Promise<void>, constraintsFile: string): Promise<void> {
    const dir = this.opts.paths.llamaCpp;
    const script = path.join(dir, 'convert_hf_to_gguf.py');
    if (fs.existsSync(script)) {
      this.log(`llama.cpp is already present (${dir}).`);
    } else {
      if (fs.existsSync(dir)) {
        this.log('Removing an incomplete llama.cpp checkout.');
        await removePath(dir);
      }
      await this.exec('git', ['clone', '--depth', '1', LLAMA_CPP_REPO, dir], { signal, timeoutMs: 30 * 60 * 1000 });
    }
    const requirements = path.join(dir, 'requirements', 'requirements-convert_hf_to_gguf.txt');
    const names = collectRequirementNames(requirements, (f) => {
      try {
        return fs.readFileSync(f, 'utf8');
      } catch {
        return null;
      }
    }).filter((n) => !/^gguf(\[|$)/i.test(n));
    const gguf = path.join(dir, 'gguf-py');
    const targets = [...(fs.existsSync(gguf) ? [gguf] : ['gguf']), ...names];
    // Pin torch + the training stack so the converter's own version pins can't replace them.
    const probe = await this.probeOrThrow(signal);
    const pins = buildConstraints(probe.packages, ['torch', 'torchvision', 'torchaudio', 'transformers', 'peft', 'trl', 'accelerate', 'datasets', 'numpy']);
    const pinsFile = path.join(this.opts.paths.root, 'converter-constraints.txt');
    await fsp.writeFile(pinsFile, pins, 'utf8');
    await uvInstall(['--constraint', pinsFile, ...targets]);
    void constraintsFile;
  }
}

/** Probe results persisted by an older version may use the raw (snake_case) shape. */
function rawProbe(saved: unknown): unknown {
  if (!isPlainObject(saved) || !isPlainObject(saved.torch)) return saved;
  if ('cuda_available' in saved.torch) return saved;
  const t = saved.torch as unknown as ProbeTorch;
  return {
    ...saved,
    torch: {
      importable: t.importable,
      version: t.version,
      cuda_available: t.cudaAvailable,
      hip_version: t.hipVersion,
      cuda_version: t.cudaVersion,
      device_name: t.deviceName,
      memory_gb: t.memoryGb,
      gpu_works: t.gpuWorks,
    },
  };
}

/** Home-relative display path helper for logs. */
export function displayPath(p: string): string {
  const home = os.homedir();
  return p.toLowerCase().startsWith(home.toLowerCase()) ? `~${p.slice(home.length)}` : p;
}
