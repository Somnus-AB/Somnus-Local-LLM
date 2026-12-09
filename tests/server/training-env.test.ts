import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import type { TrainingEnvStatus } from '../../src/shared/protocol';
import { HttpError } from '../../src/server/security';
import {
  EnvManager,
  ROCM_WINDOWS,
  buildConstraints,
  chooseTorchFlavor,
  collectRequirementNames,
  composeEnvStatus,
  installedTorchFlavor,
  parseProbeResult,
  parsePyvenvCfg,
  pickPrimaryGpu,
  planTorchInstall,
  torchDevice,
  type SystemGpu,
} from '../../src/server/training/env';
import { LineSplitter, buildPythonEnv, describePythonError, parsePyLine, resolvePythonDir, venvPython } from '../../src/server/training/python';
import { trainingPaths } from '../../src/server/training/types';
import { createFakePython, makeTempDir, removeDir, waitFor } from './training-fakes';

const RAW_PROBE = {
  python: '3.12.11',
  executable: 'C:/venv/Scripts/python.exe',
  packages: {
    torch: '2.9.1+rocm7.2.1',
    transformers: '5.17.0',
    peft: '0.20.0',
    trl: '1.13.0',
    datasets: '5.0.1',
    accelerate: '1.10.0',
    safetensors: '0.8.0',
    huggingface_hub: '1.31.0',
    gguf: '0.17.1',
    unsloth: null,
  },
  torch: {
    importable: true,
    version: '2.9.1+rocm7.2.1',
    cuda_available: true,
    hip_version: '7.2.1',
    cuda_version: null,
    device_name: 'AMD Radeon RX 7900 XT',
    memory_gb: 19.98,
    gpu_works: true,
  },
  converter: { path: 'C:/t/llama.cpp/convert_hf_to_gguf.py', available: true },
  errors: [],
};

const RADEON: SystemGpu = { vendor: 'amd', name: 'AMD Radeon RX 7900 XT', memoryGb: 20, integrated: false };

describe('probe parsing', () => {
  it('maps probe_env.py output', () => {
    const probe = parseProbeResult(RAW_PROBE)!;
    expect(probe.torch.cudaAvailable).toBe(true);
    expect(torchDevice(probe.torch)).toBe('rocm');
    expect(installedTorchFlavor(probe.torch)).toBe('rocm');
    expect(probe.converter.available).toBe(true);
    expect(probe.packages.unsloth).toBeNull();
  });

  it('tolerates missing fields', () => {
    expect(parseProbeResult(null)).toBeNull();
    const probe = parseProbeResult({})!;
    expect(probe.torch.importable).toBe(false);
    expect(torchDevice(probe.torch)).toBeNull();
  });

  it('recognizes torch builds and pyvenv.cfg', () => {
    expect(installedTorchFlavor({ version: '2.8.0+cu128', hipVersion: null, cudaVersion: '12.8' })).toBe('cuda');
    expect(installedTorchFlavor({ version: '2.8.0+cpu', hipVersion: null, cudaVersion: null })).toBe('cpu');
    expect(installedTorchFlavor({ version: null, hipVersion: null, cudaVersion: null })).toBeNull();
    expect(parsePyvenvCfg('home = C:\\uv\\python\r\nimplementation = CPython\r\nversion_info = 3.12.11\r\n')).toEqual({ version: '3.12.11', home: 'C:\\uv\\python' });
  });
});

describe('GPU and install planning', () => {
  it('prefers the discrete Radeon over integrated and virtual adapters', () => {
    const gpu = pickPrimaryGpu(
      ['AMD Radeon(TM) Graphics', 'AMD Radeon RX 7900 XT', 'Parsec Virtual Display Adapter'],
      [
        { name: 'AMD Radeon RX 7900 XT', bytes: 20 * 1024 ** 3 },
        { name: 'AMD Radeon(TM) Graphics', bytes: 512 * 1024 ** 2 },
      ],
    );
    expect(gpu).toEqual(RADEON);
  });

  it('chooses the PyTorch build for the device', () => {
    expect(chooseTorchFlavor('auto', RADEON, 'win32')).toMatchObject({ flavor: 'rocm' });
    expect(chooseTorchFlavor('cpu', RADEON, 'win32')).toEqual({ flavor: 'cpu', note: null });
    expect(chooseTorchFlavor('gpu', { vendor: 'nvidia', name: 'RTX 4090', memoryGb: 24, integrated: false }, 'linux')).toEqual({ flavor: 'cuda', note: null });
    expect(chooseTorchFlavor('gpu', { vendor: 'intel', name: 'Intel UHD', memoryGb: 1, integrated: true }, 'win32')).toHaveProperty('error');
    expect(chooseTorchFlavor('auto', null, 'win32')).toMatchObject({ flavor: 'cpu' });
  });

  it('installs AMD ROCm Windows wheels exactly as documented', () => {
    const steps = planTorchInstall('rocm', 'win32');
    expect(steps.map((s) => s.tool)).toEqual(['pip', 'pip']);
    expect(steps[0].args).toEqual(['install', '--no-cache-dir', ...ROCM_WINDOWS.sdkWheels]);
    expect(steps[1].args).toEqual(['install', '--no-cache-dir', ...ROCM_WINDOWS.torchWheels]);
    expect(planTorchInstall('cpu', 'win32')[0].args).toContain('https://download.pytorch.org/whl/cpu');
  });

  it('pins versions and strips the torch family from converter requirements', () => {
    expect(buildConstraints({ torch: '2.9.1', torchvision: null }, ['torch', 'torchvision'])).toBe('torch==2.9.1\n');
    const files: Record<string, string> = {
      '/r/requirements-convert_hf_to_gguf.txt': '-r ./requirements-convert_legacy_llama.txt\n--extra-index-url https://download.pytorch.org/whl/cpu\ntorch~=2.2.1\n',
      '/r/requirements-convert_legacy_llama.txt': 'numpy~=1.26.4\nsentencepiece~=0.2.0 # comment\ntransformers>=4.45.1,<5.0.0\ngguf>=0.1.0\nprotobuf>=4.21.0,<5.0.0\n',
    };
    const read = (f: string) => files[f.replace(/\\/g, '/').replace(/^[A-Za-z]:/, '')] ?? null;
    expect(collectRequirementNames('/r/requirements-convert_hf_to_gguf.txt', read)).toEqual(['numpy', 'sentencepiece', 'transformers', 'gguf', 'protobuf']);
  });
});

describe('composeEnvStatus', () => {
  const base = {
    paths: trainingPaths(path.resolve('/data')),
    checkedAt: 1,
    systemPython: { path: 'python', version: '3.11.9' },
    venvExists: true,
    venvPythonVersion: '3.12.11',
    probe: parseProbeResult(RAW_PROBE),
    systemGpu: RADEON,
    diskFreeGb: 89,
    setupRunning: false,
    setupError: null,
  };

  it('is ready with ROCm on the Radeon', () => {
    const s = composeEnvStatus(base);
    expect(s.ready).toBe(true);
    expect(s.device).toBe('rocm');
    expect(s.gpuName).toBe('AMD Radeon RX 7900 XT');
    expect(s.gpuMemoryGb).toBe(19.98);
    expect(s.converter.available).toBe(true);
    expect(s.issues).toEqual([]);
  });

  it('explains a missing environment', () => {
    const s = composeEnvStatus({ ...base, venvExists: false, probe: null, systemPython: null });
    expect(s.ready).toBe(false);
    expect(s.python.found).toBe(false);
    expect(s.issues.join('\n')).toMatch(/Python was not found/);
    expect(s.issues.join('\n')).toMatch(/not set up yet/);
  });

  it('flags ROCm torch that cannot see the GPU, low disk space and a running setup', () => {
    const probe = parseProbeResult({ ...RAW_PROBE, torch: { ...RAW_PROBE.torch, cuda_available: false, device_name: null, memory_gb: null } });
    const s = composeEnvStatus({ ...base, probe, diskFreeGb: 5, setupRunning: true });
    expect(s.device).toBe('cpu');
    expect(s.ready).toBe(false);
    expect(s.issues.join('\n')).toMatch(/Adrenalin Edition/);
    expect(s.issues.join('\n')).toMatch(/Only 5 GB of disk space/);
    expect(s.gpuMemoryGb).toBe(20);
  });
});

describe('python protocol', () => {
  it('parses protocol lines and ignores other output', () => {
    expect(parsePyLine('{"type":"metric","step":3,"max_steps":10,"epoch":0.3,"loss":1.25,"eval_loss":null,"learning_rate":0.0002}')).toMatchObject({
      type: 'metric',
      step: 3,
      loss: 1.25,
      eval_loss: null,
      learning_rate: 0.0002,
    });
    expect(parsePyLine('{"type":"progress","step":1024,"max_steps":4096,"unit":"bytes"}')).toEqual({ type: 'progress', step: 1024, max_steps: 4096, epoch: 0, unit: 'bytes' });
    expect(parsePyLine('{"type":"phase","phase":"training","detail":"12 steps"}')).toEqual({ type: 'phase', phase: 'training', detail: '12 steps' });
    expect(parsePyLine('{"type":"error","message":"OOM","kind":"oom","hint":"smaller model"}')).toEqual({ type: 'error', message: 'OOM', kind: 'oom', hint: 'smaller model', traceback: undefined });
    expect(parsePyLine('{"type":"weird"}')).toBeNull();
    expect(parsePyLine('Loading checkpoint shards: 100%')).toBeNull();
  });

  it('splits streamed output into lines', () => {
    const lines: string[] = [];
    const splitter = new LineSplitter((l) => lines.push(l));
    splitter.push('a\r\nb');
    splitter.push('c\rd\n');
    splitter.push(Buffer.from('par'));
    splitter.push('tial\n');
    splitter.push('rest');
    splitter.flush();
    expect(lines).toEqual(['a', 'bc', 'd', 'partial', 'rest']);
  });

  it('builds the child environment without a foreign virtualenv', () => {
    const previous = process.env.VIRTUAL_ENV;
    process.env.VIRTUAL_ENV = 'C:/other/venv';
    try {
      const env = buildPythonEnv({ pythonDir: '/repo/python', hfHome: '/hf', hfToken: 'hf_tok' });
      expect(env.HF_HOME).toBe('/hf');
      expect(env.HF_TOKEN).toBe('hf_tok');
      expect(env.PYTHONUNBUFFERED).toBe('1');
      expect(env.PYTHONPATH?.startsWith('/repo/python')).toBe(true);
      expect(env.VIRTUAL_ENV).toBeUndefined();
      expect(buildPythonEnv({ pythonDir: '/p', hfHome: '/hf', hfToken: null }).HF_TOKEN).toBeUndefined();
    } finally {
      if (previous === undefined) delete process.env.VIRTUAL_ENV;
      else process.env.VIRTUAL_ENV = previous;
    }
    expect(venvPython('/v', 'win32')).toBe(path.join('/v', 'Scripts', 'python.exe'));
    expect(venvPython('/v', 'linux')).toBe(path.join('/v', 'bin', 'python'));
    expect(
      describePythonError({ exitCode: 1, result: null, error: { message: 'CUDA out of memory', kind: 'oom', hint: 'Use a smaller model.' }, aborted: false, tail: [] }, 'LoRA training'),
    ).toBe('LoRA training failed: CUDA out of memory\nUse a smaller model.');
  });

  it('finds the repository python folder', () => {
    const dir = resolvePythonDir([__dirname]);
    expect(dir).not.toBeNull();
    expect(fs.existsSync(path.join(dir!, 'localclaude_train', 'sft.py'))).toBe(true);
    expect(fs.existsSync(path.join(dir!, 'localclaude_train', 'download.py'))).toBe(true);
  });
});

describe('EnvManager', () => {
  it('probes the venv, persists the result and reports ready', async () => {
    const root = makeTempDir();
    try {
      const paths = trainingPaths(root);
      fs.mkdirSync(path.dirname(venvPython(paths.venv)), { recursive: true });
      fs.writeFileSync(venvPython(paths.venv), '');
      fs.writeFileSync(path.join(paths.venv, 'pyvenv.cfg'), 'version_info = 3.12.11\n');
      const statuses: TrainingEnvStatus[] = [];
      const python = createFakePython(async (req) => ({ result: req.module === 'probe_env' ? { type: 'result', ...RAW_PROBE } : null }));
      const make = () =>
        new EnvManager({
          paths,
          pythonDir: root,
          python,
          emitStatus: (s) => statuses.push(s),
          emitLog: () => {},
          detectGpu: async () => RADEON,
          findPython: () => null,
        });
      const env = make();
      expect(env.status().ready).toBe(false);
      const status = await env.refresh();
      expect(status.ready).toBe(true);
      expect(status.venv.pythonVersion).toBe('3.12.11');
      expect(statuses.at(-1)?.ready).toBe(true);
      expect(python.calls[0]).toMatchObject({ module: 'probe_env', args: ['--llama-cpp', paths.llamaCpp] });
      expect(await env.systemGpuInfo()).toEqual(RADEON);
      expect(make().status().ready).toBe(true);
    } finally {
      removeDir(root);
    }
  });

  it('refuses a second setup and reports setup failures', async () => {
    const root = makeTempDir();
    try {
      const logs: string[] = [];
      const env = new EnvManager({
        paths: trainingPaths(root),
        pythonDir: null,
        python: createFakePython(async () => ({})),
        emitStatus: () => {},
        emitLog: (chunk) => logs.push(chunk),
        detectGpu: async () => null,
        findPython: () => null,
      });
      expect(env.startSetup('cpu').setupRunning).toBe(true);
      expect(() => env.startSetup('cpu')).toThrow(HttpError);
      await env.waitForSetup();
      await waitFor(() => !env.isSetupRunning(), 5000, 'setup to finish');
      expect(env.status().issues.join('\n')).toMatch(/Setup failed: The python\/localclaude_train folder was not found/);
      await waitFor(() => logs.join('').includes('Setup failed'), 5000, 'setup log');
      await env.shutdown();
    } finally {
      removeDir(root);
    }
  });
});
