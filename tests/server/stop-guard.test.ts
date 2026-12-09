import { describe, expect, it } from 'vitest';
import {
  cachedProtectedPids,
  checkCommandSafety,
  getProtectedPids,
  resetProtectedPidsCache,
  type ShellKind,
} from '../../src/server/tools/commandGuard';

/** SPEC-PHASE3 §1.1 — self-protection command guard. */

const PROTECTED_PID = 4242;
const SAFE_PID = 4321;

function block(command: string, shell: ShellKind = 'powershell'): { ok: false; reason: string } {
  const r = checkCommandSafety(command, { shell, protectedPids: [PROTECTED_PID, process.pid] });
  expect(r.ok, `expected BLOCKED: ${command}`).toBe(false);
  return r as { ok: false; reason: string };
}

function allow(command: string, shell: ShellKind = 'powershell'): void {
  const r = checkCommandSafety(command, { shell, protectedPids: [PROTECTED_PID, process.pid] });
  expect(r.ok, `expected ALLOWED: ${command}`).toBe(true);
}

describe('checkCommandSafety — blocks killing protected processes by name', () => {
  const blocked = [
    'Stop-Process -Name node',
    'Stop-Process -Name node.exe',
    'Stop-Process -Name node,electron',
    'stop-process -name ollama',
    'Stop-Process -Name pwsh -Force',
    'Stop-Process node', // positional name (PowerShell)
    'spps -n node',
    'spps -Name electron',
    'kill -Name node', // PowerShell alias
    'STOP-PROCESS -NAME NODE', // case-insensitive
    'Get-Process -Name node | Stop-Process',
    'Get-Process node | Stop-Process -Force',
    'gps node | kill',
    'Get-Process node | %{ $_.Kill() }',
    'Get-Process node | ForEach-Object { $_.Kill() }',
    '(Get-Process node).Kill()',
    'Get-Process | Stop-Process', // unfiltered kills everything
    'Get-Process -Name "ollama app" | Stop-Process',
    'Get-Process n* | Stop-Process', // wildcard matches node
    'taskkill /IM node.exe',
    'taskkill /F /IM node.exe /T',
    'taskkill /im ollama.exe',
    'taskkill /IM "ollama app.exe"',
    'taskkill /f /im electron.exe',
    "wmic process where name='node.exe' delete",
    'wmic process where "name=\'node.exe\'" call terminate',
    'wmic process where name="ollama.exe" delete',
    'killall node',
    'killall electron ollama',
    'pkill node',
    'pkill -f electron',
    'pkill -f "node server.js"',
  ];
  for (const cmd of blocked) {
    it(`blocks: ${cmd}`, () => {
      const r = block(cmd);
      expect(r.reason).toMatch(/LocalClaude|Ollama/);
    });
  }
});

describe('checkCommandSafety — blocks killing protected PIDs', () => {
  const blocked = [
    `Stop-Process -Id ${PROTECTED_PID}`,
    `Stop-Process ${PROTECTED_PID}`,
    `Stop-Process -Id ${SAFE_PID},${PROTECTED_PID}`,
    `taskkill /PID ${PROTECTED_PID}`,
    `taskkill /F /PID ${PROTECTED_PID} /T`,
    `Get-Process -Id ${PROTECTED_PID} | Stop-Process`,
    `Get-Process | Where-Object { $_.Id -eq ${PROTECTED_PID} } | Stop-Process`,
    `Get-Process | ? { $_.OwningProcess -eq ${PROTECTED_PID} } | Stop-Process`,
  ];
  for (const cmd of blocked) {
    it(`blocks: ${cmd}`, () => block(cmd));
  }

  it('blocks kill of a protected pid on posix', () => {
    block(`kill ${PROTECTED_PID}`, 'bash');
    block(`kill -9 ${PROTECTED_PID}`, 'bash');
    block(`kill -TERM ${PROTECTED_PID}`, 'bash');
  });

  it('blocks killing the current process pid', () => {
    block(`Stop-Process -Id ${process.pid}`);
  });
});

describe('checkCommandSafety — blocks machine-wrecking commands', () => {
  const blocked = [
    'shutdown /s /t 0',
    'shutdown -h now',
    'shutdown /r /t 0',
    'Restart-Computer',
    'Restart-Computer -Force',
    'Stop-Computer',
    'logoff',
    'format C:',
    'format C: /q',
    'format /fs:ntfs D:',
    'rm -rf /',
    'rm -rf /*',
    'rm -rf ~',
    'rm -fr ~/',
    'sudo rm -rf /',
    'Remove-Item -Recurse -Force C:\\',
    'Remove-Item -Recurse $env:USERPROFILE',
    'rd /s /q C:\\',
    'Remove-Item -Recurse -Force %USERPROFILE%',
  ];
  for (const cmd of blocked) {
    it(`blocks: ${cmd}`, () => block(cmd, cmd.startsWith('rm') || cmd.startsWith('sudo') ? 'bash' : 'powershell'));
  }
});

describe('checkCommandSafety — allows safe commands (no false positives)', () => {
  const allowed = [
    // running protected-named programs is fine — only killing them is blocked
    'node server.js',
    'node -e "console.log(1)"',
    'npm start',
    'npm run electron',
    'electron .',
    'ollama run llama3',
    'ollama list',
    // listing processes without killing
    'Get-Process node',
    'Get-Process -Name node',
    'Get-Process node | Select-Object Id,CPU',
    'Get-Process | Where-Object { $_.CPU -gt 10 }',
    // killing non-protected processes
    'Stop-Process -Name myapp',
    'Stop-Process -Name chrome',
    'Get-Process chrome | Stop-Process',
    'taskkill /IM chrome.exe',
    'taskkill /IM myserver.exe /F',
    `Stop-Process -Id ${SAFE_PID}`,
    `taskkill /PID ${SAFE_PID}`,
    'pkill python',
    'pkill -f uvicorn',
    'killall python',
    // freeing a port by its owning pid (the reason text's suggestion)
    'Get-NetTCPConnection -LocalPort 3000 -State Listen | Select-Object -ExpandProperty OwningProcess',
    'Get-NetTCPConnection -LocalPort 3000 | Stop-Process',
    // killing own shell pid is fine
    'Stop-Process -Id $pid',
    'Stop-Process -Id $PID',
    // where-filtered to a safe pid
    `Get-Process | Where-Object { $_.Id -eq ${SAFE_PID} } | Stop-Process`,
    `kill ${SAFE_PID}`,
    `kill -9 ${SAFE_PID}`,
    // normal dev commands
    'git status',
    'git commit -m "stop the node server on shutdown"',
    'echo "taskkill /IM node.exe"',
    'echo one; echo two',
    'npm test && npm run build',
    'dotnet format',
    'prettier --write .',
    // scoped deletes are fine
    'rm -rf node_modules',
    'rm -rf ~/project/dist',
    'Remove-Item -Recurse -Force ./build',
    'Remove-Item -Recurse -Force dist',
    // shutdown /a aborts a pending shutdown — harmless
    'shutdown /a',
  ];
  for (const cmd of allowed) {
    it(`allows: ${cmd}`, () => allow(cmd, cmd.startsWith('rm') || cmd.startsWith('kill ') ? 'bash' : 'powershell'));
  }

  it('allows empty / whitespace commands', () => {
    allow('');
    allow('   ');
  });
});

describe('checkCommandSafety — blocks inside pipelines and statement chains', () => {
  it('blocks a name-kill in a later statement of a chain', () => {
    block('cd foo; Stop-Process -Name node');
    block('npm run build && taskkill /IM node.exe');
    block('git status; Get-Process node | Stop-Process');
  });

  it('blocks a name-kill piped to Out-Null etc.', () => {
    block('Stop-Process -Name node | Out-Null');
  });
});

describe('getProtectedPids', () => {
  it('includes this process and caches the result', async () => {
    resetProtectedPidsCache();
    const pids = await getProtectedPids();
    expect(pids).toContain(process.pid);
    expect(pids.every((p) => Number.isInteger(p) && p > 0)).toBe(true);
    // cached value is available synchronously afterwards
    expect(cachedProtectedPids()).toContain(process.pid);
    const again = await getProtectedPids();
    expect(again).toEqual(pids);
  });
});
