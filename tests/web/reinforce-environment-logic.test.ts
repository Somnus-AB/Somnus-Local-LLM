import { describe, expect, it } from 'vitest';
import type { EnvironmentProcessSpec, EnvironmentProcessState } from '../../src/shared/reinforce';
import {
  describeEnvironment,
  envButtons,
  envStatusView,
  environmentRows,
  environmentSummary,
  latestBuilderSession,
  newEnvironmentSpec,
  normalizeEnvironmentSpecs,
  validateEnvironmentSpecs,
} from '../../src/web/components/reinforce/chat/environmentLogic';
import {
  applyEdits,
  buildConfigPatch,
  diffEdits,
  editIssues,
  editedKeys,
  fieldAvailability,
  fieldLabel,
  normalizeEditedConfig,
  refusedKeys,
} from '../../src/web/components/reinforce/chat/threadLogic';
import { config, goalRun, iteration, liveConfig, liveRun, liveState, version } from './reinforce-fixtures';

function spec(patch: Partial<EnvironmentProcessSpec> = {}): EnvironmentProcessSpec {
  return {
    id: 'env_desk',
    name: 'desk',
    command: 'npm start',
    cwd: null,
    readyUrl: 'http://127.0.0.1:8787',
    readyPattern: null,
    readyTimeoutSeconds: 60,
    restartOnExit: true,
    keepRunningWhenPaused: true,
    buildCommand: null,
    hotReload: false,
    ...patch,
  };
}

function state(patch: Partial<EnvironmentProcessState> = {}): EnvironmentProcessState {
  return {
    id: 'env_desk',
    processId: 'p1',
    pid: 42,
    status: 'ready',
    restarts: 0,
    lastStartedAt: 1,
    lastExitCode: null,
    error: null,
    external: false,
    ...patch,
  };
}

describe('environment status', () => {
  it('maps statuses to chips and tones', () => {
    expect(envStatusView(undefined)).toEqual({ chip: 'STOPPED', tone: 'default' });
    expect(envStatusView(state())).toEqual({ chip: 'READY', tone: 'success' });
    expect(envStatusView(state({ status: 'starting' })).chip).toBe('STARTING');
    expect(envStatusView(state({ status: 'restarting' })).tone).toBe('warning');
    expect(envStatusView(state({ status: 'crashed' }))).toEqual({ chip: 'CRASHED', tone: 'danger' });
    expect(envStatusView(state({ status: 'failed' }))).toEqual({ chip: 'FAILED', tone: 'danger' });
    expect(envStatusView(state({ external: true }))).toEqual({ chip: 'EXTERNAL', tone: 'success' });
  });

  it('joins specs with states in config order and keeps removed processes that still run', () => {
    const rows = environmentRows(
      [spec(), spec({ id: 'env_feed', name: '' })],
      [state({ id: 'env_feed', status: 'starting' }), state({ id: 'env_old', status: 'crashed' }), state({ id: 'env_gone', status: 'stopped' })],
    );
    expect(rows.map((r) => [r.id, r.name, r.view.chip])).toEqual([
      ['env_desk', 'desk', 'STOPPED'],
      ['env_feed', 'Process 2', 'STARTING'],
      ['env_old', 'env_old', 'CRASHED'],
    ]);
    expect(environmentRows(undefined, null)).toEqual([]);
  });

  it('summarizes one process as NAME ● STATUS', () => {
    expect(environmentSummary([spec()], [state()])).toMatchObject({ label: 'desk', value: 'Ready', tone: 'success', text: 'DESK ● READY' });
    expect(environmentSummary([spec()], [state({ status: 'crashed', restarts: 3 })])).toMatchObject({
      tone: 'danger',
      text: 'DESK ● CRASHED',
      sub: '3 restarts',
    });
    expect(environmentSummary([spec()], [state({ status: 'failed', error: 'port 8787 in use' })])?.sub).toBe('port 8787 in use');
    expect(environmentSummary([], [])).toBeNull();
    expect(environmentSummary(undefined, undefined)).toBeNull();
  });

  it('summarizes several processes as n/m READY, or the worst one in a danger / warning tone', () => {
    const specs = [spec(), spec({ id: 'env_feed', name: 'feed' })];
    expect(environmentSummary(specs, [state(), state({ id: 'env_feed' })])).toMatchObject({
      value: '2/2 ready',
      tone: 'success',
      text: '2/2 READY',
    });
    expect(environmentSummary(specs, [state(), state({ id: 'env_feed', status: 'failed' })])).toMatchObject({
      value: '1/2 ready',
      tone: 'danger',
      text: 'FEED ● FAILED',
    });
    expect(environmentSummary(specs, [state({ status: 'starting' })])).toMatchObject({ tone: 'warning', text: 'DESK ● STARTING' });
    expect(environmentSummary(specs, [])).toMatchObject({ value: '0/2 ready', tone: 'default', text: '0/2 READY' });
  });

  it('offers START / STOP / RESTART by state; external processes cannot be stopped', () => {
    expect(envButtons(null)).toMatchObject({ start: true, stop: false, restart: true });
    expect(envButtons(state())).toMatchObject({ start: false, stop: true, restart: true });
    expect(envButtons(state({ status: 'starting' }))).toMatchObject({ start: false, stop: true, restart: false });
    expect(envButtons(state({ status: 'failed' }))).toMatchObject({ start: true, stop: false, restart: true });
    const external = envButtons(state({ external: true }));
    expect(external).toMatchObject({ start: false, stop: false, restart: false });
    expect(external.stopHint).toBeTruthy();
  });
});

describe('environment editor', () => {
  it('new processes get defaults, unique ids and names', () => {
    const first = newEnvironmentSpec();
    expect(first).toMatchObject({ name: 'server', command: '', readyTimeoutSeconds: 60, restartOnExit: true, keepRunningWhenPaused: true });
    expect(first.id).toMatch(/^env_/);
    const second = newEnvironmentSpec([first, { ...first, id: 'env_x', name: 'server 2' }]);
    expect(second.name).toBe('server 3');
    expect(second.id).not.toBe(first.id);
  });

  it('validates names, commands, folders, URLs and timeouts', () => {
    const issues = validateEnvironmentSpecs([
      spec({ name: '', command: ' ' }),
      spec({ id: 'b', name: 'desk', cwd: 'C:\\elsewhere', readyUrl: 'ftp://x' }),
      spec({ id: 'c', name: 'Desk', cwd: '../up', readyTimeoutSeconds: 0 }),
      spec({ id: 'd', name: 'ok', cwd: 'server', readyUrl: 'https://localhost:3000/api' }),
    ]);
    expect(issues.map((i) => [i.index, i.field])).toEqual([
      [0, 'name'],
      [0, 'command'],
      [1, 'cwd'],
      [1, 'readyUrl'],
      [2, 'name'],
      [2, 'cwd'],
      [2, 'readyTimeoutSeconds'],
    ]);
    expect(validateEnvironmentSpecs([spec()])).toEqual([]);
  });

  it('normalizes what was typed', () => {
    const [a, b] = normalizeEnvironmentSpecs([
      spec({ id: 'dup', name: '  desk ', command: ' npm start ', cwd: './server ', readyUrl: ' ', readyPattern: '', readyTimeoutSeconds: 99999 }),
      spec({ id: 'dup', name: '', readyTimeoutSeconds: Number.NaN, restartOnExit: false }),
    ]);
    expect(a).toEqual({
      id: 'dup',
      name: 'desk',
      command: 'npm start',
      cwd: 'server',
      readyUrl: null,
      readyPattern: null,
      readyTimeoutSeconds: 3600,
      restartOnExit: true,
      keepRunningWhenPaused: true,
      buildCommand: null,
      hotReload: false,
    });
    expect(b.id).not.toBe('dup');
    expect(b).toMatchObject({ name: 'process 2', readyTimeoutSeconds: 60, restartOnExit: false });
  });

  it('describes environments for patches', () => {
    expect(describeEnvironment([spec()])).toBe('1 · desk (npm start)');
    expect(describeEnvironment([])).toBe('no processes');
    expect(fieldLabel('environment')).toBe('Environment');
    expect(fieldLabel('live.policyDir')).toBe('Policy folder');
    expect(fieldLabel('live.sourceTagTemplate')).toBe('Source tag');
  });
});

describe('environment and LIVE policy fields in SETTINGS', () => {
  it('environment is hot; policy folder and source tag need a pause', () => {
    expect(fieldAvailability('running', 'environment').disabled).toBe(false);
    expect(fieldAvailability('running', 'live.policyDir')).toEqual({ disabled: true, reason: 'Pause the run to change this' });
    expect(refusedKeys('running', ['environment', 'live.sourceTagTemplate'])).toEqual(['live.sourceTagTemplate']);
    expect(refusedKeys('paused', ['environment', 'live.policyDir'])).toEqual([]);
  });

  it('saving serializes the normalized environment into the PATCH', () => {
    const base = config();
    const edited = applyEdits(base, diffEdits(base, { ...base, environment: [spec({ name: ' desk ', cwd: '' })] }));
    const keys = editedKeys(base, diffEdits(base, edited));
    expect(keys).toEqual(['environment']);
    const effective = normalizeEditedConfig(edited);
    expect(effective.environment).toEqual([spec({ cwd: null })]);
    expect(buildConfigPatch(base, effective, keys)).toEqual({ environment: [spec({ cwd: null })] });
    expect(editIssues(normalizeEditedConfig({ ...base, environment: [spec({ command: '' })] }), ['environment'], [])).toEqual([
      'desk: enter the command that starts it.',
    ]);
  });

  it('a cleared optional LIVE field equals an unset one; policy folder must stay inside the project', () => {
    const base = config({ kind: 'live', live: liveConfig() });
    expect(diffEdits(base, { ...base, live: { ...liveConfig(), policyDir: null } })).toBeNull();
    const next = { ...base, live: { ...liveConfig(), policyDir: ' rl/models/ ', sourceTagTemplate: ' desk-v{version} ' } };
    const keys = editedKeys(base, diffEdits(base, next));
    expect(keys).toEqual(['live.policyDir', 'live.sourceTagTemplate']);
    const patch = buildConfigPatch(base, normalizeEditedConfig(next), keys);
    expect(patch.live).toMatchObject({ policyDir: 'rl/models', sourceTagTemplate: 'desk-v{version}', objective: 'Predict the next move' });
    expect(editIssues({ ...base, live: { ...liveConfig(), policyDir: '../outside' } }, ['live.policyDir'], [])).toHaveLength(1);
  });
});

describe('CONSOLES sessions', () => {
  it('LIVE runs: the building version, else the newest version with a session', () => {
    const building = { ...version(4, 'building'), sessionId: 'sess_v4' };
    const older = { ...version(2, 'champion'), sessionId: 'sess_v2' };
    expect(latestBuilderSession(liveRun({ live: liveState({ versions: [older, building] }) }))).toEqual({
      sessionId: 'sess_v4',
      label: 'Policy v4',
      active: true,
    });
    expect(latestBuilderSession(liveRun({ status: 'paused', live: liveState({ versions: [older, building] }) }))).toMatchObject({
      sessionId: 'sess_v4',
      active: false,
    });
    expect(latestBuilderSession(liveRun())).toBeNull();
  });

  it('goal runs: the active iteration, else the newest iteration with a session', () => {
    const run = goalRun({ iterations: [iteration(0, { sessionId: 's0' }), iteration(1, { sessionId: 's1' }), iteration(2, { endedAt: null, sessionId: 's2' })] });
    expect(latestBuilderSession(run)).toEqual({ sessionId: 's2', label: 'Iteration #2', active: true });
    const done = goalRun({ status: 'completed', iterations: [iteration(0, { sessionId: 's0' }), iteration(1, { sessionId: 's1' })] });
    expect(latestBuilderSession(done)).toEqual({ sessionId: 's1', label: 'Iteration #1', active: false });
  });
});
