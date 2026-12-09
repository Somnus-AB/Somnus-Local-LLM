import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { ProjectRunPlan, ProjectRunResult } from '../../src/shared/reinforce';
import {
  RUN_BUTTON_BUSY_TITLE,
  RUN_BUTTON_DEFAULT_TITLE,
  currentPlan,
  engineOwnsApp,
  isWebUrl,
  resultHeadline,
  resultTone,
  runButtonState,
} from '../../src/web/components/reinforce/chat/runProjectLogic';
import { config, goalRun, liveRun } from './reinforce-fixtures';

/** §20 RUN ▶ / NEW FOLDER on the web side: button logic, REST client and store actions. */

const requestMock = vi.hoisted(() => vi.fn());
const addToast = vi.hoisted(() => vi.fn());

vi.mock('../../src/web/api/rest', () => {
  class ApiError extends Error {
    status: number;
    constructor(message: string, status: number) {
      super(message);
      this.status = status;
    }
  }
  return { api: { browse: vi.fn() }, request: requestMock, ApiError };
});
vi.mock('../../src/web/api/ws', () => ({
  socket: { connect: vi.fn(), send: vi.fn(), onEvent: vi.fn(() => () => {}), onStatus: vi.fn(() => () => {}), isConnected: vi.fn(() => true) },
}));

const plan = (patch: Partial<ProjectRunPlan> = {}): ProjectRunPlan => ({
  kind: 'server',
  stack: ['node', 'vite'],
  install: 'npm install',
  build: null,
  test: null,
  run: 'npm run dev',
  url: 'http://localhost:5173',
  readyPattern: 'Local:',
  sources: ['package.json'],
  summary: 'Node (Vite) · run `npm run dev` → http://localhost:5173',
  ...patch,
});

const result = (patch: Partial<ProjectRunResult> = {}): ProjectRunResult => ({
  ok: true,
  detail: 'Started `npm run dev` — it is running at http://localhost:5173.',
  url: 'http://localhost:5173',
  output: 'Local: http://localhost:5173/',
  processId: 'app',
  plan: plan(),
  ...patch,
});

describe('RUN ▶ logic', () => {
  it('shows the button only with a folder, disables it while a GOAL run builds, and explains the plan', () => {
    const run = goalRun({ config: config({ workspace: 'C:\\p' }), status: 'paused', phase: 'paused' });
    expect(runButtonState(run, plan(), false)).toEqual({ visible: true, disabled: false, title: `Run the project: ${plan().summary}` });
    expect(runButtonState(run, null, false).title).toBe(RUN_BUTTON_DEFAULT_TITLE);
    expect(runButtonState({ ...run, config: config({ workspace: '' }) }, null, false).visible).toBe(false);
    expect(runButtonState(run, plan(), true)).toMatchObject({ disabled: true, title: 'Starting the project…' });

    const building = goalRun({ config: config({ workspace: 'C:\\p' }), status: 'running', phase: 'building' });
    expect(engineOwnsApp(building)).toBe(true);
    expect(runButtonState(building, plan(), false)).toEqual({ visible: true, disabled: true, title: RUN_BUTTON_BUSY_TITLE });
    expect(engineOwnsApp({ ...building, phase: 'paused' })).toBe(false);
    // a LIVE run's engine does not start the app for checks
    expect(engineOwnsApp(liveRun({ status: 'running', phase: 'live' }))).toBe(false);
  });

  it('prefers the plan stored on the run, else the loaded one', () => {
    const loaded = plan({ summary: 'loaded' });
    expect(currentPlan(goalRun(), loaded)).toBe(loaded);
    const stored = plan({ summary: 'stored' });
    expect(currentPlan(goalRun({ runPlan: stored }), loaded)).toBe(stored);
    expect(currentPlan(goalRun(), undefined)).toBeNull();
  });

  it('headlines and tones of results', () => {
    expect(resultHeadline(result())).toBe('Running');
    expect(resultTone(result())).toBe('success');
    expect(resultHeadline(result({ url: null }))).toBe('Started');
    expect(resultHeadline(result({ processId: null, url: null, plan: plan({ kind: 'cli', url: null }) }))).toBe('Finished');
    expect(resultHeadline(result({ processId: null, url: 'file:///C:/p/index.html', plan: plan({ kind: 'static', run: null }) }))).toBe('Static page');
    const failed = result({ ok: false, url: null, output: 'Error: boom' });
    expect([resultHeadline(failed), resultTone(failed)]).toEqual(['Did not run', 'danger']);
    const nothing = result({ ok: false, url: null, output: null, processId: null, plan: plan({ kind: 'unknown', run: null, url: null }) });
    expect([resultHeadline(nothing), resultTone(nothing)]).toEqual(['Nothing to run yet', 'muted']);
    expect(isWebUrl('http://localhost:5173')).toBe(true);
    expect(isWebUrl('file:///C:/p/index.html')).toBe(false);
    expect(isWebUrl(null)).toBe(false);
  });
});

describe('REST client', () => {
  beforeEach(() => requestMock.mockReset());

  it('calls the §20 endpoints', async () => {
    const { reinforceApi, RUN_PROJECT_TIMEOUT_MS } = await import('../../src/web/api/reinforceApi');
    requestMock.mockResolvedValue({});
    await reinforceApi.getRunPlan('r 1');
    expect(requestMock).toHaveBeenLastCalledWith('GET', '/api/reinforce/r%201/run-plan', undefined, { timeoutMs: 30_000 });
    await reinforceApi.runProject('r1');
    expect(requestMock).toHaveBeenLastCalledWith('POST', '/api/reinforce/r1/run-project', {}, { timeoutMs: RUN_PROJECT_TIMEOUT_MS });
    await reinforceApi.runProject('r1', { mode: 'once', command: 'python main.py' });
    expect(requestMock).toHaveBeenLastCalledWith('POST', '/api/reinforce/r1/run-project', { mode: 'once', command: 'python main.py' }, { timeoutMs: RUN_PROJECT_TIMEOUT_MS });
    await reinforceApi.newFolder({ goal: 'A snake game' });
    expect(requestMock).toHaveBeenLastCalledWith('POST', '/api/reinforce/new-folder', { goal: 'A snake game' }, { timeoutMs: 30_000 });
  });
});

describe('store actions', () => {
  type Store = typeof import('../../src/web/state/reinforceStore');
  let rf: Store;

  beforeEach(async () => {
    vi.resetModules();
    requestMock.mockReset();
    addToast.mockReset();
    const app = await import('../../src/web/state/store');
    rf = await import('../../src/web/state/reinforceStore');
    rf.resetReinforceStoreForTests();
    app.useApp.setState({ initialized: true, section: 'chat', mode: 'chat', addToast } as never);
  });

  it('runProject tracks busy → result, stores the plan, refuses a second call meanwhile and keeps errors', async () => {
    let resolve!: (v: ProjectRunResult) => void;
    requestMock.mockImplementationOnce(() => new Promise<ProjectRunResult>((r) => (resolve = r)));
    const pending = rf.useReinforce.getState().runProject('r1');
    expect(rf.useReinforce.getState().projectRuns.r1).toEqual({ busy: true, result: null, error: null });
    expect(await rf.useReinforce.getState().runProject('r1')).toBeNull();
    expect(requestMock).toHaveBeenCalledTimes(1);
    resolve(result());
    expect(await pending).toEqual(result());
    expect(rf.useReinforce.getState().projectRuns.r1).toEqual({ busy: false, result: result(), error: null });
    expect(rf.useReinforce.getState().runPlans.r1).toEqual(plan());

    const err = Object.assign(new Error('The run is building and checking the project right now'), { status: 409 });
    requestMock.mockRejectedValueOnce(err);
    expect(await rf.useReinforce.getState().runProject('r1', { mode: 'once' })).toBeNull();
    expect(requestMock).toHaveBeenLastCalledWith('POST', '/api/reinforce/r1/run-project', { mode: 'once' }, expect.anything());
    expect(rf.useReinforce.getState().projectRuns.r1).toMatchObject({ busy: false, result: null, error: expect.stringContaining('building') });

    rf.useReinforce.getState().clearProjectRun('r1');
    expect(rf.useReinforce.getState().projectRuns.r1).toBeUndefined();
  });

  it('loadRunPlan stores a valid plan only', async () => {
    requestMock.mockResolvedValueOnce(plan());
    expect(await rf.useReinforce.getState().loadRunPlan('r2')).toEqual(plan());
    expect(rf.useReinforce.getState().runPlans.r2).toEqual(plan());
    requestMock.mockRejectedValueOnce(new Error('offline'));
    expect(await rf.useReinforce.getState().loadRunPlan('r3')).toBeNull();
    requestMock.mockResolvedValueOnce({ nope: true });
    expect(await rf.useReinforce.getState().loadRunPlan('r4')).toBeNull();
    expect(Object.keys(rf.useReinforce.getState().runPlans)).toEqual(['r2']);
  });

  it('renders RUN ▶ (tooltip = the plan, disabled while building) and NEW FOLDER only for project folders', async () => {
    const { createElement } = await import('react');
    const { renderToStaticMarkup } = await import('react-dom/server');
    const { RunProjectButton } = await import('../../src/web/components/reinforce/chat/RunProjectButton');
    const { FolderField } = await import('../../src/web/components/reinforce/FolderField');
    const ready = goalRun({ config: config({ workspace: 'C:\\p' }), status: 'paused', phase: 'paused', runPlan: plan() });
    const html = renderToStaticMarkup(createElement(RunProjectButton, { run: ready }));
    expect(html).toContain('Run</button>');
    expect(html).toContain('title="Run the project: Node (Vite) · run `npm run dev` → http://localhost:5173"');
    expect(html).not.toContain('disabled');
    const building = renderToStaticMarkup(createElement(RunProjectButton, { run: { ...ready, status: 'running', phase: 'evaluating' } }));
    expect(building).toContain('disabled=""');
    expect(building).toContain(RUN_BUTTON_BUSY_TITLE);
    expect(renderToStaticMarkup(createElement(RunProjectButton, { run: { ...ready, config: config({ workspace: '' }) } }))).toBe('');

    const field = (props: Record<string, unknown>) =>
      renderToStaticMarkup(createElement(FolderField, { id: 'f', value: '', onChange: () => undefined, ...props } as never));
    expect(field({ newFolderGoal: 'A snake game' })).toContain('New folder');
    expect(field({ newFolderGoal: '' })).toContain('New folder');
    expect(field({})).not.toContain('New folder');
  });

  it('newFolder returns the created path or toasts the error', async () => {
    requestMock.mockResolvedValueOnce({ path: 'C:\\Users\\me\\Somnus Projects\\snake-game' });
    expect(await rf.useReinforce.getState().newFolder({ goal: 'A snake game' })).toBe('C:\\Users\\me\\Somnus Projects\\snake-game');
    requestMock.mockRejectedValueOnce(new Error('disk full'));
    expect(await rf.useReinforce.getState().newFolder({ name: 'x' })).toBeNull();
    expect(addToast).toHaveBeenCalledWith('error', expect.stringContaining('disk full'));
  });
});
