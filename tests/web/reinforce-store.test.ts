import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { ReinforceRun } from '../../src/shared/protocol';
import { config, goalRun, liveConfig, liveRun, metrics, step } from './reinforce-fixtures';

const reinforceApiMock = vi.hoisted(() => ({
  list: vi.fn(),
  create: vi.fn(),
  get: vi.fn(),
  update: vi.fn(),
  action: vi.fn(),
  restore: vi.fn(),
  remove: vi.fn(),
  suggest: vi.fn(),
  getSession: vi.fn(),
  draft: vi.fn(),
  sendMessage: vi.fn(),
  applyPatch: vi.fn(),
  dismissPatch: vi.fn(),
}));

const apiMock = vi.hoisted(() => ({ browse: vi.fn() }));

const socketMock = vi.hoisted(() => ({
  connect: vi.fn(),
  send: vi.fn(),
  onEvent: vi.fn(() => () => {}),
  onStatus: vi.fn(() => () => {}),
  isConnected: vi.fn(() => true),
}));

vi.mock('../../src/web/api/rest', () => {
  class ApiError extends Error {
    status: number;
    constructor(message: string, status: number) {
      super(message);
      this.status = status;
    }
  }
  return { api: apiMock, request: vi.fn(), ApiError };
});
vi.mock('../../src/web/api/ws', () => ({ socket: socketMock }));
vi.mock('../../src/web/api/reinforceApi', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../src/web/api/reinforceApi')>();
  return { ...actual, reinforceApi: reinforceApiMock };
});

type AppModule = typeof import('../../src/web/state/store');
type ReinforceModule = typeof import('../../src/web/state/reinforceStore');
type RestModule = typeof import('../../src/web/api/rest');

let app: AppModule;
let rf: ReinforceModule;
let rest: RestModule;

function flush(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function state() {
  return rf.useReinforce.getState();
}

function draftRun(patch: Partial<ReinforceRun> = {}): ReinforceRun {
  return goalRun({ status: 'draft', phase: 'setup', iterations: [], bestIteration: null, bestScore: null, ...patch });
}

beforeEach(async () => {
  vi.resetModules();
  for (const fn of Object.values(reinforceApiMock)) fn.mockReset();
  apiMock.browse.mockReset();
  reinforceApiMock.get.mockImplementation(async (id: string) => (id === 'run_live' ? liveRun() : goalRun()));
  app = await import('../../src/web/state/store');
  rf = await import('../../src/web/state/reinforceStore');
  rest = await import('../../src/web/api/rest');
  rf.resetReinforceStoreForTests();
  app.useApp.setState({ initialized: true, section: 'chat', mode: 'chat' });
  rf.useReinforce.setState({ initialized: true });
});

describe('server events', () => {
  it('stores goal and LIVE runs with kind-aware summaries', () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: liveRun() });
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: goalRun({ updatedAt: 20 }) });
    const { summaries, runs } = state();
    expect(summaries.map((s) => s.id)).toEqual(['run_goal', 'run_live']);
    expect(summaries[1]).toMatchObject({ kind: 'live', liveReward: 0.42, championVersion: 2, iterations: 3 });
    expect(summaries[0]).toMatchObject({ kind: 'goal', bestScore: 72.5 });
    expect(runs.run_live.config.kind).toBe('live');
  });

  it('ignores copies older than the one it holds', () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: liveRun({ updatedAt: 10 }) });
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: liveRun({ updatedAt: 5, title: 'Stale' }) });
    expect(state().runs.run_live.title).toBe('Predict direction');
  });

  it('LIVE step batches refresh the rolling reward without touching the loaded run (owned by liveStore)', () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: liveRun() });
    const run = state().runs.run_live;
    rf.handleReinforceEvent({
      type: 'reinforce_live_steps',
      runId: 'run_live',
      steps: [step(2, -1), step(3, 1)],
      metrics: metrics({ steps: 3, rollingReward: 0.1 }),
    });
    expect(state().runs.run_live).toBe(run);
    expect(state().summaries[0].liveReward).toBe(0.1);

    const before = state();
    rf.handleReinforceEvent({ type: 'reinforce_live_steps', runId: 'run_live', steps: [], metrics: metrics({ rollingReward: 0.1 }) });
    rf.handleReinforceEvent({ type: 'reinforce_live_steps', runId: 'unknown', steps: [step(1, 1)], metrics: metrics() });
    expect(state()).toBe(before);
  });

  it('updates the summary of a LIVE run that is listed but not loaded', () => {
    rf.useReinforce.setState({
      summaries: [{ id: 'run_x', title: 'X', status: 'running', phase: 'live', workspace: 'C:\\x', iterations: 1, bestScore: null, updatedAt: 1, kind: 'live', liveReward: null, championVersion: 1 }],
    });
    rf.handleReinforceEvent({ type: 'reinforce_live_steps', runId: 'run_x', steps: [], metrics: metrics({ rollingReward: -0.5 }) });
    expect(state().summaries[0].liveReward).toBe(-0.5);
    expect(state().runs.run_x).toBeUndefined();
  });

  it('clears a pause request once the run reports paused', async () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: goalRun() });
    reinforceApiMock.action.mockResolvedValue(goalRun({ updatedAt: 11 }));
    await state().runAction('run_goal', 'pause');
    expect(state().requests.run_goal?.action).toBe('pause');
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: goalRun({ updatedAt: 12, status: 'paused', phase: 'paused' }) });
    expect(state().requests.run_goal).toBeUndefined();
  });
});

describe('routing', () => {
  it('selectRun navigates through the section route and loads the run', async () => {
    state().selectRun('run_live');
    expect(app.useSectionRoute.getState().reinforceRunId).toBe('run_live');
    expect(state().selectedRunId).toBe('run_live');
    expect(app.useApp.getState().section).toBe('reinforce');
    await flush();
    expect(reinforceApiMock.get).toHaveBeenCalledWith('run_live');
    expect(state().runs.run_live).toBeDefined();
  });

  it('mirrors route changes made by the main store (hash, sidebar)', () => {
    app.openReinforceRun('run_goal');
    expect(state().selectedRunId).toBe('run_goal');
    app.useSectionRoute.setState({ reinforceRunId: null });
    expect(state().selectedRunId).toBeNull();
  });

  it('a deleted selected run returns the section home and forgets its chat state', () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: goalRun() });
    state().selectRun('run_goal');
    state().editConfig('run_goal', { maxIterations: 3 });
    rf.handleReinforceEvent({ type: 'reinforce_deleted', runId: 'run_goal' });
    expect(state().selectedRunId).toBeNull();
    expect(app.useApp.getState().section).toBe('reinforce');
    expect(state().summaries).toEqual([]);
    expect(state().edits.run_goal).toBeUndefined();
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: goalRun({ updatedAt: 99 }) });
    expect(state().runs.run_goal).toBeUndefined();
  });

  it("doesn't pull the user into Reinforce when a remembered run is deleted elsewhere", () => {
    state().selectRun('run_goal');
    app.useApp.setState({ section: 'chat' });
    rf.handleReinforceEvent({ type: 'reinforce_deleted', runId: 'run_goal' });
    expect(app.useApp.getState().section).toBe('chat');
    expect(app.useSectionRoute.getState().reinforceRunId).toBeNull();
    expect(state().selectedRunId).toBeNull();
  });
});

describe('new run flow', () => {
  it('the sidebar NEW RUN event opens the chat-first home and requests composer focus', () => {
    rf.useReinforce.setState({ homeView: 'goal' });
    state().selectRun('run_goal');
    rf.handleNewItemEvent(new CustomEvent(rf.REINFORCE_NEW_ITEM_EVENT, { detail: { section: 'reinforce' } }));
    expect(state().homeView).toBe('home');
    expect(state().newRunRequest).toBe(1);
    expect(state().selectedRunId).toBeNull();
    rf.handleNewItemEvent(new CustomEvent(rf.REINFORCE_NEW_ITEM_EVENT, { detail: { section: 'train' } }));
    expect(state().newRunRequest).toBe(1);
  });

  it('startNewRun picks a kind; a fresh GOAL form drops a draft-run edit', () => {
    const edit = { title: 'Edit', config: goalRun().config, editingRunId: 'run_goal' };
    state().setDraft(edit);
    state().startNewRun('goal');
    expect(state().homeView).toBe('goal');
    expect(state().draft).toBeNull();

    const draft = { title: 'Mine', config: goalRun().config, editingRunId: null };
    state().setDraft(draft);
    state().startNewRun('live');
    expect(state().homeView).toBe('live');
    expect(state().draft).toBe(draft);
  });

  it('advanced setup and the prefilled LIVE wizard', () => {
    state().showAdvanced();
    expect(state().homeView).toBe('advanced');
    const target = { runId: 'run_live', config: liveRun().config, title: 'Predict' };
    state().openLiveWizard(target);
    expect(state().homeView).toBe('live');
    expect(state().liveWizard).toBe(target);
    state().startNewRun('live');
    expect(state().liveWizard).toBeNull();
    state().openLiveWizard(target);
    state().showHome();
    expect(state()).toMatchObject({ homeView: 'home', liveWizard: null });
  });

  it('newRun prefills the GOAL form and onRunCreated opens the new run', () => {
    state().newRun({ config: goalRun().config, title: 'Again' });
    expect(state().homeView).toBe('goal');
    expect(state().draft?.title).toBe('Again');

    rf.useReinforce.setState({ homeView: 'live' });
    state().onRunCreated(liveRun());
    expect(state().homeView).toBe('home');
    expect(state().selectedRunId).toBe('run_live');
    expect(state().runs.run_live).toBeDefined();
    expect(state().summaries[0]).toMatchObject({ id: 'run_live', kind: 'live' });
  });
});

describe('chat-first creation', () => {
  it('drafts a run from the home composer and opens it with SETTINGS', async () => {
    apiMock.browse.mockResolvedValue({ path: 'C:\\work\\todo', parent: 'C:\\work', entries: [], roots: [] });
    reinforceApiMock.draft.mockResolvedValue(draftRun({ id: 'run_draft' }));
    state().setHomeDraft({ text: '  Build a todo app ', workspace: '"C:\\work\\todo"', kind: 'auto' });

    const run = await state().createDraft();
    expect(apiMock.browse).toHaveBeenCalledWith('C:\\work\\todo');
    expect(reinforceApiMock.draft).toHaveBeenCalledWith({ text: 'Build a todo app', workspace: 'C:\\work\\todo', kind: null });
    expect(run?.id).toBe('run_draft');
    expect(state().selectedRunId).toBe('run_draft');
    expect(state().panel).toEqual({ open: true, tab: 'settings' });
    expect(state().homeDraft).toEqual({ text: '', workspace: '"C:\\work\\todo"', kind: 'auto', autopilot: true });
    expect(state()).toMatchObject({ drafting: false, draftError: null, homeView: 'home' });
    // Autopilot on (the default): the coordinator's draft is used as is.
    expect(reinforceApiMock.update).not.toHaveBeenCalled();
  });

  it('turns autopilot off on the fresh draft when the composer switch is off', async () => {
    reinforceApiMock.draft.mockResolvedValue(draftRun({ id: 'run_draft', config: config({ autopilot: true }) }));
    reinforceApiMock.update.mockResolvedValue(draftRun({ id: 'run_draft', config: config({ autopilot: false }) }));
    state().setHomeDraft({ text: 'Build a todo app', autopilot: false });

    const run = await state().createDraft();
    expect(reinforceApiMock.update).toHaveBeenCalledWith('run_draft', { config: { autopilot: false } });
    expect(run?.config.autopilot).toBe(false);
    expect(state().runs.run_draft?.config.autopilot).toBe(false);
    expect(state().homeDraft.autopilot).toBe(false);
  });

  it('passes an explicit kind and reports server errors inline', async () => {
    reinforceApiMock.draft.mockRejectedValue(new rest.ApiError('Not found: POST /api/reinforce/draft', 404));
    state().setHomeDraft({ text: 'Every 5 s learn to predict', kind: 'live' });
    expect(await state().createDraft()).toBeNull();
    expect(reinforceApiMock.draft).toHaveBeenCalledWith({ text: 'Every 5 s learn to predict', workspace: null, kind: 'live' });
    expect(state().draftError).toMatch(/Advanced setup/);
    expect(state().homeDraft.text).toBe('Every 5 s learn to predict');
    expect(state().selectedRunId).toBeNull();
    state().setHomeDraft({ text: 'Every 5 s learn to predict the price' });
    expect(state().draftError).toBeNull();
  });

  it("doesn't draft with an unreadable folder or an empty description", async () => {
    apiMock.browse.mockRejectedValue(new Error('ENOENT'));
    state().setHomeDraft({ text: 'x', workspace: 'C:\\missing' });
    expect(await state().createDraft()).toBeNull();
    expect(state().draftError).toBe("Can't open that folder: ENOENT");
    state().setHomeDraft({ text: '   ' });
    expect(await state().createDraft()).toBeNull();
    expect(reinforceApiMock.draft).not.toHaveBeenCalled();
  });
});

describe('run chat', () => {
  it('shows a sent message immediately and drops it once the server confirms', async () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: goalRun() });
    let resolve!: (run: ReinforceRun) => void;
    reinforceApiMock.sendMessage.mockReturnValue(new Promise<ReinforceRun>((r) => (resolve = r)));

    const sent = state().sendMessage('run_goal', '  add dark mode ');
    expect(state().outbox.run_goal).toMatchObject([{ text: 'add dark mode', status: 'sending', error: null }]);
    expect(reinforceApiMock.sendMessage).toHaveBeenCalledWith('run_goal', 'add dark mode');

    resolve(
      goalRun({
        updatedAt: 11,
        thread: [{ id: 'u1', at: Date.now(), kind: 'user', text: 'add dark mode', appliedAt: null, appliedIn: null }],
      }),
    );
    await expect(sent).resolves.toBe(true);
    expect(state().outbox.run_goal).toBeUndefined();
    expect(state().runs.run_goal.thread).toHaveLength(1);
    expect(await state().sendMessage('run_goal', '   ')).toBe(false);
  });

  it('keeps a failed message with retry and discard', async () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: goalRun() });
    reinforceApiMock.sendMessage.mockRejectedValueOnce(new Error('offline'));
    expect(await state().sendMessage('run_goal', 'use tailwind')).toBe(false);
    const [failed] = state().outbox.run_goal;
    expect(failed).toMatchObject({ status: 'failed', error: 'offline' });

    reinforceApiMock.sendMessage.mockResolvedValueOnce(goalRun({ updatedAt: 12 }));
    expect(await state().retryMessage('run_goal', failed.id)).toBe(true);
    expect(state().outbox.run_goal).toBeUndefined();

    reinforceApiMock.sendMessage.mockRejectedValueOnce(new Error('offline'));
    await state().sendMessage('run_goal', 'again');
    state().discardMessage('run_goal', state().outbox.run_goal[0].id);
    expect(state().outbox.run_goal).toBeUndefined();
  });

  it('applies and dismisses proposed patches', async () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: goalRun() });
    reinforceApiMock.applyPatch.mockResolvedValue(goalRun({ updatedAt: 20, config: config({ maxIterations: 12 }) }));
    const applying = state().resolvePatch('run_goal', 'c1', 'apply');
    expect(state().patchBusy.c1).toBe('apply');
    expect(await state().resolvePatch('run_goal', 'c1', 'dismiss')).toBe(false);
    expect(await applying).toBe(true);
    expect(reinforceApiMock.applyPatch).toHaveBeenCalledWith('run_goal', 'c1');
    expect(state().runs.run_goal.config.maxIterations).toBe(12);
    expect(state().patchBusy.c1).toBeUndefined();

    reinforceApiMock.dismissPatch.mockResolvedValue(goalRun({ updatedAt: 21 }));
    expect(await state().resolvePatch('run_goal', 'c2', 'dismiss')).toBe(true);
    expect(reinforceApiMock.dismissPatch).toHaveBeenCalledWith('run_goal', 'c2');
  });

  it('remembers the side panel state', () => {
    state().setPanel({ open: true, tab: 'learnings' });
    state().togglePanel();
    expect(state().panel).toEqual({ open: false, tab: 'learnings' });
    state().openPanel('dashboard');
    expect(state().panel).toEqual({ open: true, tab: 'dashboard' });
  });
});

describe('settings edits', () => {
  it('saves hot edits of a running run as a PATCH of only the changed fields', async () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: goalRun() });
    state().editConfig('run_goal', { maxIterations: 12 });
    state().editConfig('run_goal', { targetScore: 90 });
    expect(state().edits.run_goal).toEqual({ config: { maxIterations: 12 }, live: {} });

    reinforceApiMock.update.mockResolvedValue(goalRun({ updatedAt: 20, config: config({ maxIterations: 12 }) }));
    expect(await state().saveEdits('run_goal')).toBe(true);
    expect(reinforceApiMock.update).toHaveBeenCalledWith('run_goal', { config: { maxIterations: 12 } });
    expect(state().edits.run_goal).toBeUndefined();
    expect(state().busy.run_goal).toBeUndefined();

    state().editConfig('run_goal', { maxIterations: 8 });
    state().editConfig('run_goal', { maxIterations: 12 });
    expect(state().edits.run_goal).toBeUndefined();
  });

  it('refuses fields the run status does not allow and invalid values', async () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: goalRun() });
    state().editConfig('run_goal', { workspace: 'C:\\other' });
    expect(await state().saveEdits('run_goal')).toBe(false);
    expect(state().saveErrors.run_goal).toMatch(/Project folder can't change while the run is running/);

    state().discardEdits('run_goal');
    state().editConfig('run_goal', { goal: '   ' });
    expect(await state().saveEdits('run_goal')).toBe(false);
    expect(state().saveErrors.run_goal).toBe('Describe the goal.');
    expect(reinforceApiMock.update).not.toHaveBeenCalled();
  });

  it('shows the server error inline when a save is refused', async () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: goalRun({ status: 'paused', phase: 'paused' }) });
    state().editConfig('run_goal', { patience: 5 });
    reinforceApiMock.update.mockRejectedValue(new rest.ApiError('Refused: patience', 409));
    expect(await state().saveEdits('run_goal')).toBe(false);
    expect(state().saveErrors.run_goal).toBe("Couldn't save: Refused: patience");
    expect(state().edits.run_goal).toBeDefined();
  });

  it('sends LIVE edits as the merged live config with the objective mirrored into goal', async () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: liveRun({ status: 'paused', phase: 'paused' }) });
    state().editLive('run_live', { objective: ' Predict better ', intervalSeconds: 10 });
    reinforceApiMock.update.mockResolvedValue(liveRun({ updatedAt: 30, status: 'paused', phase: 'paused' }));
    expect(await state().saveEdits('run_live')).toBe(true);
    expect(reinforceApiMock.update).toHaveBeenCalledWith('run_live', {
      config: { live: { ...liveConfig(), objective: 'Predict better', intervalSeconds: 10 }, goal: 'Predict better' },
    });
  });

  it('START on an incomplete draft opens SETTINGS instead of starting', async () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: draftRun({ config: config({ workspace: '' }) }) });
    expect(await state().startDraft('run_goal')).toBe(false);
    expect(reinforceApiMock.action).not.toHaveBeenCalled();
    expect(state().panel).toEqual({ open: true, tab: 'settings' });
    expect(state().saveErrors.run_goal).toMatch(/Choose a project folder/);
  });

  it('START saves pending edits first, then starts', async () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: draftRun() });
    state().editConfig('run_goal', { maxIterations: 3 });
    reinforceApiMock.update.mockResolvedValue(draftRun({ updatedAt: 20, config: config({ maxIterations: 3 }) }));
    reinforceApiMock.action.mockResolvedValue(goalRun({ updatedAt: 21, config: config({ maxIterations: 3 }) }));
    expect(await state().startDraft('run_goal')).toBe(true);
    expect(reinforceApiMock.update.mock.invocationCallOrder[0]).toBeLessThan(reinforceApiMock.action.mock.invocationCallOrder[0]);
    expect(reinforceApiMock.action).toHaveBeenCalledWith('run_goal', 'start');
    expect(state().runs.run_goal.status).toBe('running');
  });
});
