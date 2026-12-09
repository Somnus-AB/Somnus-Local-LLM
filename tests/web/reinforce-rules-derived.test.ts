import { describe, expect, it, vi } from 'vitest';
import type { EnvironmentProcessSpec, EnvironmentProcessState, RewardRule } from '../../src/shared/reinforce';
import { codeChangeView, envButtons, newEnvironmentSpec, normalizeEnvironmentSpecs } from '../../src/web/components/reinforce/chat/environmentLogic';
import * as chat from '../../src/web/components/reinforce/chat/threadLogic';
import * as live from '../../src/web/components/reinforce/live/liveLogic';
import * as rules from '../../src/web/components/reinforce/live/rulesLogic';
import { config, liveConfig, liveRun, liveState } from './reinforce-fixtures';

vi.mock('../../src/web/api/rest', () => ({ api: {}, request: vi.fn(), ApiError: class extends Error {} }));
vi.mock('../../src/web/api/ws', () => ({
  socket: {
    connect: vi.fn(),
    send: vi.fn(),
    onEvent: vi.fn(() => () => {}),
    onStatus: vi.fn(() => () => {}),
    isConnected: vi.fn(() => false),
  },
}));

const INIT = { workspace: 'C:\\work\\desk', builderModel: 'qwen3.6:latest', effort: 'medium' as const, contextWindow: 32768 };

const derived = (id: string, sign: RewardRule['sign'], description: string, definition: string): RewardRule => ({
  id,
  sign,
  description,
  weight: 1,
  definition,
  source: 'derived',
});

describe('rules no longer block (§14.1)', () => {
  it('a fresh LIVE draft has no rules and no rules issue; malformed rules still fail', () => {
    const draft = live.defaultLiveDraft(INIT);
    expect(draft.live.rewardRules).toEqual([]);
    const issues = live.validateLiveDraft(draft);
    expect(issues.some((i) => i.field === 'rules' || i.field.startsWith('rule'))).toBe(false);
    expect(issues.some((i) => /at least one/i.test(i.message))).toBe(false);
    expect(live.validateRules([])).toEqual([]);
    expect(live.validateRules([{ id: 'r1', sign: '+', description: '', weight: 0 }]).map((i) => i.field)).toEqual(['rule:r1', 'ruleWeight:r1']);
    expect(live.validateRules(Array.from({ length: 21 }, (_, i) => ({ id: `r${i + 1}`, sign: '+' as const, description: 'x', weight: 1 }))).map((i) => i.field)).toEqual([
      'rules',
    ]);
  });

  it('a LIVE draft without rules can start; the draft callout shows the hint instead', () => {
    const cfg = config({ kind: 'live', live: liveConfig({ rewardRules: [] }) });
    expect(chat.draftIssues(cfg, [])).toEqual([]);
    expect(chat.editIssues(cfg, ['live.rewardRules'], [])).toEqual([]);
    expect(rules.draftRulesHint(cfg)).toBe(rules.RULES_DERIVED_HINT);
    expect(rules.draftRulesHint(config({ kind: 'live', live: liveConfig() }))).toBeNull();
    expect(rules.draftRulesHint(config())).toBeNull();
    expect(rules.RULES_DERIVED_HINT).toMatch(/^No rules yet — they'll be worked out from your objective and the project/);
  });

  it('the wizard step rail says the rules are worked out at start', () => {
    const draft = live.defaultLiveDraft(INIT);
    expect(live.stepSummary(draft, 2)).toBe('Worked out at start · Code');
    expect(live.stepSummary(live.patchLive(draft, { rewardRules: [derived('r1', '+', 'won', 'pnl > 0')] }), 2)).toBe('1 + · 0 − · Code');
  });
});

describe('derived rules & definitions', () => {
  it('sanitizing keeps definitions and sources, drops empty definitions', () => {
    const clean = live.sanitizeRules([
      derived('r1', '+', '  equity  up ', '  account.equity  delta '),
      { id: 'r2', sign: '-', description: 'rejected order', weight: 2, definition: '   ', source: 'user' },
      { id: 'r3', sign: '+', description: 'plain', weight: 1 },
    ]);
    expect(clean[0]).toEqual({ id: 'r1', sign: '+', description: 'equity up', weight: 1, definition: 'account.equity delta', source: 'derived' });
    expect(clean[1]).toEqual({ id: 'r2', sign: '-', description: 'rejected order', weight: 2, source: 'user' });
    expect(clean[2]).toEqual({ id: 'r3', sign: '+', description: 'plain', weight: 1 });
    expect(rules.ruleDefinition(clean[0])).toBe('account.equity delta');
    expect(rules.ruleDefinition(clean[1])).toBeNull();
    expect(rules.isDerivedRule(clean[0])).toBe(true);
    expect(rules.isDerivedRule(clean[1])).toBe(false);
  });

  it('a changed definition counts as a structural change; the success criteria mention it', () => {
    const base = [derived('r1', '+', 'a', 'x')];
    expect(live.rulesChange(base, [{ ...base[0], definition: 'y' }])).toBe('structure');
    expect(live.rulesChange(base, [{ ...base[0], weight: 3 }])).toBe('weights');
    expect(live.describeRewardRules(base)).toBe('+ [r1 × 1] a (measured as: x)');
  });

  it('editing a derived rule’s text makes it the user’s own on save; weight-only edits keep the tag', () => {
    const before = [derived('r1', '+', 'equity up', 'equity delta'), derived('r2', '-', 'order rejected', 'POST /api/buy failed')];
    const after = rules.markEditedRules(before, [
      { ...before[0], weight: 4 },
      { ...before[1], description: 'order was rejected by the desk' },
      { id: 'r3', sign: '+', description: 'new', weight: 1 },
    ]);
    expect(after.map((r) => r.source ?? 'none')).toEqual(['derived', 'user', 'none']);
    expect(rules.markEditedRules(before, [{ ...before[0], definition: 'other' }])[0].source).toBe('user');
    expect(rules.markEditedRules(before, [{ ...before[0], sign: '-' }])[0].source).toBe('user');
    // Whitespace-only differences are not edits.
    expect(rules.markEditedRules(before, [{ ...before[0], description: ' equity  up ' }])[0].source).toBe('derived');

    // SETTINGS → SAVE: the PATCH carries the re-tagged rules.
    const cfg = config({ kind: 'live', live: liveConfig({ rewardRules: before }) });
    const edited = { ...cfg, live: { ...cfg.live!, rewardRules: [{ ...before[0], description: 'equity went up' }, before[1]] } };
    const keys = chat.editedKeys(cfg, chat.diffEdits(cfg, edited));
    expect(keys).toEqual(['live.rewardRules']);
    const patch = chat.buildConfigPatch(cfg, chat.normalizeEditedConfig(edited), keys);
    expect(patch.live?.rewardRules?.map((r) => r.source)).toEqual(['user', 'derived']);

    // LIVE wizard edit path too.
    const baseDraft = live.draftFromConfig(cfg, INIT);
    const nextDraft = live.patchLive(baseDraft, { rewardRules: [before[0], { ...before[1], description: 'reworded' }] });
    const result = live.buildLivePatch(baseDraft, nextDraft);
    expect(result.request.config?.live?.rewardRules?.map((r) => r.source)).toEqual(['derived', 'user']);
  });

  it('explains where the rules came from', () => {
    const at = Date.now() - 60_000;
    const view = rules.derivedRulesView({ at, explanation: "I'll measure progress like this: equity delta.", sources: ['README.md', '/api/trades', 'docs/API.md', 'feed.py'], model: 'qwen3.6:latest' })!;
    expect(view.line).toMatch(/^Worked out from your objective \+ README\.md, \/api\/trades, docs\/API\.md \+1 more · qwen3\.6/);
    expect(view.sources).toHaveLength(4);
    expect(view.explanation).toBe("I'll measure progress like this: equity delta.");
    expect(rules.derivedRulesView({ at, explanation: '', sources: [], model: '' })!.line).toMatch(/^Worked out from your objective \+ the project · /);
    expect(rules.derivedRulesView(null)).toBeNull();
    expect(rules.derivedRulesView(undefined)).toBeNull();
    expect(rules.derivedRulesView({ at: Number.NaN, explanation: '', sources: [], model: '' })).toBeNull();
  });
});

describe('reward audit', () => {
  it('maps verdicts to chips and tones', () => {
    const aligned = rules.rewardAuditView({ at: 1, verdict: 'aligned', note: 'tracks equity', rebaselined: false })!;
    expect(aligned).toMatchObject({ verdict: 'ALIGNED', tone: 'success', note: 'tracks equity', rebaselined: false });
    const degenerate = rules.rewardAuditView({ at: 1, verdict: 'degenerate', note: 'constant across versions', rebaselined: true })!;
    expect(degenerate).toMatchObject({ verdict: 'DEGENERATE', tone: 'danger', rebaselined: true });
    expect(degenerate.title).toContain(rules.REBASELINED_TEXT);
    expect(rules.rewardAuditView({ at: 1, verdict: 'unknown', note: '', rebaselined: false })).toMatchObject({ verdict: 'UNKNOWN', tone: 'default' });
    expect(rules.rewardAuditView({ at: 1, verdict: 'weird' as never, note: '', rebaselined: false })).toMatchObject({ verdict: 'UNKNOWN', tone: 'default' });
    expect(rules.rewardAuditView(null)).toBeNull();
    expect(rules.rewardAuditView(undefined)).toBeNull();
    expect(rules.auditTone('aligned')).toBe('success');
    expect(rules.auditTone('degenerate')).toBe('danger');
    expect(rules.auditTone(null)).toBe('default');
    expect(rules.REBASELINED_TEXT).toBe('rules revised — versions re-baselined');
  });
});

describe('thread events (§14)', () => {
  it('labels the three events and tells them apart from other events', () => {
    expect(chat.EVENT_LABELS.rules_derived).toBe('Rules derived');
    expect(chat.EVENT_LABELS.rules_changed).toBe('Rules changed');
    expect(chat.EVENT_LABELS.rebuilt).toBe('Rebuilt & restarted');
    expect(rules.isRulesEvent('rules_derived')).toBe(true);
    expect(rules.isRulesEvent('rules_changed')).toBe(true);
    expect(rules.isRulesEvent('rebuilt')).toBe(false);
    expect(rules.isRebuiltEvent('rebuilt')).toBe(true);
    expect(rules.isRebuiltEvent('retry')).toBe(false);
    expect(rules.isRulesEvent(null)).toBe(false);
  });

  it('renders them as event items with their labels', () => {
    const run = liveRun({
      thread: [
        { id: 'e1', at: 1, kind: 'event', event: 'rules_derived', text: 'Worked out 3 rules from README.md' },
        { id: 'e2', at: 2, kind: 'event', event: 'rules_changed', text: 'Revised after a degenerate audit' },
        { id: 'e3', at: 3, kind: 'event', event: 'rebuilt', text: 'Rebuilt and restarted desk to load 2 changed files (server.mjs, params.json)' },
      ],
    });
    const items = chat.buildChatItems(run).filter((i) => i.kind === 'event');
    expect(items.map((i) => (i as { event: string }).event)).toEqual(['rules_derived', 'rules_changed', 'rebuilt']);
    expect(items.map((i) => (i as { label: string }).label)).toEqual(['Rules derived', 'Rules changed', 'Rebuilt & restarted']);
    expect(items.map((i) => (i as { tone: string }).tone)).toEqual(['default', 'default', 'default']);
  });

  it('parses rebuild texts into process, file count and names', () => {
    const view = rules.rebuiltEventView('Rebuilt and restarted btc-5m-paper-desk to load 3 changed files (server.mjs, params.json, …)');
    expect(view).toMatchObject({ process: 'btc-5m-paper-desk', fileCount: 3, files: ['server.mjs', 'params.json'], truncated: true });
    expect(view.summary).toBe('3 changed files: server.mjs, params.json, …');
    expect(rules.rebuiltEventView('Restarted desk to load 1 changed file (index.js)')).toMatchObject({ process: 'desk', fileCount: 1, files: ['index.js'], truncated: false, summary: '1 changed file: index.js' });
    expect(rules.rebuiltEventView('Rebuilt after a build fix')).toMatchObject({ process: null, fileCount: null, files: [], summary: 'Rebuilt after a build fix' });
    expect(rules.rebuiltEventView('')).toMatchObject({ process: null, fileCount: null, summary: '' });
  });
});

describe('environment editor (§14.2)', () => {
  function spec(patch: Partial<EnvironmentProcessSpec> = {}): EnvironmentProcessSpec {
    return {
      id: 'env_desk',
      name: 'desk',
      command: 'npm start',
      cwd: null,
      readyUrl: null,
      readyPattern: null,
      readyTimeoutSeconds: 60,
      restartOnExit: true,
      keepRunningWhenPaused: true,
      ...patch,
    };
  }

  it('new processes carry the build fields; normalization writes them out', () => {
    expect(newEnvironmentSpec()).toMatchObject({ buildCommand: null, hotReload: false });
    const [a, b, c] = normalizeEnvironmentSpecs([
      spec({ buildCommand: '  npm run build ', hotReload: true }),
      spec({ id: 'b', name: 'feed', buildCommand: '   ' }),
      spec({ id: 'c', name: 'legacy' }),
    ]);
    expect(a).toMatchObject({ buildCommand: 'npm run build', hotReload: true });
    expect(b).toMatchObject({ buildCommand: null, hotReload: false });
    expect(c).toMatchObject({ buildCommand: null, hotReload: false });
  });

  it('saving serializes buildCommand and hotReload into the PATCH', () => {
    const base = config({ environment: [spec()] });
    const edited = { ...base, environment: [spec({ buildCommand: 'npm run build', hotReload: true })] };
    const keys = chat.editedKeys(base, chat.diffEdits(base, edited));
    expect(keys).toEqual(['environment']);
    const patch = chat.buildConfigPatch(base, chat.normalizeEditedConfig(edited), keys);
    expect(patch.environment?.[0]).toMatchObject({ command: 'npm start', buildCommand: 'npm run build', hotReload: true });
    expect(chat.editIssues(chat.normalizeEditedConfig(edited), keys, [])).toEqual([]);
  });

  it('shows CODE CHANGED SINCE START from the server’s optional fields and offers REBUILD', () => {
    const state = (patch: Partial<EnvironmentProcessState> & Record<string, unknown> = {}): EnvironmentProcessState => ({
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
    });
    expect(codeChangeView(state())).toBeNull();
    expect(codeChangeView(state({ codeChanged: false, changedFiles: 3 }))).toBeNull();
    expect(codeChangeView(state({ codeChanged: true }))).toMatchObject({ chip: 'CODE CHANGED SINCE START', files: null, sub: null });
    expect(codeChangeView(state({ codeChanged: true, changedFiles: 3 }))).toMatchObject({ files: 3, sub: '3 files' });
    expect(codeChangeView(state({ codeChanged: true, changedFiles: 1 }))?.sub).toBe('1 file');
    expect(codeChangeView(null)).toBeNull();

    expect(envButtons(state()).rebuild).toBe(true);
    expect(envButtons(state({ status: 'starting' })).rebuild).toBe(false);
    expect(envButtons(state({ external: true })).rebuild).toBe(false);
    expect(envButtons(null).rebuild).toBe(true);
  });
});

it('the fixtures still describe a run whose rules the user wrote', () => {
  expect(rules.derivedRulesView(liveState().derivedRules ?? null)).toBeNull();
  expect(rules.rewardAuditView(liveState().rewardAudit ?? null)).toBeNull();
});
