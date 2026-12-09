import { describe, expect, it } from 'vitest';
import type { ReinforceConfig } from '../../src/shared/protocol';
import type { LiveConfig } from '../../src/shared/reinforce';
import { HOT_LIVE_FIELDS } from '../../src/shared/reinforceThread';
import { fieldAvailability, fieldLabel, formatFieldValue, isHotField } from '../../src/web/components/reinforce/chat/threadLogic';
import {
  LIVE_CONFIG_LABELS,
  LOCK_REASON_RUNNING,
  LOCK_REASON_SETUP,
  buildLivePatch,
  buildLiveReinforceConfig,
  configKey,
  defaultLiveDraft,
  draftFromConfig,
  liveEditLocks,
  lockGroupOf,
  patchFeed,
  patchLive,
  selectFeedKind,
  validateLiveEdit,
  type LiveWizardDraft,
} from '../../src/web/components/reinforce/live/liveLogic';

const INIT = { workspace: '', builderModel: '', effort: 'medium' as const, contextWindow: 32768 };

/** A config as the server stores it for a LIVE run created by the wizard. */
function savedConfig(over: Partial<ReinforceConfig> = {}, live: Partial<LiveConfig> = {}): ReinforceConfig {
  let d = defaultLiveDraft({ ...INIT, builderModel: 'qwen3.6:latest' });
  d = patchLive(d, {
    objective: 'predict the next price move',
    rewardRules: [
      { id: 'r1', sign: '+', description: 'the direction was right', weight: 2 },
      { id: 'r2', sign: '-', description: 'the direction was wrong', weight: 1 },
    ],
  });
  d = selectFeedKind(d, 'http');
  d = patchFeed(d, 'http', { url: 'https://api.example.com/price', jsonPath: 'data.price' });
  d = { ...d, workspace: 'C:\\work\\trader', httpHeadersText: 'Accept: application/json' };
  const cfg = buildLiveReinforceConfig(d);
  return { ...cfg, ...over, live: { ...(cfg.live as LiveConfig), ...live } };
}

function edited(base: LiveWizardDraft, fn: (d: LiveWizardDraft) => LiveWizardDraft): LiveWizardDraft {
  return fn(base);
}

describe('draftFromConfig', () => {
  it('round-trips a saved config through the wizard draft', () => {
    const cfg = savedConfig();
    const draft = draftFromConfig(cfg, INIT, { title: 'Trader' });
    expect(draft.title).toBe('Trader');
    expect(draft.httpHeadersText).toBe('Accept: application/json');
    expect(draft.feeds.http).toEqual(cfg.live?.feed);
    expect(buildLiveReinforceConfig(draft)).toEqual(cfg);
  });

  it('keeps live action mode only when it was already confirmed', () => {
    const cfg = savedConfig({}, { actionMode: 'live' });
    const confirmed = draftFromConfig(cfg, INIT, { acknowledged: true });
    expect(confirmed.liveAcknowledged).toBe(true);
    expect(buildLiveReinforceConfig(confirmed).live?.actionMode).toBe('live');
    // A prefilled (e.g. coordinator-drafted) config must be confirmed again in the wizard.
    const prefilled = draftFromConfig(cfg, INIT);
    expect(prefilled.liveAcknowledged).toBe(false);
    expect(buildLiveReinforceConfig(prefilled).live?.actionMode).toBe('shadow');
  });

  it('completes partial configs with defaults and keeps explicit nulls', () => {
    const partial = {
      ...savedConfig(),
      builderModel: '',
      maxMinutes: undefined,
      live: { objective: '', feed: { kind: 'agent_built', description: 'BTC price every 10 s' }, learnEveryMinutes: null, rewardRules: [] },
    } as unknown as ReinforceConfig;
    const draft = draftFromConfig({ ...partial, goal: 'track btc' }, { ...INIT, builderModel: 'fallback:1b' });
    expect(draft.live.objective).toBe('track btc');
    expect(draft.live.feed).toEqual({ kind: 'agent_built', description: 'BTC price every 10 s' });
    expect(draft.feeds.poll_command).toEqual({ kind: 'poll_command', command: '' });
    expect(draft.live.intervalSeconds).toBe(5);
    expect(draft.live.learnEveryMinutes).toBeNull();
    expect(draft.live.learnEveryObservations).toBe(200);
    // §14.1: an empty rule list stays empty — the run works the rules out itself.
    expect(draft.live.rewardRules).toEqual([]);
    expect(draft.builderModel).toBe('fallback:1b');
    expect(draft.maxMinutes).toBeNull();

    const unknownFeed = draftFromConfig({ ...partial, live: { ...partial.live, feed: { kind: 'carrier_pigeon' } } } as unknown as ReinforceConfig, INIT);
    expect(unknownFeed.live.feed.kind).toBe('poll_command');
  });

  it('identifies saved settings by title and config', () => {
    const cfg = savedConfig();
    expect(configKey(cfg, 'a')).toBe(configKey(savedConfig(), 'a'));
    expect(configKey(cfg, 'a')).not.toBe(configKey(cfg, 'b'));
    expect(configKey(cfg)).not.toBe(configKey(savedConfig({ yolo: false })));
  });
});

describe('edit locks', () => {
  it('locks nothing for new and draft runs', () => {
    expect(liveEditLocks(null)).toEqual({});
    expect(liveEditLocks('draft')).toEqual({});
  });

  it('fixes the workspace, feed and runtime after setup', () => {
    for (const status of ['paused', 'completed', 'stopped', 'failed'] as const) {
      expect(liveEditLocks(status)).toEqual({ workspace: LOCK_REASON_SETUP, feed: LOCK_REASON_SETUP, runtime: LOCK_REASON_SETUP });
    }
  });

  it('allows exactly the HOT live fields while running', () => {
    const locks = liveEditLocks('running');
    expect(locks.rewardMode).toBe(LOCK_REASON_RUNNING);
    const lockedLiveKeys = (Object.keys(LIVE_CONFIG_LABELS) as (keyof LiveConfig)[]).filter((k) =>
      ['feed', 'runtime', 'rewardMode', 'rewardDelaySteps', 'actionMode', 'policyKind', 'policyDir', 'sourceTagTemplate'].includes(k)
        ? !!locks[k as keyof typeof locks]
        : false,
    );
    const hot = new Set<string>(HOT_LIVE_FIELDS);
    const notHot = (Object.keys(LIVE_CONFIG_LABELS) as string[]).filter((k) => !hot.has(k)).sort();
    expect([...lockedLiveKeys].sort()).toEqual(notHot);
    expect(lockedLiveKeys.some((k) => hot.has(k))).toBe(false);
    expect(locks.workspace).toBe(LOCK_REASON_SETUP);
  });

  it('maps validation fields to lock groups', () => {
    expect(lockGroupOf('workspace')).toBe('workspace');
    expect(lockGroupOf('feed.url')).toBe('feed');
    expect(lockGroupOf('rewardDelaySteps')).toBe('rewardDelaySteps');
    expect(lockGroupOf('liveAcknowledged')).toBe('actionMode');
    expect(lockGroupOf('objective')).toBeNull();
  });
});

describe('buildLivePatch', () => {
  const base = draftFromConfig(savedConfig(), INIT, { title: 'Trader' });

  it('sends nothing when nothing changed', () => {
    expect(buildLivePatch(base, { ...base, step: 3 })).toEqual({ request: {}, changed: [], refused: [] });
  });

  it('sends only the changed fields with their derived fields', () => {
    const draft = edited(base, (d) => {
      let next = patchLive(d, { objective: 'predict the next move, only when confident', maxPolicyVersions: 5 });
      next = patchLive(next, { rewardRules: [...next.live.rewardRules, { id: 'r3', sign: '-', description: 'acted on low confidence', weight: 0.5 }] });
      return { ...next, yolo: false, title: '  Careful   trader ' };
    });
    const { request, changed, refused } = buildLivePatch(base, draft);
    expect(refused).toEqual([]);
    // Turning YOLO off also turns autopilot off (SPEC-PHASE3 §13.1: autopilot never waits, which needs YOLO).
    expect(changed).toEqual(['Title', 'YOLO mode', 'Autopilot', 'Objective', 'Reward rules', 'Max policy versions']);
    expect(request.title).toBe('Careful trader');
    expect(request.config).toEqual({
      yolo: false,
      autopilot: false,
      goal: 'predict the next move, only when confident',
      successCriteria: expect.stringContaining('acted on low confidence'),
      maxIterations: 5,
      live: {
        objective: 'predict the next move, only when confident',
        rewardRules: expect.arrayContaining([expect.objectContaining({ id: 'r3', sign: '-' })]),
        maxPolicyVersions: 5,
      },
    });
    expect(Object.keys(request.config ?? {})).not.toContain('kind');
    expect(Object.keys(request.config ?? {})).not.toContain('workspace');
  });

  it('leaves out and reports changes that the run status does not allow', () => {
    const draft = edited(base, (d) => {
      let next = patchFeed(d, 'http', { url: 'https://api.example.com/v2/price' });
      next = patchLive(next, { intervalSeconds: 2, rewardMode: 'hybrid' });
      return { ...next, workspace: 'C:\\work\\other' };
    });
    const running = buildLivePatch(base, draft, liveEditLocks('running'));
    expect(running.request.config).toEqual({ live: { intervalSeconds: 2 } });
    expect(running.refused).toEqual(['Workspace', 'Data source', 'Reward mode']);
    expect(running.changed).toEqual(['Interval']);

    const paused = buildLivePatch(base, draft, liveEditLocks('paused'));
    expect(paused.request.config).toEqual({ live: { intervalSeconds: 2, rewardMode: 'hybrid' } });
    expect(paused.refused).toEqual(['Workspace', 'Data source']);

    const draftRun = buildLivePatch(base, draft, liveEditLocks('draft'));
    expect(draftRun.refused).toEqual([]);
    expect(draftRun.request.config?.workspace).toBe('C:\\work\\other');
    expect(draftRun.request.config?.live?.feed).toMatchObject({ kind: 'http', url: 'https://api.example.com/v2/price' });
  });

  it('never sends untouched values that are outside the wizard limits', () => {
    const odd = draftFromConfig(savedConfig({}, { learnEveryObservations: 5, shadowObservations: 3 }), INIT);
    const draft = patchLive(odd, { promoteMarginPct: 8 });
    expect(buildLivePatch(odd, draft).request).toEqual({ config: { live: { promoteMarginPct: 8 } } });
  });
});

describe('validateLiveEdit', () => {
  it('blocks saving only on problems of changed fields', () => {
    const base = draftFromConfig(savedConfig({}, { learnEveryObservations: 5 }), INIT);
    const untouched = validateLiveEdit(base, base);
    expect(untouched.all.map((i) => i.field)).toEqual(['learnEveryObservations']);
    expect(untouched.blocking).toEqual([]);

    const draft = patchLive(base, { learnEveryObservations: 10, objective: '' });
    expect(validateLiveEdit(draft, base).blocking.map((i) => i.field)).toEqual(['objective', 'learnEveryObservations']);
  });

  it('ignores problems of locked settings', () => {
    const base = draftFromConfig(savedConfig({ workspace: '' }), { ...INIT, builderModel: 'qwen3.6:latest' });
    const broken = patchFeed(base, 'http', { url: 'not a url' });
    expect(validateLiveEdit(broken, base, [], liveEditLocks('draft')).blocking.map((i) => i.field)).toEqual(['feed.url']);
    const paused = validateLiveEdit(broken, base, [], liveEditLocks('paused'));
    expect(paused.all).toEqual([]);
    expect(paused.blocking).toEqual([]);
  });

  it('requires a new confirmation when switching an edited run to live actions', () => {
    const base = draftFromConfig(savedConfig({ builderModel: 'qwen3.6:latest' }), INIT);
    const live = patchLive(base, { actionMode: 'live' });
    expect(validateLiveEdit(live, base).blocking.map((i) => i.field)).toEqual(['liveAcknowledged']);
    expect(validateLiveEdit({ ...live, liveAcknowledged: true }, base).blocking).toEqual([]);
  });
});

describe('mission, round and paper budget fields (HOT)', () => {
  const base = draftFromConfig(savedConfig(), INIT, { title: 'Trader' });

  it('round-trips through the wizard draft with defaults for configs saved before the fields existed', () => {
    const cfg = savedConfig({}, { mission: 'Only trade 5-minute BTC markets.', episodeSeconds: 300, maxEntriesPerEpisode: 2, resetBudgetOnNewChampion: false, budgetCash: 1000 });
    const draft = draftFromConfig(cfg, INIT);
    expect(draft.live).toMatchObject({ mission: 'Only trade 5-minute BTC markets.', episodeSeconds: 300, maxEntriesPerEpisode: 2, resetBudgetOnNewChampion: false, budgetCash: 1000 });
    expect(buildLiveReinforceConfig(draft)).toEqual(cfg);

    const old = savedConfig();
    for (const key of ['mission', 'episodeSeconds', 'maxEntriesPerEpisode', 'resetBudgetOnNewChampion', 'budgetCash'] as const) delete (old.live as Partial<LiveConfig>)[key];
    expect(buildLiveReinforceConfig(draftFromConfig(old, INIT)).live).toMatchObject({
      mission: null,
      episodeSeconds: null,
      maxEntriesPerEpisode: null,
      resetBudgetOnNewChampion: true,
      budgetCash: null,
    });
  });

  it('sends only the changed fields — also while running — and clears them with null', () => {
    const draft = patchLive(base, { mission: '  Never hold more than one position.  ', budgetCash: 750, resetBudgetOnNewChampion: false, episodeSeconds: 300, maxEntriesPerEpisode: 3 });
    const running = buildLivePatch(base, draft, liveEditLocks('running'));
    expect(running.refused).toEqual([]);
    expect(running.changed).toEqual(['Mission', 'Round length (s)', 'Max entries per round', 'Reset the paper budget when a new version takes over', 'Reset budget to ($)']);
    expect(running.request.config).toEqual({
      live: { mission: 'Never hold more than one position.', episodeSeconds: 300, maxEntriesPerEpisode: 3, resetBudgetOnNewChampion: false, budgetCash: 750 },
    });

    const saved = draftFromConfig(buildLiveReinforceConfig(draft), INIT);
    const cleared = patchLive(saved, { budgetCash: null, mission: '' });
    expect(buildLivePatch(saved, cleared).request.config).toEqual({ live: { mission: null, budgetCash: null } });
  });

  it('validates the values and labels them for the run chat', () => {
    const bad = patchLive(base, { budgetCash: -5, maxEntriesPerEpisode: 1.5, episodeSeconds: 0, mission: 'x'.repeat(4001) });
    expect(validateLiveEdit(bad, base).blocking.map((i) => i.field)).toEqual(['mission', 'episodeSeconds', 'maxEntriesPerEpisode', 'budgetCash']);
    expect(validateLiveEdit(patchLive(base, { budgetCash: 1000.5, maxEntriesPerEpisode: 2, episodeSeconds: 900 }), base).blocking).toEqual([]);
    expect(fieldLabel('live.budgetCash')).toBe('Reset budget to ($)');
    expect(fieldLabel('live.mission')).toBe('Mission');
    expect(formatFieldValue('live.budgetCash', null)).toBe('environment default');
    expect(formatFieldValue('live.budgetCash', 1000)).toBe('$1000');
    for (const key of ['mission', 'episodeSeconds', 'maxEntriesPerEpisode', 'resetBudgetOnNewChampion', 'budgetCash']) {
      expect(isHotField(`live.${key}`)).toBe(true);
      expect(fieldAvailability('running', `live.${key}`).disabled).toBe(false);
    }
  });
});
