import { describe, expect, it } from 'vitest';
import type { ReinforceConfig } from '../../src/shared/protocol';
import type { BaseFact, BaseProposal, LiveConfig } from '../../src/shared/reinforce';
import {
  fieldAvailability,
  fieldLabel,
  formatFieldValue,
  isHotField,
  normalizeEditedConfig,
} from '../../src/web/components/reinforce/chat/threadLogic';
import {
  APPROVE_WORDS_HINT,
  BASE_LIMITS,
  addBaseFact,
  baseChangeLog,
  baseLimitsLine,
  baseLockOn,
  canApproveProposal,
  decidedBaseProposals,
  editBaseFactText,
  factMark,
  formatRoundLength,
  hasBaseContent,
  newBaseFact,
  pendingBaseProposals,
  proposedValueView,
  removeBaseFact,
  sanitizeBaseFacts,
} from '../../src/web/components/reinforce/live/baseLogic';
import {
  LIVE_CONFIG_LABELS,
  buildLivePatch,
  buildLiveReinforceConfig,
  defaultLiveDraft,
  draftFromConfig,
  liveEditLocks,
  patchFeed,
  patchLive,
  selectFeedKind,
  validateLiveDraft,
} from '../../src/web/components/reinforce/live/liveLogic';

/** SPEC-PHASE3.md §19 — the base of a LIVE run in the web client: forms, round trips and the dashboard's Base card. */

const INIT = { workspace: '', builderModel: '', effort: 'medium' as const, contextWindow: 32768 };

const FACT: BaseFact = {
  id: 'round_length',
  text: 'One betting round lasts 300 s (5 minutes).',
  source: 'docs/PAPER_DESK_GUIDE.md',
  verified: true,
  evidencePath: 'config.roundSec',
  evidenceValue: 300,
};

function savedConfig(live: Partial<LiveConfig> = {}): ReinforceConfig {
  let d = defaultLiveDraft({ ...INIT, builderModel: 'qwen3.6:latest' });
  d = patchLive(d, { objective: 'trade the 5-minute BTC rounds', rewardRules: [{ id: 'r1', sign: '+', description: 'the trade made money', weight: 1 }] });
  d = selectFeedKind(d, 'http');
  d = patchFeed(d, 'http', { url: 'http://127.0.0.1:8787/api/state' });
  d = { ...d, workspace: 'C:\\work\\desk' };
  const cfg = buildLiveReinforceConfig(d);
  return { ...cfg, live: { ...(cfg.live as LiveConfig), ...live } };
}

const proposal = (over: Partial<BaseProposal> = {}): BaseProposal => ({
  id: 'bp_1',
  at: 1000,
  by: 'reward audit',
  field: 'episodeSeconds',
  summary: 'Round length: 300 s → 900 s',
  reason: 'config.roundSec = 900 in the observations.',
  proposed: 900,
  status: 'pending',
  decidedAt: null,
  ...over,
});

describe('base facts and lock in the wizard draft (HOT)', () => {
  it('defaults to no facts and a locked base, and round-trips saved values', () => {
    expect(buildLiveReinforceConfig(defaultLiveDraft(INIT)).live).toMatchObject({ baseFacts: null, baseLocked: true });
    const cfg = savedConfig({ baseFacts: [FACT], baseLocked: false });
    const draft = draftFromConfig(cfg, INIT);
    expect(draft.live).toMatchObject({ baseFacts: [FACT], baseLocked: false });
    expect(buildLiveReinforceConfig(draft)).toEqual(cfg);
    // configs saved before the fields existed
    const old = savedConfig();
    delete (old.live as Partial<LiveConfig>).baseFacts;
    delete (old.live as Partial<LiveConfig>).baseLocked;
    expect(buildLiveReinforceConfig(draftFromConfig(old, INIT)).live).toMatchObject({ baseFacts: null, baseLocked: true });
    // a stored empty list is "no facts" in the forms: untouched, nothing is sent
    const empty = draftFromConfig(savedConfig({ baseFacts: [] }), INIT);
    expect(buildLivePatch(empty, patchLive(empty, { intervalSeconds: 7 })).request).toEqual({ config: { live: { intervalSeconds: 7 } } });
  });

  it('sends only the changed base fields — also while running — with their labels', () => {
    const base = draftFromConfig(savedConfig({ baseFacts: [FACT] }), INIT, { title: 'Desk' });
    const draft = patchLive(base, {
      baseFacts: [...editBaseFactText([FACT], FACT.id, 'One betting round lasts 900 s.'), { id: 'fact_2', text: '   ', source: 'you', verified: false }],
      baseLocked: false,
    });
    const running = buildLivePatch(base, draft, liveEditLocks('running'));
    expect(running.refused).toEqual([]);
    expect(running.changed).toEqual(['Base facts', 'Base locked']);
    expect(running.request.config).toEqual({
      live: {
        baseFacts: [{ id: 'round_length', text: 'One betting round lasts 900 s.', source: 'you', verified: false, evidencePath: null, evidenceValue: null }],
        baseLocked: false,
      },
    });
    // removing every fact clears them
    expect(buildLivePatch(base, patchLive(base, { baseFacts: [] })).request.config).toEqual({ live: { baseFacts: null } });
    expect(LIVE_CONFIG_LABELS.baseFacts).toBe('Base facts');
  });

  it('checks the round fields in step 01 next to the mission', () => {
    const draft = patchLive(defaultLiveDraft(INIT), { episodeSeconds: 0, maxEntriesPerEpisode: 1.5 });
    const issues = validateLiveDraft(draft).filter((i) => i.field === 'episodeSeconds' || i.field === 'maxEntriesPerEpisode');
    expect(issues.map((i) => [i.step, i.field])).toEqual([
      [0, 'episodeSeconds'],
      [0, 'maxEntriesPerEpisode'],
    ]);
  });

  it('labels, formats and normalizes them in the run chat settings', () => {
    expect(fieldLabel('live.baseFacts')).toBe('Base facts');
    expect(fieldLabel('live.baseLocked')).toBe('Base locked');
    expect(formatFieldValue('live.baseFacts', null)).toBe('none');
    expect(formatFieldValue('live.baseFacts', [FACT, { ...FACT, id: 'b', text: 'At most one entry per round.' }])).toBe(
      '2 · One betting round lasts 300 s (5 minutes). · At most one entry per round.',
    );
    expect(formatFieldValue('live.baseLocked', true)).toBe('locked');
    expect(formatFieldValue('live.baseLocked', false)).toBe('unlocked');
    for (const key of ['live.baseFacts', 'live.baseLocked']) {
      expect(isHotField(key)).toBe(true);
      expect(fieldAvailability('running', key).disabled).toBe(false);
    }
    const cfg = savedConfig({ baseFacts: [FACT, { id: 'fact_2', text: '  ', source: 'you', verified: false }] });
    expect(normalizeEditedConfig(cfg).live?.baseFacts).toEqual([FACT]);
    expect(normalizeEditedConfig(savedConfig({ baseFacts: [{ id: 'x', text: '', source: 'you', verified: false }] })).live?.baseFacts).toBeNull();
  });
});

describe('editing base facts', () => {
  it('adds user facts with free ids up to the limit', () => {
    expect(newBaseFact([])).toEqual({ id: 'fact_1', text: '', source: 'you', verified: false });
    expect(newBaseFact([{ ...FACT, id: 'fact_2' }]).id).toBe('fact_3');
    const full = Array.from({ length: BASE_LIMITS.maxFacts }, (_, i) => ({ ...FACT, id: `f${i}` }));
    expect(addBaseFact(full)).toHaveLength(BASE_LIMITS.maxFacts);
    expect(addBaseFact([FACT]).map((f) => f.id)).toEqual(['round_length', 'fact_2']);
  });

  it('makes an edited fact the user own (unconfirmed, no evidence) and removes facts', () => {
    const edited = editBaseFactText([FACT], FACT.id, 'Rounds last 15 minutes.');
    expect(edited).toEqual([{ ...FACT, text: 'Rounds last 15 minutes.', source: 'you', verified: false, evidencePath: null, evidenceValue: null }]);
    expect(editBaseFactText([FACT], FACT.id, FACT.text)[0]).toBe(FACT);
    expect(removeBaseFact(edited, FACT.id)).toEqual([]);
  });

  it('sanitizes facts for saving (one line, ≤ 300 characters, unique ids, empty rows dropped)', () => {
    const out = sanitizeBaseFacts([
      { ...FACT, text: '  line one\n line two ' },
      { ...FACT, text: 'x'.repeat(400) },
      { id: '', text: 'no id', source: '', verified: false },
      { id: 'e', text: ' ', source: 'you', verified: false },
    ])!;
    expect(out.map((f) => [f.id, f.text.length > 40 ? `${f.text.length}` : f.text, f.source])).toEqual([
      ['round_length', 'line one line two', 'docs/PAPER_DESK_GUIDE.md'],
      ['round_length_2', '300', 'docs/PAPER_DESK_GUIDE.md'],
      ['fact_3', 'no id', 'you'],
    ]);
    expect(sanitizeBaseFacts(out)).toEqual(out);
    expect(sanitizeBaseFacts([])).toBeNull();
    expect(sanitizeBaseFacts(null)).toBeNull();
  });

  it('marks confirmed and unconfirmed facts', () => {
    expect(factMark(FACT)).toMatchObject({ symbol: '✓', label: 'confirmed', title: 'Confirmed in the docs or the data (config.roundSec = 300)' });
    expect(factMark({ verified: false })).toMatchObject({ symbol: '?', label: 'unconfirmed' });
  });
});

describe('the Base card', () => {
  it('shows the limits line and the lock state', () => {
    expect(baseLimitsLine({ episodeSeconds: 300, maxEntriesPerEpisode: 1 })).toBe('Round 300 s (5 min) · at most 1 entry per round');
    expect(baseLimitsLine({ episodeSeconds: null, maxEntriesPerEpisode: 3 })).toBe('at most 3 entries per round');
    expect(baseLimitsLine({ episodeSeconds: null, maxEntriesPerEpisode: null })).toBeNull();
    expect(formatRoundLength(90)).toBe('90 s');
    expect(formatRoundLength(7200)).toBe('7200 s (2 h)');
    expect(baseLockOn({ baseLocked: undefined })).toBe(true);
    expect(baseLockOn({ baseLocked: false })).toBe(false);
  });

  it('renders proposed values readably', () => {
    expect(
      proposedValueView('rewardRules', [
        { id: 'r1', sign: '+', description: 'the trade made money', weight: 2 },
        { id: 'r2', sign: '-', description: 'the trade lost money', weight: 1 },
      ]),
    ).toEqual({
      words: false,
      lines: [
        { sign: '+', text: 'the trade made money ×2' },
        { sign: '−', text: 'the trade lost money' },
      ],
    });
    expect(proposedValueView('baseFacts', [FACT, { text: '  ' }])).toEqual({ words: false, lines: [{ sign: null, text: FACT.text }] });
    expect(proposedValueView('episodeSeconds', 900).lines).toEqual([{ sign: null, text: '900 s (15 min)' }]);
    expect(proposedValueView('maxEntriesPerEpisode', 2).lines).toEqual([{ sign: null, text: '2 per round' }]);
    expect(proposedValueView('mission', ' Trade BTC. ').lines).toEqual([{ sign: null, text: 'Trade BTC.' }]);
    expect(proposedValueView('mission', null)).toEqual({ words: true, lines: [] });
    expect(proposedValueView('rewardRules', [])).toEqual({ words: true, lines: [] });
    expect(canApproveProposal(proposal())).toBe(true);
    expect(canApproveProposal(proposal({ proposed: null }))).toBe(false);
    expect(APPROVE_WORDS_HINT).toBe('A suggestion in words — edit the base in SETTINGS');
  });

  it('lists pending proposals, decided ones and the change log newest first', () => {
    const live = {
      baseProposals: [
        proposal({ id: 'a', at: 1 }),
        proposal({ id: 'b', at: 3, status: 'approved', decidedAt: 10 }),
        proposal({ id: 'c', at: 5 }),
        proposal({ id: 'd', at: 2, status: 'rejected', decidedAt: 20 }),
      ],
      baseLog: [
        { at: 1, field: 'mission' as const, by: 'you', summary: 'Mission: (none) → Trade BTC.' },
        { at: 9, field: 'episodeSeconds' as const, by: 'approved proposal from reward audit', summary: 'Round length: 300 s → 900 s' },
      ],
    };
    expect(pendingBaseProposals(live).map((p) => p.id)).toEqual(['c', 'a']);
    expect(decidedBaseProposals(live).map((p) => p.id)).toEqual(['d', 'b']);
    expect(baseChangeLog(live).map((c) => c.at)).toEqual([9, 1]);
    expect(pendingBaseProposals(null)).toEqual([]);

    const cfg = savedConfig().live!;
    expect(hasBaseContent(cfg, null)).toBe(false);
    expect(hasBaseContent({ ...cfg, mission: 'Trade BTC.' }, null)).toBe(true);
    expect(hasBaseContent({ ...cfg, episodeSeconds: 300 }, null)).toBe(true);
    expect(hasBaseContent(cfg, live)).toBe(true);
    expect(hasBaseContent(null, live)).toBe(false);
  });
});
