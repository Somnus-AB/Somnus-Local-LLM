import { describe, expect, it } from 'vitest';
import type { ModelInfo, Session } from '../../src/shared/protocol';
import {
  MAX_IMAGES,
  MAX_IMAGE_BYTES,
  applyMention,
  checkImageAddition,
  computeContextUsage,
  contextWindowChoices,
  draftKeyFor,
  filterModels,
  filterSlashCommands,
  findModelByQuery,
  formatContextSize,
  formatMention,
  getMentionAtCaret,
  getSlashQuery,
  groupModels,
  nextPermissionMode,
  parseEffortArg,
  parsePermissionModeArg,
  parseSlashCommand,
  shortModelName,
  splitInlineCode,
  stripDataUrl,
} from '../../src/web/components/conversation/composerLogic';

function model(name: string, caps: Partial<ModelInfo['capabilities']> = {}, extra: Partial<ModelInfo> = {}): ModelInfo {
  return {
    name,
    family: extra.family ?? 'qwen3',
    parameterSize: extra.parameterSize ?? '8B',
    quantization: 'Q4_K_M',
    sizeBytes: 1,
    contextLength: extra.contextLength ?? null,
    capabilities: { completion: true, tools: false, thinking: false, vision: false, ...caps },
    isCloud: false,
    modifiedAt: '',
    supportedEfforts: [],
    ...extra,
  };
}

describe('images', () => {
  it('strips data URL prefixes', () => {
    expect(stripDataUrl('data:image/png;base64,iVBORw0KGgo=')).toEqual({ mimeType: 'image/png', base64: 'iVBORw0KGgo=' });
    expect(stripDataUrl('data:image/jpeg;name=a.jpg;base64,/9j/4AAQ')).toEqual({ mimeType: 'image/jpeg', base64: '/9j/4AAQ' });
    expect(stripDataUrl('iVBORw0KGgo=')).toEqual({ mimeType: null, base64: 'iVBORw0KGgo=' });
  });

  it('enforces type, size and count limits', () => {
    const files = [
      { name: 'a.png', size: 100, type: 'image/png' },
      { name: 'notes.txt', size: 10, type: 'text/plain' },
      { name: 'huge.jpg', size: MAX_IMAGE_BYTES + 1, type: 'image/jpeg' },
      { name: 'b.png', size: 100, type: 'image/png' },
      { name: 'c.png', size: 100, type: 'image/png' },
    ];
    const r = checkImageAddition(MAX_IMAGES - 2, files);
    expect(r.accepted.map((f) => f.name)).toEqual(['a.png', 'b.png']);
    expect(r.errors.some((e) => e.includes('notes.txt'))).toBe(true);
    expect(r.errors.some((e) => e.includes('huge.jpg') && e.includes('10 MB'))).toBe(true);
    expect(r.errors.some((e) => e.includes('up to 5') && e.includes('1 not added'))).toBe(true);
  });

  it('accepts exactly 10 MB', () => {
    const r = checkImageAddition(0, [{ name: 'x.png', size: MAX_IMAGE_BYTES, type: 'image/png' }]);
    expect(r.accepted).toHaveLength(1);
    expect(r.errors).toEqual([]);
  });
});

describe('slash commands', () => {
  it('detects a partial command only when the whole draft is the command', () => {
    expect(getSlashQuery('/')).toBe('');
    expect(getSlashQuery('/Com')).toBe('com');
    expect(getSlashQuery('/compact now')).toBeNull();
    expect(getSlashQuery('hello /clear')).toBeNull();
    expect(getSlashQuery('/src/app.ts')).toBeNull();
  });

  it('filters by mode and ranks prefix matches first', () => {
    const chat = filterSlashCommands('', 'chat').map((c) => c.name);
    expect(chat).not.toContain('init');
    expect(chat).not.toContain('mode');
    const code = filterSlashCommands('', 'code').map((c) => c.name);
    expect(code).toContain('init');
    expect(code).toContain('mode');
    expect(filterSlashCommands('c', 'code').map((c) => c.name).slice(0, 2)).toEqual(['clear', 'compact']);
    expect(filterSlashCommands('ode', 'code')[0].name).toBe('model');
    expect(filterSlashCommands('agents', 'code').map((c) => c.name)).toEqual(['init']);
    // description matches are word-start only: "he" must not match "the"
    expect(filterSlashCommands('he', 'code').map((c) => c.name)).toEqual(['help']);
    expect(filterSlashCommands('summ', 'chat').map((c) => c.name)).toEqual(['compact']);
  });

  it('parses known commands with arguments', () => {
    expect(parseSlashCommand('/model qwen3', 'chat')).toEqual({ name: 'model', args: 'qwen3' });
    expect(parseSlashCommand('  /CLEAR  ', 'code')).toEqual({ name: 'clear', args: '' });
    expect(parseSlashCommand('/init', 'chat')).toBeNull();
    expect(parseSlashCommand('/unknown thing', 'code')).toBeNull();
    expect(parseSlashCommand('/usr/bin/env is where?', 'code')).toBeNull();
  });

  it('parses effort and permission mode arguments', () => {
    expect(parseEffortArg('High')).toBe('high');
    expect(parseEffortArg('off')).toBe('off');
    expect(parseEffortArg('extreme')).toBeNull();
    expect(parsePermissionModeArg('accept-edits')).toBe('acceptEdits');
    expect(parsePermissionModeArg('acceptEdits')).toBe('acceptEdits');
    expect(parsePermissionModeArg('plan')).toBe('plan');
    expect(parsePermissionModeArg('bypass')).toBe('bypass');
    expect(parsePermissionModeArg('ask')).toBe('default');
    expect(parsePermissionModeArg('nope')).toBeNull();
  });
});

describe('mentions', () => {
  it('finds the token under the caret', () => {
    expect(getMentionAtCaret('@', 1)).toEqual({ start: 0, end: 1, query: '' });
    expect(getMentionAtCaret('look at @src/ap', 15)).toEqual({ start: 8, end: 15, query: 'src/ap' });
    expect(getMentionAtCaret('email me@example.com', 20)).toBeNull();
    expect(getMentionAtCaret('@src done', 9)).toBeNull();
    // caret in the middle of a token: the whole token is replaced
    expect(getMentionAtCaret('fix @src/app.ts now', 8)).toEqual({ start: 4, end: 15, query: 'src/app.ts' });
  });

  it('quotes paths with spaces', () => {
    expect(formatMention('src/app.ts')).toBe('@src/app.ts');
    expect(formatMention('docs/my notes.md')).toBe('@"docs/my notes.md"');
  });

  it('inserts files with a trailing space and directories for drill-down', () => {
    const text = 'read @sr please';
    const match = getMentionAtCaret(text, 8)!;
    const file = applyMention(text, match, 'src/app.ts', false);
    expect(file.text).toBe('read @src/app.ts please');
    expect(file.caret).toBe('read @src/app.ts '.length);
    expect(file.keepOpen).toBe(false);

    const dir = applyMention('@sr', getMentionAtCaret('@sr', 3)!, 'src', true);
    expect(dir).toEqual({ text: '@src/', caret: 5, keepOpen: true });

    const spaced = applyMention('@my', getMentionAtCaret('@my', 3)!, 'my dir', true);
    expect(spaced.text).toBe('@"my dir" ');
    expect(spaced.keepOpen).toBe(false);

    const win = applyMention('@x', getMentionAtCaret('@x', 2)!, 'src\\x.ts', false);
    expect(win.text).toBe('@src/x.ts ');
  });
});

describe('permission modes', () => {
  it('cycles default → acceptEdits → plan → default and leaves bypass to explicit choice', () => {
    expect(nextPermissionMode('default')).toBe('acceptEdits');
    expect(nextPermissionMode('acceptEdits')).toBe('plan');
    expect(nextPermissionMode('plan')).toBe('default');
    expect(nextPermissionMode('bypass')).toBe('default');
  });
});

describe('context window', () => {
  it('formats sizes', () => {
    expect(formatContextSize(32768)).toBe('32k');
    expect(formatContextSize(262144)).toBe('256k');
    expect(formatContextSize(40960)).toBe('40k');
    expect(formatContextSize(5000)).toBe('4.9k');
    expect(formatContextSize(512)).toBe('512');
  });

  it('disables sizes above the model max and offers the max itself', () => {
    const choices = contextWindowChoices(40960, 32768);
    expect(choices.find((c) => c.value === 32768)?.disabled).toBe(false);
    expect(choices.find((c) => c.value === 65536)?.disabled).toBe(true);
    expect(choices.find((c) => c.value === 40960)).toEqual({ value: 40960, label: 'Max 40k', disabled: false });
    expect(choices.map((c) => c.value)).toEqual([...choices.map((c) => c.value)].sort((a, b) => a - b));
  });

  it('keeps a custom current value visible and enables everything for unknown max', () => {
    const choices = contextWindowChoices(null, 20000);
    expect(choices.every((c) => !c.disabled)).toBe(true);
    expect(choices.some((c) => c.value === 20000)).toBe(true);
  });

  it('computes usage from lastUsage or an estimate', () => {
    const base: Session = {
      id: 's',
      mode: 'code',
      title: 't',
      createdAt: 0,
      updatedAt: 0,
      workspace: null,
      settings: { model: 'm', effort: 'off', contextWindow: 1000, temperature: null, permissionMode: 'default' },
      messages: [{ id: 'u', role: 'user', content: 'x'.repeat(700), createdAt: 0 }],
      todos: [],
      allowRules: [],
      lastUsage: null,
    };
    expect(computeContextUsage(base, 1000)).toEqual({ used: 200, window: 1000, ratio: 0.2, estimated: true });
    const withUsage = {
      ...base,
      lastUsage: { promptTokens: 400, completionTokens: 100, contextWindow: 1000, tokensPerSecond: 10 },
    };
    expect(computeContextUsage(withUsage, 2000)).toEqual({ used: 500, window: 2000, ratio: 0.25, estimated: false });
    expect(computeContextUsage(null, 2000).used).toBe(0);
  });
});

describe('models', () => {
  const models = [
    model('qwen3.6:latest', { tools: true, thinking: true, vision: true }, { parameterSize: '36B' }),
    model('deepseek-r1:8b', { thinking: true }),
    model('nomic-embed-text:latest', { completion: false }),
    model('gpt-oss:latest', { tools: true, thinking: true }, { family: 'gptoss' }),
  ];

  it('hides embedding-only models and searches name/family/params', () => {
    expect(filterModels(models, '').map((m) => m.name)).not.toContain('nomic-embed-text:latest');
    expect(filterModels(models, 'gptoss').map((m) => m.name)).toEqual(['gpt-oss:latest']);
    expect(filterModels(models, '36b').map((m) => m.name)).toEqual(['qwen3.6:latest']);
  });

  it('finds models by loose query', () => {
    expect(findModelByQuery(models, 'qwen3.6')?.name).toBe('qwen3.6:latest');
    expect(findModelByQuery(models, 'deepseek')?.name).toBe('deepseek-r1:8b');
    expect(findModelByQuery(models, 'oss')?.name).toBe('gpt-oss:latest');
    expect(findModelByQuery(models, 'nomic')).toBeUndefined();
  });

  it('groups by native tool support in code mode', () => {
    const selectable = filterModels(models, '');
    const groups = groupModels(selectable, 'code');
    expect(groups.map((g) => g.key)).toEqual(['tools', 'no-tools']);
    expect(groups[1].models.map((m) => m.name)).toEqual(['deepseek-r1:8b']);
    expect(groupModels(selectable, 'chat')).toHaveLength(1);
    expect(groupModels([], 'code')).toEqual([]);
  });

  it('shortens :latest', () => {
    expect(shortModelName('qwen3.6:latest')).toBe('qwen3.6');
    expect(shortModelName('glm-5.2:cloud')).toBe('glm-5.2:cloud');
    expect(shortModelName('@foundry/gpt-5-deploy')).toBe('gpt-5-deploy');
  });
});

describe('misc', () => {
  it('splits inline code segments', () => {
    expect(splitInlineCode('Always allow `npm test` commands')).toEqual([
      { code: false, text: 'Always allow ' },
      { code: true, text: 'npm test' },
      { code: false, text: ' commands' },
    ]);
    expect(splitInlineCode('plain')).toEqual([{ code: false, text: 'plain' }]);
  });

  it('builds draft keys', () => {
    expect(draftKeyFor('abc', 'code')).toBe('session:abc');
    expect(draftKeyFor(null, 'chat')).toBe('new:chat');
  });
});
