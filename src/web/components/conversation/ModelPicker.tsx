import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { Brain, Check, ChevronDown, Cloud, Eye, RefreshCw, Search, TriangleAlert, Wrench } from 'lucide-react';
import type { Mode, ModelInfo } from '../../../shared/protocol';
import { Popover } from '../common/Popover';
import { selectCurrentSettings, useApp } from '../../state/store';
import { formatBytes } from '../../lib/format';
import { filterModels, formatContextSize, groupModels, shortModelName } from './composerLogic';
import { afterPaint, useMenuNavigation, useOpenState, useScrollActiveIntoView } from './useMenuNavigation';

export interface ModelPickerProps {
  mode: Mode;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
}

export function CapabilityBadges({ model, compact = false }: { model: ModelInfo; compact?: boolean }) {
  const c = model.capabilities;
  return (
    <span className="lc-cap-badges">
      {c.tools && (
        <span className="lc-cap-badge" data-cap="tools" title="Native tool calling">
          <Wrench size={11} aria-hidden />
          {!compact && 'tools'}
        </span>
      )}
      {c.thinking && (
        <span className="lc-cap-badge" data-cap="thinking" title="Thinking / reasoning">
          <Brain size={11} aria-hidden />
          {!compact && 'thinking'}
        </span>
      )}
      {c.vision && (
        <span className="lc-cap-badge" data-cap="vision" title="Vision (image input)">
          <Eye size={11} aria-hidden />
          {!compact && 'vision'}
        </span>
      )}
      {model.isCloud && (
        <span
          className="lc-cap-badge"
          data-cap="cloud"
          title={model.name.startsWith('@') ? `Runs at ${model.family} with your API key: messages leave this PC and are billed by ${model.family}` : 'Runs remotely via ollama.com'}
        >
          <Cloud size={11} aria-hidden />
          {!compact && 'cloud'}
        </span>
      )}
    </span>
  );
}

function modelMeta(m: ModelInfo): string {
  const parts: string[] = [];
  if (m.parameterSize) parts.push(m.parameterSize);
  if (m.name.startsWith('@')) parts.push(`${m.family} · your API key`);
  else if (m.isCloud) parts.push('cloud');
  else if (m.sizeBytes > 0) parts.push(formatBytes(m.sizeBytes));
  if (m.contextLength) parts.push(`${formatContextSize(m.contextLength)} ctx`);
  if (m.quantization && !m.isCloud) parts.push(m.quantization);
  return parts.join(' · ');
}

export function ModelPicker({ mode, open: openProp, onOpenChange }: ModelPickerProps) {
  const [open, setOpen] = useOpenState(openProp, onOpenChange);
  const currentName = useApp((s) => selectCurrentSettings(s).model);
  const models = useApp((s) => s.models);
  const ollama = useApp((s) => s.ollama);
  const refreshModels = useApp((s) => s.refreshModels);
  const updateSessionSettings = useApp((s) => s.updateSessionSettings);

  const anchorRef = useRef<HTMLButtonElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState('');
  const [refreshing, setRefreshing] = useState(false);

  const current = useMemo(() => models.find((m) => m.name === currentName), [models, currentName]);
  const filtered = useMemo(() => filterModels(models, query), [models, query]);
  const groups = useMemo(() => groupModels(filtered, mode), [filtered, mode]);
  const flat = useMemo(() => groups.flatMap((g) => g.models), [groups]);

  const choose = useCallback(
    (m: ModelInfo) => {
      setOpen(false);
      if (m.name !== currentName) void updateSessionSettings({ model: m.name });
    },
    [currentName, setOpen, updateSessionSettings],
  );

  const nav = useMenuNavigation({
    count: flat.length,
    onSelect: (i) => {
      const m = flat[i];
      if (m) choose(m);
    },
    tabSelects: false,
  });
  const { setActive } = nav;
  useScrollActiveIntoView(listRef, nav.active, open);

  useEffect(() => {
    if (!open) return;
    setQuery('');
    return afterPaint(() => searchRef.current?.focus({ preventScroll: true }));
  }, [open]);

  // When opening or filtering, highlight the current model (or the first match).
  useEffect(() => {
    if (!open) return;
    const idx = flat.findIndex((m) => m.name === currentName);
    setActive(idx >= 0 && !query ? idx : 0);
  }, [open, flat, currentName, query, setActive]);

  const refresh = async () => {
    if (refreshing) return;
    setRefreshing(true);
    try {
      await refreshModels();
    } finally {
      setRefreshing(false);
    }
  };

  const close = useCallback(() => setOpen(false), [setOpen]);

  const onSearchKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    nav.handleKey(e);
  };

  const notInstalled = !!currentName && models.length > 0 && !current;
  const triggerText = currentName ? shortModelName(currentName) : 'Choose model';
  const triggerTitle = !currentName
    ? 'Choose a model'
    : notInstalled
      ? `${currentName} isn't installed in Ollama`
      : `Model: ${currentName}${current ? ` (${modelMeta(current)})` : ''}`;

  let index = -1;
  return (
    <>
      <button
        ref={anchorRef}
        type="button"
        className="lc-composer-pill lc-model-pill"
        data-open={open || undefined}
        data-missing={!currentName || notInstalled || undefined}
        onClick={() => setOpen(!open)}
        title={triggerTitle}
        aria-label={triggerTitle}
        aria-haspopup="listbox"
        aria-expanded={open}
      >
        {notInstalled && <TriangleAlert size={13} aria-hidden />}
        <span className="lc-composer-pill-text">{triggerText}</span>
        <ChevronDown size={12} className="lc-composer-pill-caret" aria-hidden />
      </button>
      <Popover open={open} onClose={close} anchorRef={anchorRef} placement="top-end" className="lc-picker lc-model-menu">
        <div className="lc-picker-search">
          <Search size={14} aria-hidden className="lc-picker-search-icon" />
          <input
            ref={searchRef}
            className="lc-picker-search-input"
            value={query}
            placeholder="Search models"
            aria-label="Search models"
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={onSearchKeyDown}
            spellCheck={false}
          />
          <button
            type="button"
            className="lc-icon-btn lc-picker-refresh"
            onClick={() => void refresh()}
            title="Refresh model list"
            aria-label="Refresh model list"
            disabled={refreshing}
          >
            <RefreshCw size={14} className={refreshing ? 'lc-e2-spin' : undefined} aria-hidden />
          </button>
        </div>
        <div ref={listRef} className="lc-picker-list lc-model-list" role="listbox" aria-label="Models">
          {models.length === 0 && (
            <div className="lc-picker-empty">
              {ollama && !ollama.ok
                ? `Can't reach Ollama${ollama.url ? ` at ${ollama.url}` : ''}. Start Ollama, then refresh.`
                : 'No models found. Pull one with `ollama pull qwen3`, then refresh.'}
            </div>
          )}
          {models.length > 0 && flat.length === 0 && <div className="lc-picker-empty">No models match “{query}”.</div>}
          {groups.map((g) => (
            <div key={g.key} role="group" aria-label={g.label ?? 'Models'}>
              {g.label && (
                <div className="lc-menu-label lc-model-group-label" data-group={g.key}>
                  {g.label}
                </div>
              )}
              {g.models.map((m) => {
                index++;
                const i = index;
                const selected = m.name === currentName;
                return (
                  <button
                    key={m.name}
                    type="button"
                    role="option"
                    aria-selected={selected}
                    className="lc-menu-item lc-model-item"
                    data-active={nav.active === i}
                    onMouseEnter={() => setActive(i)}
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => choose(m)}
                    title={m.name}
                    tabIndex={-1}
                  >
                    <span className="lc-picker-item-main">
                      <span className="lc-picker-item-title lc-model-name">{m.name}</span>
                      <span className="lc-picker-item-desc">{modelMeta(m)}</span>
                    </span>
                    <CapabilityBadges model={m} compact />
                    <span className="lc-picker-item-trail">{selected && <Check size={15} aria-hidden />}</span>
                  </button>
                );
              })}
            </div>
          ))}
        </div>
        {notInstalled && (
          <div className="lc-picker-footer lc-picker-footer-warn">
            <TriangleAlert size={13} aria-hidden /> {currentName} isn't installed — pick another model.
          </div>
        )}
      </Popover>
    </>
  );
}
