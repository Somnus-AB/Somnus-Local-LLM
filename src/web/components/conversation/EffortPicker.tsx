import { useCallback, useEffect, useMemo, useRef, type KeyboardEvent } from 'react';
import { Brain, Check, ChevronDown, Gauge } from 'lucide-react';
import type { Effort } from '../../../shared/protocol';
import { Popover } from '../common/Popover';
import { selectCurrentSettings, selectModel, useApp } from '../../state/store';
import {
  EFFORT_OPTIONS,
  TEMPERATURE_OPTIONS,
  contextWindowChoices,
  effortLabel,
  formatContextSize,
  shortModelName,
} from './composerLogic';
import { afterPaint, useMenuNavigation, useOpenState, useScrollActiveIntoView } from './useMenuNavigation';

export interface EffortPickerProps {
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
}

export function EffortPicker({ open: openProp, onOpenChange }: EffortPickerProps) {
  const [open, setOpen] = useOpenState(openProp, onOpenChange);
  const settings = useApp(selectCurrentSettings);
  const model = useApp((s) => selectModel(s, settings.model));
  const updateSessionSettings = useApp((s) => s.updateSessionSettings);
  const anchorRef = useRef<HTMLButtonElement>(null);
  const listRef = useRef<HTMLDivElement>(null);

  const supported = model?.supportedEfforts ?? [];
  const canThink = !!model?.capabilities.thinking && supported.length > 0;
  const cannotDisable = canThink && !supported.includes('off');
  const modelLabel = model ? shortModelName(model.name) : settings.model ? shortModelName(settings.model) : 'This model';

  const isDisabled = useCallback(
    (i: number) => !canThink || !supported.includes(EFFORT_OPTIONS[i].value),
    [canThink, supported],
  );

  const chooseEffort = useCallback(
    (effort: Effort) => {
      setOpen(false);
      if (effort !== settings.effort) void updateSessionSettings({ effort });
    },
    [setOpen, settings.effort, updateSessionSettings],
  );

  const nav = useMenuNavigation({
    count: EFFORT_OPTIONS.length,
    isDisabled,
    onSelect: (i) => chooseEffort(EFFORT_OPTIONS[i].value),
  });
  const { setActive } = nav;
  useScrollActiveIntoView(listRef, nav.active, open);

  useEffect(() => {
    if (!open) return;
    const idx = EFFORT_OPTIONS.findIndex((o) => o.value === settings.effort);
    setActive(idx >= 0 ? idx : 0);
    return afterPaint(() => listRef.current?.focus({ preventScroll: true }));
    // Only when the menu opens: highlight the current effort.
  }, [open]);

  const ctxChoices = useMemo(
    () => contextWindowChoices(model?.contextLength ?? null, settings.contextWindow),
    [model?.contextLength, settings.contextWindow],
  );

  const close = useCallback(() => setOpen(false), [setOpen]);

  // Effective effort shown on the trigger: gpt-oss treats "off" as "low".
  const shownEffort: Effort = canThink && !supported.includes(settings.effort) ? supported[0] : settings.effort;
  const ctxLabel = formatContextSize(settings.contextWindow);
  const triggerLabel = canThink ? effortLabel(shownEffort) : ctxLabel;
  const triggerTitle = canThink
    ? `Thinking effort: ${effortLabel(shownEffort)} · Context window ${ctxLabel}${
        settings.temperature != null ? ` · Temperature ${settings.temperature}` : ''
      }`
    : `${model ? `${modelLabel} doesn't support thinking` : 'Model details unavailable'} · Context window ${ctxLabel}`;

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    nav.handleKey(e);
  };

  return (
    <>
      <button
        ref={anchorRef}
        type="button"
        className="lc-composer-pill lc-effort-pill"
        data-open={open || undefined}
        data-thinking={canThink || undefined}
        onClick={() => setOpen(!open)}
        title={triggerTitle}
        aria-label={triggerTitle}
        aria-haspopup="menu"
        aria-expanded={open}
      >
        {canThink ? <Brain size={14} aria-hidden /> : <Gauge size={14} aria-hidden />}
        <span className="lc-composer-pill-text">{triggerLabel}</span>
        <ChevronDown size={12} className="lc-composer-pill-caret" aria-hidden />
      </button>
      <Popover open={open} onClose={close} anchorRef={anchorRef} placement="top-end" className="lc-picker lc-effort-menu">
        <div className="lc-menu-label">Thinking effort</div>
        {!model && <div className="lc-picker-note">Model details unavailable — effort may not apply.</div>}
        {model && !canThink && (
          <div className="lc-picker-note">{modelLabel} doesn't support thinking.</div>
        )}
        {cannotDisable && (
          <div className="lc-picker-note">Thinking can't be fully disabled for {modelLabel}.</div>
        )}
        <div ref={listRef} role="menu" tabIndex={-1} className="lc-picker-list" onKeyDown={onKeyDown}>
          {EFFORT_OPTIONS.map((o, i) => {
            const disabled = isDisabled(i);
            const checked = canThink && o.value === shownEffort;
            return (
              <button
                key={o.value}
                type="button"
                role="menuitemradio"
                aria-checked={checked}
                aria-disabled={disabled || undefined}
                className="lc-menu-item lc-effort-item"
                data-active={!disabled && nav.active === i}
                title={
                  disabled
                    ? canThink
                      ? `${modelLabel} can't turn thinking off`
                      : `${modelLabel} doesn't support thinking`
                    : `${o.label} — ${o.description}`
                }
                onMouseEnter={() => !disabled && setActive(i)}
                onClick={() => !disabled && chooseEffort(o.value)}
                tabIndex={-1}
              >
                <span className="lc-picker-item-main">
                  <span className="lc-picker-item-title">{o.label}</span>
                  <span className="lc-picker-item-desc">{o.description}</span>
                </span>
                <span className="lc-picker-item-trail">{checked && <Check size={15} aria-hidden />}</span>
              </button>
            );
          })}
        </div>

        <div className="lc-menu-sep" />
        <div className="lc-menu-label lc-picker-label-row">
          <span>Context window</span>
          {model?.contextLength ? (
            <span className="lc-picker-label-meta">max {formatContextSize(model.contextLength)}</span>
          ) : null}
        </div>
        <div className="lc-chip-group" role="radiogroup" aria-label="Context window">
          {ctxChoices.map((c) => (
            <button
              key={c.value}
              type="button"
              role="radio"
              aria-checked={c.value === settings.contextWindow}
              className="lc-chip-option"
              data-selected={c.value === settings.contextWindow || undefined}
              disabled={c.disabled}
              title={
                c.disabled
                  ? `${modelLabel} supports up to ${formatContextSize(model?.contextLength ?? 0)} tokens`
                  : `${c.value.toLocaleString()} tokens — larger windows use more memory`
              }
              onClick={() => {
                if (c.value !== settings.contextWindow) void updateSessionSettings({ contextWindow: c.value });
              }}
            >
              {c.label}
            </button>
          ))}
        </div>

        <div className="lc-menu-sep" />
        <div className="lc-menu-label">Temperature</div>
        <div className="lc-chip-group" role="radiogroup" aria-label="Temperature">
          {TEMPERATURE_OPTIONS.map((t) => {
            const selected = t.value === settings.temperature;
            return (
              <button
                key={t.label}
                type="button"
                role="radio"
                aria-checked={selected}
                className="lc-chip-option"
                data-selected={selected || undefined}
                title={
                  t.value == null
                    ? "Use the model's default temperature"
                    : t.value <= 0.3
                      ? 'Focused and deterministic'
                      : t.value >= 1
                        ? 'More varied and creative'
                        : 'Balanced'
                }
                onClick={() => {
                  if (!selected) void updateSessionSettings({ temperature: t.value });
                }}
              >
                {t.label}
              </button>
            );
          })}
        </div>
      </Popover>
    </>
  );
}
