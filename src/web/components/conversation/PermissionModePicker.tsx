import { useCallback, useEffect, useRef, type ComponentType, type KeyboardEvent } from 'react';
import { Check, ChevronDown, FilePenLine, Hand, NotebookPen, ShieldAlert } from 'lucide-react';
import type { PermissionMode } from '../../../shared/protocol';
import { Popover } from '../common/Popover';
import { selectCurrentSettings, useApp } from '../../state/store';
import { PERMISSION_MODE_ORDER } from './composerLogic';
import { afterPaint, useMenuNavigation, useOpenState, useScrollActiveIntoView } from './useMenuNavigation';

type IconType = ComponentType<{ size?: number | string; className?: string; 'aria-hidden'?: boolean }>;

export const PERMISSION_MODE_META: Record<
  PermissionMode,
  { label: string; description: string; icon: IconType; tone: 'default' | 'edits' | 'plan' | 'bypass' }
> = {
  default: {
    label: 'Ask before edits',
    description: 'Reads freely; asks before editing files, running commands or reaching the network',
    icon: Hand,
    tone: 'default',
  },
  acceptEdits: {
    label: 'Accept edits',
    description: 'Auto-approves file edits inside the project; still asks before commands',
    icon: FilePenLine,
    tone: 'edits',
  },
  plan: {
    label: 'Plan mode',
    description: 'Read-only: investigates and proposes a plan without changing anything',
    icon: NotebookPen,
    tone: 'plan',
  },
  bypass: {
    label: 'Bypass permissions',
    description: 'Runs every edit and command without asking — use with care',
    icon: ShieldAlert,
    tone: 'bypass',
  },
};

export interface PermissionModePickerProps {
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
}

export function PermissionModePicker({ open: openProp, onOpenChange }: PermissionModePickerProps) {
  const [open, setOpen] = useOpenState(openProp, onOpenChange);
  const mode = useApp((s) => selectCurrentSettings(s).permissionMode);
  const updateSessionSettings = useApp((s) => s.updateSessionSettings);
  const anchorRef = useRef<HTMLButtonElement>(null);
  const listRef = useRef<HTMLDivElement>(null);

  const choose = useCallback(
    (next: PermissionMode) => {
      setOpen(false);
      if (next !== mode) void updateSessionSettings({ permissionMode: next });
    },
    [mode, setOpen, updateSessionSettings],
  );

  const nav = useMenuNavigation({
    count: PERMISSION_MODE_ORDER.length,
    onSelect: (i) => choose(PERMISSION_MODE_ORDER[i]),
  });
  const { setActive } = nav;
  useScrollActiveIntoView(listRef, nav.active, open);

  useEffect(() => {
    if (!open) return;
    setActive(Math.max(0, PERMISSION_MODE_ORDER.indexOf(mode)));
    return afterPaint(() => listRef.current?.focus({ preventScroll: true }));
    // Only when the menu opens: highlight the current mode.
  }, [open]);

  const close = useCallback(() => setOpen(false), [setOpen]);
  const meta = PERMISSION_MODE_META[mode] ?? PERMISSION_MODE_META.default;
  const Icon = meta.icon;

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (nav.handleKey(e)) return;
    const digit = Number(e.key);
    if (Number.isInteger(digit) && digit >= 1 && digit <= PERMISSION_MODE_ORDER.length) {
      e.preventDefault();
      choose(PERMISSION_MODE_ORDER[digit - 1]);
    }
  };

  return (
    <>
      <button
        ref={anchorRef}
        type="button"
        className="lc-composer-pill lc-mode-pill"
        data-tone={meta.tone}
        data-open={open || undefined}
        onClick={() => setOpen(!open)}
        title={`${meta.label} — ${meta.description} (Shift+Tab to switch)`}
        aria-label={`Permission mode: ${meta.label}`}
        aria-haspopup="menu"
        aria-expanded={open}
      >
        <Icon size={14} aria-hidden />
        <span className="lc-composer-pill-text">{meta.label}</span>
        <ChevronDown size={12} className="lc-composer-pill-caret" aria-hidden />
      </button>
      <Popover open={open} onClose={close} anchorRef={anchorRef} placement="top-start" className="lc-picker lc-mode-menu">
        <div className="lc-menu-label">Permission mode</div>
        <div ref={listRef} role="menu" tabIndex={-1} className="lc-picker-list" onKeyDown={onKeyDown}>
          {PERMISSION_MODE_ORDER.map((m, i) => {
            const item = PERMISSION_MODE_META[m];
            const ItemIcon = item.icon;
            return (
              <button
                key={m}
                type="button"
                role="menuitemradio"
                aria-checked={m === mode}
                className="lc-menu-item lc-mode-item"
                data-tone={item.tone}
                data-active={nav.active === i}
                onMouseEnter={() => setActive(i)}
                onClick={() => choose(m)}
                tabIndex={-1}
              >
                <span className="lc-mode-item-icon">
                  <ItemIcon size={16} aria-hidden />
                </span>
                <span className="lc-picker-item-main">
                  <span className="lc-picker-item-title">{item.label}</span>
                  <span className="lc-picker-item-desc">{item.description}</span>
                </span>
                <span className="lc-picker-item-trail">
                  {m === mode ? <Check size={15} aria-hidden /> : <span className="lc-kbd">{i + 1}</span>}
                </span>
              </button>
            );
          })}
        </div>
        <div className="lc-picker-footer">
          <span className="lc-kbd">Shift</span>+<span className="lc-kbd">Tab</span> in the composer switches between
          Ask, Accept edits and Plan
        </div>
      </Popover>
    </>
  );
}
