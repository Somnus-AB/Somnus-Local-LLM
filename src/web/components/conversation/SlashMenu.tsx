import { useEffect, useImperativeHandle, useMemo, useRef, type ComponentType, type Ref, type RefObject } from 'react';
import { Brain, CircleQuestionMark, Cpu, Eraser, FileText, FoldVertical, Settings, ShieldCheck } from 'lucide-react';
import type { Mode } from '../../../shared/protocol';
import { Modal } from '../common/Modal';
import { Popover } from '../common/Popover';
import { availableSlashCommands, filterSlashCommands, type SlashCommandDef, type SlashCommandName } from './composerLogic';
import { useMenuNavigation, useScrollActiveIntoView, type MenuHandle } from './useMenuNavigation';

type IconType = ComponentType<{ size?: number | string; className?: string; 'aria-hidden'?: boolean }>;

const COMMAND_ICONS: Record<SlashCommandName, IconType> = {
  clear: Eraser,
  compact: FoldVertical,
  model: Cpu,
  effort: Brain,
  mode: ShieldCheck,
  init: FileText,
  settings: Settings,
  help: CircleQuestionMark,
};

export interface SlashMenuProps {
  open: boolean;
  anchorRef: RefObject<HTMLElement | null>;
  /** typed command name without the slash */
  query: string;
  mode: Mode;
  onSelect: (command: SlashCommandDef) => void;
  onClose: () => void;
  handleRef: Ref<MenuHandle>;
}

export function SlashMenu({ open, anchorRef, query, mode, onSelect, onClose, handleRef }: SlashMenuProps) {
  const items = useMemo(() => filterSlashCommands(query, mode), [query, mode]);
  const listRef = useRef<HTMLDivElement>(null);
  const visible = open && items.length > 0;

  const nav = useMenuNavigation({
    count: items.length,
    onSelect: (i) => {
      const item = items[i];
      if (item) onSelect(item);
    },
  });
  const { setActive, handleKey } = nav;

  useEffect(() => {
    setActive(0);
  }, [query, mode, setActive]);

  useScrollActiveIntoView(listRef, nav.active, visible);

  useImperativeHandle(
    handleRef,
    () => ({
      handleKeyDown: (e) => (visible ? handleKey(e) : false),
    }),
    [visible, handleKey],
  );

  return (
    <Popover
      open={visible}
      onClose={onClose}
      anchorRef={anchorRef}
      placement="top-start"
      matchWidth
      className="lc-picker lc-inline-menu lc-slash-menu"
    >
      <div className="lc-menu-label">Commands</div>
      <div ref={listRef} role="listbox" aria-label="Slash commands" className="lc-picker-list">
        {items.map((c, i) => {
          const Icon = COMMAND_ICONS[c.name];
          return (
            <button
              key={c.name}
              type="button"
              role="option"
              aria-selected={nav.active === i}
              className="lc-menu-item lc-slash-item"
              data-active={nav.active === i}
              onMouseEnter={() => setActive(i)}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => onSelect(c)}
              tabIndex={-1}
            >
              <Icon size={15} aria-hidden className="lc-slash-icon" />
              <span className="lc-slash-name">
                /{c.name}
                {c.argHint && <span className="lc-slash-arg"> {c.argHint}</span>}
              </span>
              <span className="lc-slash-desc">{c.description}</span>
            </button>
          );
        })}
      </div>
      <div className="lc-picker-footer">
        <span className="lc-kbd">↑</span>
        <span className="lc-kbd">↓</span> navigate · <span className="lc-kbd">Enter</span> run ·{' '}
        <span className="lc-kbd">Esc</span> dismiss
      </div>
    </Popover>
  );
}

const SHORTCUTS: { keys: string[]; label: string; codeOnly?: boolean }[] = [
  { keys: ['Enter'], label: 'Send message (queues it while a run is active)' },
  { keys: ['Shift', 'Enter'], label: 'New line' },
  { keys: ['Esc'], label: 'Interrupt the running agent' },
  { keys: ['Shift', 'Tab'], label: 'Switch permission mode (Ask → Accept edits → Plan)', codeOnly: true },
  { keys: ['@'], label: 'Mention a file or folder from the project', codeOnly: true },
  { keys: ['/'], label: 'Commands' },
  { keys: ['1', '2', '3'], label: 'Allow once / always allow / deny in a permission prompt', codeOnly: true },
  { keys: ['Ctrl', 'N'], label: 'New session' },
  { keys: ['Ctrl', 'B'], label: 'Toggle the sidebar' },
  { keys: ['Ctrl', ','], label: 'Settings' },
];

export function HelpDialog({ open, onClose, mode }: { open: boolean; onClose: () => void; mode: Mode }) {
  const commands = availableSlashCommands(mode);
  return (
    <Modal open={open} onClose={onClose} title="Commands & shortcuts" width={560}>
      <div className="lc-help">
        <section className="lc-help-section">
          <h3>Commands</h3>
          {commands.map((c) => {
            const Icon = COMMAND_ICONS[c.name];
            return (
              <div key={c.name} className="lc-help-row">
                <span className="lc-help-cmd">
                  <Icon size={14} aria-hidden />
                  <code>/{c.name}</code>
                  {c.argHint && <span className="lc-slash-arg">{c.argHint}</span>}
                </span>
                <span className="lc-help-desc">{c.description}</span>
              </div>
            );
          })}
        </section>
        <section className="lc-help-section">
          <h3>Keyboard</h3>
          {SHORTCUTS.filter((s) => mode === 'code' || !s.codeOnly).map((s) => (
            <div key={s.label} className="lc-help-row">
              <span className="lc-help-keys">
                {s.keys.map((k, i) => (
                  <span key={k + i} className="lc-kbd">
                    {k}
                  </span>
                ))}
              </span>
              <span className="lc-help-desc">{s.label}</span>
            </div>
          ))}
        </section>
        {mode === 'code' && (
          <p className="lc-help-note">
            Somnus reads your project's <code>SOMNUS.md</code>, <code>AGENTS.md</code>, <code>CLAUDE.md</code> and{' '}
            <code>LOCALCLAUDE.md</code> as project instructions. Run <code>/init</code> to generate one.
          </p>
        )}
      </div>
    </Modal>
  );
}
