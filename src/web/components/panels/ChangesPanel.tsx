import { useMemo, useState } from 'react';
import { ChevronRight, FilePen, FilePlus, GitCompare } from 'lucide-react';
import type { Session } from '../../../shared/protocol';
import { DiffView } from '../messages';
import { EMPTY_CHANGES, deriveChanges, hostIsCaseInsensitive, type FileChange } from './changes';

function splitPath(p: string): { dir: string; base: string } {
  const clean = p.replace(/\\/g, '/');
  const i = clean.lastIndexOf('/');
  return i === -1 ? { dir: '', base: clean } : { dir: clean.slice(0, i + 1), base: clean.slice(i + 1) };
}

function timeOf(ms: number): string {
  try {
    return new Date(ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  } catch {
    return '';
  }
}

export function useSessionChanges(session: Session | null) {
  const caseInsensitive = useMemo(() => hostIsCaseInsensitive(), []);
  const messages = session?.messages;
  return useMemo(
    () => (messages ? deriveChanges(messages, { caseInsensitive }) : EMPTY_CHANGES),
    [messages, caseInsensitive],
  );
}

function FileChangeRow({ file, expanded, onToggle }: { file: FileChange; expanded: boolean; onToggle: () => void }) {
  const { dir, base } = splitPath(file.path);
  const Icon = file.created ? FilePlus : FilePen;
  return (
    <div className="lc-changes-file" data-expanded={expanded || undefined}>
      <button
        type="button"
        className="lc-changes-file-row"
        onClick={onToggle}
        aria-expanded={expanded}
        title={`${file.path} — ${file.edits.length} edit${file.edits.length === 1 ? '' : 's'}`}
      >
        <ChevronRight size={14} aria-hidden className="lc-changes-chevron" />
        <Icon size={15} aria-hidden className="lc-changes-file-icon" data-created={file.created || undefined} />
        <span className="lc-changes-path">
          <span className="lc-changes-path-base">{base}</span>
          {dir && <span className="lc-changes-path-dir">{dir}</span>}
        </span>
        <span className="lc-changes-stats">
          {file.created && <span className="lc-badge lc-changes-new">new</span>}
          {file.edits.length > 1 && <span className="lc-badge">{file.edits.length}×</span>}
          <span className="lc-changes-add">+{file.added}</span>
          <span className="lc-changes-del">−{file.removed}</span>
        </span>
      </button>
      {expanded && (
        <div className="lc-changes-edits">
          {file.edits.map((edit, i) => (
            <div key={edit.id} className="lc-changes-edit">
              <div className="lc-changes-edit-head">
                <span>
                  {edit.created ? 'Created' : `Edit ${i + 1}`} · {edit.toolName}
                </span>
                <span className="lc-changes-edit-meta">
                  <span className="lc-changes-add">+{edit.added}</span>
                  <span className="lc-changes-del">−{edit.removed}</span>
                  <span>{timeOf(edit.createdAt)}</span>
                </span>
              </div>
              <DiffView diff={edit.diff} path={file.path} maxHeight={420} />
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function ChangesPanel({ session }: { session: Session | null }) {
  const changes = useSessionChanges(session);
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});

  if (changes.files.length === 0) {
    return (
      <div className="lc-rp-empty">
        <GitCompare size={26} aria-hidden className="lc-rp-empty-icon" />
        <div className="lc-rp-empty-title">No changes yet</div>
        <div className="lc-rp-empty-text">Files the agent creates or edits in this session show up here with their diffs.</div>
      </div>
    );
  }

  const allExpanded = changes.files.every((f) => expanded[f.key]);
  const toggleAll = () => {
    if (allExpanded) setExpanded({});
    else setExpanded(Object.fromEntries(changes.files.map((f) => [f.key, true])));
  };

  return (
    <div className="lc-changes">
      <div className="lc-changes-summary">
        <span>
          {changes.files.length} file{changes.files.length === 1 ? '' : 's'} changed
        </span>
        <span className="lc-changes-add">+{changes.added}</span>
        <span className="lc-changes-del">−{changes.removed}</span>
        <button type="button" className="lc-btn lc-btn-ghost lc-changes-toggle-all" onClick={toggleAll}>
          {allExpanded ? 'Collapse all' : 'Expand all'}
        </button>
      </div>
      <div className="lc-changes-list">
        {changes.files.map((f) => (
          <FileChangeRow
            key={f.key}
            file={f}
            expanded={!!expanded[f.key]}
            onToggle={() => setExpanded((cur) => ({ ...cur, [f.key]: !cur[f.key] }))}
          />
        ))}
      </div>
    </div>
  );
}
