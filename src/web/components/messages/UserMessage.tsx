import { memo, useCallback, useMemo, useState, type ReactNode } from 'react';
import { clsx } from 'clsx';
import { BookOpen, FileText } from 'lucide-react';
import { formatBytes } from '../../lib/format';
import type { UserMessage as UserMessageData } from '../../../shared/protocol';
import { CopyButton } from './CopyButton';
import { ImageDescriptions, ImageLightbox, userImageItems } from './ImageLightbox';

const CLAMP_LINES = 14;
const CLAMP_CHARS = 1400;
const MENTION_RE = /(^|\s)(@"[^"\n]+"|@[^\s"'`]+)/g;
const NO_BROKEN: ReadonlySet<string> = new Set();

/** Highlights `@path` / `@"path with spaces"` mentions (path-like tokens only, so e-mail style text is untouched). */
export function renderWithMentions(text: string): ReactNode[] {
  const out: ReactNode[] = [];
  let last = 0;
  MENTION_RE.lastIndex = 0;
  for (let m = MENTION_RE.exec(text); m !== null; m = MENTION_RE.exec(text)) {
    let token = m[2];
    const quoted = token.startsWith('@"');
    if (!quoted) token = token.replace(/[.,;:!?)\]]+$/, '');
    if (!quoted && !/[/\\.]/.test(token.slice(1))) continue;
    const start = m.index + m[1].length;
    if (start > last) out.push(text.slice(last, start));
    out.push(
      <span key={start} className="lc-mention">
        {token}
      </span>,
    );
    last = start + token.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

function isLong(text: string): boolean {
  if (text.length > CLAMP_CHARS) return true;
  let lines = 1;
  for (let i = text.indexOf('\n'); i !== -1; i = text.indexOf('\n', i + 1)) {
    if (++lines > CLAMP_LINES) return true;
  }
  return false;
}

export const UserMessage = memo(function UserMessage({ message }: { message: UserMessageData }) {
  const [open, setOpen] = useState<number | null>(null);
  const [expanded, setExpanded] = useState(false);
  const [broken, setBroken] = useState<ReadonlySet<string>>(NO_BROKEN);
  const { images, imageRefs, imageDescriptions } = message;
  // Stored images are shown by URL (`imageRefs`); older messages fall back to their inline base64 attachments.
  const items = useMemo(
    () => userImageItems({ images, imageRefs, imageDescriptions }),
    [images, imageRefs, imageDescriptions],
  );
  const refs = useMemo(() => (Array.isArray(imageRefs) ? imageRefs : []), [imageRefs]);
  const long = useMemo(() => isLong(message.content), [message.content]);
  const rendered = useMemo(() => renderWithMentions(message.content), [message.content]);
  const close = useCallback(() => setOpen(null), []);

  return (
    <div className="lc-user">
      {items.length > 0 && (
        <div className="lc-user-images">
          {items.map((item, i) => {
            const label = item.caption ?? item.alt;
            const isBroken = broken.has(item.key);
            return (
              <button
                key={item.key}
                type="button"
                className="lc-user-thumb"
                onClick={() => setOpen(i)}
                title={label}
                aria-label={`Open ${label}`}
                data-broken={isBroken || undefined}
              >
                {isBroken ? (
                  <span className="lc-img-thumb-missing">Image unavailable</span>
                ) : (
                  <img
                    src={item.src}
                    alt={label}
                    decoding="async"
                    loading="lazy"
                    draggable={false}
                    onError={() => setBroken((prev) => new Set(prev).add(item.key))}
                  />
                )}
              </button>
            );
          })}
        </div>
      )}
      {refs.length > 0 && <ImageDescriptions images={refs} descriptions={imageDescriptions} />}
      {message.files && message.files.length > 0 && (
        <ul className="lc-user-files" aria-label="Attached files">
          {message.files.map((f, i) => (
            <li key={`${i}:${f.name}`} className="lc-file-chip" title={f.truncated ? `${f.name}: only the first part was sent` : f.name}>
              <FileText size={13} aria-hidden />
              <span className="lc-file-chip-name">{f.name}</span>
              <span className="lc-file-chip-size">
                {formatBytes(f.size)}
                {f.truncated ? ' · cut' : ''}
              </span>
            </li>
          ))}
        </ul>
      )}
      {message.content !== '' && (
        <div className="lc-user-bubble">
          <div className={clsx('lc-user-text', long && !expanded && 'is-clamped')}>{rendered}</div>
          {long && (
            <button type="button" className="lc-user-more" onClick={() => setExpanded((v) => !v)} aria-expanded={expanded}>
              {expanded ? 'Show less' : 'Show more'}
            </button>
          )}
        </div>
      )}
      {message.content !== '' && (
        <div className="lc-user-actions">
          <CopyButton text={message.content} label="Copy message" />
        </div>
      )}
      <LibrarySources message={message} />
      <ImageLightbox items={items} index={open} onClose={close} onIndexChange={setOpen} />
    </div>
  );
});

/** The Library passages given to the model with this message (RAG), so the user can see what [1], [2] refer to. */
function LibrarySources({ message }: { message: UserMessageData }) {
  const passages = message.library ?? [];
  if (passages.length === 0 && !message.libraryNote) return null;
  if (passages.length === 0) {
    return (
      <p className="lc-user-library-note" title="Library collections are connected to this chat">
        <BookOpen size={12} aria-hidden /> {message.libraryNote}
      </p>
    );
  }
  return (
    <details className="lc-user-library">
      <summary>
        <BookOpen size={12} aria-hidden /> {passages.length} passage{passages.length === 1 ? '' : 's'} from your Library
      </summary>
      <ol>
        {passages.map((p) => (
          <li key={p.n} value={p.n}>
            <span className="lc-user-library-ref" title={p.ref}>
              {shortRef(p.ref)}
              {p.location ? ` · ${p.location}` : ''}
            </span>
            <span className="lc-user-library-meta">
              {p.collectionName} · match {Math.round(p.score * 100)}%
            </span>
            <span className="lc-user-library-text">{p.text.length > 280 ? `${p.text.slice(0, 280)}…` : p.text}</span>
          </li>
        ))}
      </ol>
    </details>
  );
}

function shortRef(ref: string): string {
  const parts = ref.split(/[\\/]/);
  return parts.length > 2 ? `…/${parts.slice(-2).join('/')}` : ref;
}
