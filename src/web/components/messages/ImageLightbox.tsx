import { memo, useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { clsx } from 'clsx';
import { ChevronLeft, ChevronRight, ExternalLink, Scan, X, ZoomIn, ZoomOut } from 'lucide-react';
import type { ImageDescription, ImageRef, UserMessage } from '../../../shared/protocol';

/**
 * Images in messages (SPEC-PHASE2 §P7): thumbnails, a full-screen lightbox with fit / zoom and "open in new tab",
 * and the collapsible "What the model saw" block for vision-model descriptions.
 */

export interface LightboxItem {
  key: string;
  src: string;
  alt: string;
  caption?: string | null;
  width?: number | null;
  height?: number | null;
  /** "Open in new tab" link (never offered for data: URLs) */
  href?: string | null;
  descriptions?: readonly ImageDescription[];
}

const SOURCE_LABELS: Record<ImageRef['source'], string> = {
  user: 'Attachment',
  browser: 'Browser screenshot',
  screen: 'Screen capture',
  file: 'Image file',
};

export function imageRefLabel(ref: ImageRef): string {
  const base = SOURCE_LABELS[ref.source] ?? 'Image';
  return ref.origin ? `${base} · ${ref.origin}` : base;
}

export function imageRefToItem(
  ref: ImageRef,
  descriptions?: readonly ImageDescription[] | null,
  caption?: string | null,
): LightboxItem {
  const label = caption || imageRefLabel(ref);
  return {
    key: ref.id,
    src: ref.url,
    alt: label,
    caption: label,
    width: ref.width,
    height: ref.height,
    href: ref.url,
    descriptions: descriptions ? descriptions.filter((d) => d && d.imageId === ref.id) : [],
  };
}

/**
 * Images of a user message: stored `imageRefs` (served by URL, captions from the attachment names), or — for older
 * messages — the inline base64 attachments. Attachments whose data was moved to disk (`dataBase64: ''`) without refs
 * are skipped.
 */
export function userImageItems(message: Pick<UserMessage, 'images' | 'imageRefs' | 'imageDescriptions'>): LightboxItem[] {
  const attachments = Array.isArray(message.images) ? message.images : [];
  const refs = Array.isArray(message.imageRefs)
    ? message.imageRefs.filter((r) => r && typeof r.url === 'string' && r.url !== '')
    : [];
  if (refs.length > 0) {
    return refs.map((ref, i) => {
      const name = attachments[i]?.name?.trim() || null;
      return imageRefToItem(ref, message.imageDescriptions, name ?? `Image ${i + 1}`);
    });
  }
  const items: LightboxItem[] = [];
  attachments.forEach((img, i) => {
    if (!img || typeof img.dataBase64 !== 'string' || img.dataBase64 === '') return;
    const name = img.name?.trim() || `Image ${i + 1}`;
    items.push({
      key: `inline-${i}`,
      src: `data:${img.mimeType || 'image/png'};base64,${img.dataBase64}`,
      alt: name,
      caption: name,
      href: null,
      descriptions: [],
    });
  });
  return items;
}

const ZOOM_STEPS = [0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8];

export interface ImageLightboxProps {
  items: readonly LightboxItem[];
  /** Index of the open image; null = closed */
  index: number | null;
  onClose: () => void;
  onIndexChange?: (index: number) => void;
}

export function ImageLightbox({ items, index, onClose, onIndexChange }: ImageLightboxProps) {
  const item = index !== null ? items[index] : undefined;
  if (index === null || !item || typeof document === 'undefined') return null;
  return createPortal(
    <LightboxView items={items} index={index} item={item} onClose={onClose} onIndexChange={onIndexChange} />,
    document.body,
  );
}

function LightboxView({
  items,
  index,
  item,
  onClose,
  onIndexChange,
}: {
  items: readonly LightboxItem[];
  index: number;
  item: LightboxItem;
  onClose: () => void;
  onIndexChange?: (index: number) => void;
}) {
  const [zoom, setZoom] = useState<number | 'fit'>('fit');
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null);
  const [failed, setFailed] = useState(false);
  const stageRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const count = items.length;

  useEffect(() => {
    setZoom('fit');
    setFailed(false);
    setNatural(item.width && item.height ? { w: item.width, h: item.height } : null);
  }, [item.key, item.width, item.height]);

  const actions = {
    go(delta: number) {
      if (count < 2 || !onIndexChange) return;
      onIndexChange((index + delta + count) % count);
    },
    zoomBy(direction: 1 | -1) {
      const img = imgRef.current;
      const current =
        zoom !== 'fit' ? zoom : img && natural && natural.w > 0 ? img.getBoundingClientRect().width / natural.w : 1;
      const next =
        direction > 0
          ? (ZOOM_STEPS.find((z) => z > current + 0.001) ?? ZOOM_STEPS[ZOOM_STEPS.length - 1])
          : ([...ZOOM_STEPS].reverse().find((z) => z < current - 0.001) ?? ZOOM_STEPS[0]);
      setZoom(next);
    },
    onClose,
  };
  const actionsRef = useRef(actions);
  actionsRef.current = actions;

  useEffect(() => {
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeRef.current?.focus({ preventScroll: true });
    const onKey = (e: KeyboardEvent) => {
      const a = actionsRef.current;
      switch (e.key) {
        case 'Escape':
          e.preventDefault();
          e.stopPropagation();
          a.onClose();
          return;
        case 'ArrowLeft':
          e.preventDefault();
          a.go(-1);
          return;
        case 'ArrowRight':
          e.preventDefault();
          a.go(1);
          return;
        case '+':
        case '=':
          e.preventDefault();
          a.zoomBy(1);
          return;
        case '-':
          e.preventDefault();
          a.zoomBy(-1);
          return;
        case '0':
          e.preventDefault();
          setZoom('fit');
          return;
        case '1':
          e.preventDefault();
          setZoom(1);
          return;
        default:
          return;
      }
    };
    document.addEventListener('keydown', onKey, true);
    return () => {
      document.removeEventListener('keydown', onKey, true);
      previous?.focus({ preventScroll: true });
    };
  }, []);

  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      actionsRef.current.zoomBy(e.deltaY < 0 ? 1 : -1);
    };
    stage.addEventListener('wheel', onWheel, { passive: false });
    return () => stage.removeEventListener('wheel', onWheel);
  }, []);

  const descriptions = item.descriptions ?? [];
  const canOpen = !!item.href && !item.href.startsWith('data:');

  return (
    <div className="lc-lightbox" role="dialog" aria-modal="true" aria-label={item.alt}>
      <div className="lc-lightbox-bar">
        <span className="lc-lightbox-count">{count > 1 ? `${index + 1} / ${count}` : 'Image'}</span>
        <span className="lc-lightbox-caption" title={item.caption ?? item.alt}>
          {item.caption ?? item.alt}
        </span>
        {natural && (
          <span className="lc-lightbox-dims">
            {natural.w} × {natural.h}
          </span>
        )}
        <div className="lc-lightbox-actions">
          <button
            type="button"
            className="lc-lightbox-btn"
            data-active={zoom === 'fit' || undefined}
            onClick={() => setZoom('fit')}
            title="Fit to window (0)"
            aria-label="Fit to window"
          >
            <Scan size={15} aria-hidden />
          </button>
          <button
            type="button"
            className="lc-lightbox-btn"
            onClick={() => actions.zoomBy(-1)}
            title="Zoom out (−)"
            aria-label="Zoom out"
          >
            <ZoomOut size={15} aria-hidden />
          </button>
          <button
            type="button"
            className="lc-lightbox-btn lc-lightbox-zoom"
            onClick={() => setZoom(zoom === 1 ? 'fit' : 1)}
            title="Actual size (1)"
          >
            {zoom === 'fit' ? 'Fit' : `${Math.round(zoom * 100)}%`}
          </button>
          <button
            type="button"
            className="lc-lightbox-btn"
            onClick={() => actions.zoomBy(1)}
            title="Zoom in (+)"
            aria-label="Zoom in"
          >
            <ZoomIn size={15} aria-hidden />
          </button>
          {canOpen && (
            <a
              className="lc-lightbox-btn"
              href={item.href ?? undefined}
              target="_blank"
              rel="noopener noreferrer"
              title="Open in new tab"
              aria-label="Open in new tab"
            >
              <ExternalLink size={15} aria-hidden />
            </a>
          )}
          <button
            ref={closeRef}
            type="button"
            className="lc-lightbox-btn"
            onClick={onClose}
            title="Close (Esc)"
            aria-label="Close"
          >
            <X size={16} aria-hidden />
          </button>
        </div>
      </div>
      <div
        ref={stageRef}
        className="lc-lightbox-stage"
        data-zoom={zoom === 'fit' ? 'fit' : 'manual'}
        onMouseDown={(e) => {
          if (e.target === e.currentTarget) onClose();
        }}
      >
        {failed ? (
          <div className="lc-lightbox-missing">This image is no longer available.</div>
        ) : (
          <img
            ref={imgRef}
            src={item.src}
            alt={item.alt}
            draggable={false}
            onLoad={(e) => {
              const el = e.currentTarget;
              if (el.naturalWidth > 0) setNatural({ w: el.naturalWidth, h: el.naturalHeight });
            }}
            onError={() => setFailed(true)}
            onClick={() => setZoom((z) => (z === 'fit' ? 1 : 'fit'))}
            style={
              zoom === 'fit'
                ? undefined
                : { width: natural ? Math.round(natural.w * zoom) : undefined, maxWidth: 'none', maxHeight: 'none' }
            }
          />
        )}
        {count > 1 && onIndexChange && (
          <>
            <button
              type="button"
              className="lc-lightbox-nav is-prev"
              onClick={() => actions.go(-1)}
              aria-label="Previous image"
            >
              <ChevronLeft size={20} aria-hidden />
            </button>
            <button type="button" className="lc-lightbox-nav is-next" onClick={() => actions.go(1)} aria-label="Next image">
              <ChevronRight size={20} aria-hidden />
            </button>
          </>
        )}
      </div>
      {descriptions.length > 0 && (
        <details className="lc-lightbox-desc">
          <summary>What the model saw</summary>
          {descriptions.map((d, i) => (
            <div key={`${d.imageId}-${d.model}-${i}`} className="lc-lightbox-desc-item">
              <div className="lc-img-desc-label">Described by {d.model}</div>
              <div className="lc-img-desc-text">{d.text}</div>
            </div>
          ))}
        </details>
      )}
    </div>
  );
}

const EMPTY_BROKEN: ReadonlySet<string> = new Set();

export interface ImageThumbnailsProps {
  images: readonly ImageRef[];
  descriptions?: readonly ImageDescription[] | null;
  /** sm = compact strip under a tool row; md = inside an expanded card */
  size?: 'sm' | 'md';
  /** Optional caption per image (e.g. attachment file names) */
  captions?: readonly (string | null | undefined)[];
}

export const ImageThumbnails = memo(function ImageThumbnails({
  images,
  descriptions,
  size = 'md',
  captions,
}: ImageThumbnailsProps) {
  const [open, setOpen] = useState<number | null>(null);
  const [broken, setBroken] = useState<ReadonlySet<string>>(EMPTY_BROKEN);
  const items = useMemo(
    () => images.map((ref, i) => imageRefToItem(ref, descriptions, captions?.[i] ?? null)),
    [images, descriptions, captions],
  );
  if (images.length === 0) return null;

  return (
    <>
      <div className={clsx('lc-img-thumbs', `is-${size}`)}>
        {images.map((ref, i) => {
          const label = items[i].caption ?? items[i].alt;
          const isBroken = broken.has(ref.id);
          return (
            <button
              key={ref.id || i}
              type="button"
              className="lc-img-thumb"
              onClick={() => setOpen(i)}
              title={label}
              aria-label={`Open ${label}`}
              data-broken={isBroken || undefined}
            >
              {isBroken ? (
                <span className="lc-img-thumb-missing">Image unavailable</span>
              ) : (
                <img
                  src={ref.url}
                  alt={label}
                  loading="lazy"
                  decoding="async"
                  draggable={false}
                  onError={() => setBroken((prev) => new Set(prev).add(ref.id))}
                />
              )}
              {ref.width && ref.height ? (
                <span className="lc-img-thumb-dims">
                  {ref.width}×{ref.height}
                </span>
              ) : null}
            </button>
          );
        })}
      </div>
      <ImageLightbox items={items} index={open} onClose={() => setOpen(null)} onIndexChange={setOpen} />
    </>
  );
});

/** Collapsible "What the model saw": vision-model descriptions of images the session model couldn't see itself. */
export function ImageDescriptions({
  images,
  descriptions,
}: {
  images: readonly ImageRef[];
  descriptions?: readonly ImageDescription[] | null;
}) {
  const list = (descriptions ?? []).filter((d) => d && typeof d.text === 'string' && d.text.trim() !== '');
  if (list.length === 0) return null;
  const models = [...new Set(list.map((d) => d.model))];
  return (
    <details className="lc-img-desc">
      <summary>
        <span className="lc-img-desc-title">What the model saw</span>
        <span className="lc-img-desc-model">{models.join(', ')}</span>
      </summary>
      <div className="lc-img-desc-body">
        {list.map((d, i) => {
          const n = images.findIndex((r) => r.id === d.imageId);
          return (
            <div key={`${d.imageId}-${i}`} className="lc-img-desc-item">
              <div className="lc-img-desc-label">
                {n >= 0 ? `Image ${n + 1}` : 'Image'} · described by {d.model}
              </div>
              <div className="lc-img-desc-text">{d.text}</div>
            </div>
          );
        })}
      </div>
    </details>
  );
}
