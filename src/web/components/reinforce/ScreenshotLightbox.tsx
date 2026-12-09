import { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import { clsx } from 'clsx';
import { ChevronLeft, ChevronRight, ExternalLink, X } from 'lucide-react';
import type { ImageRef } from '../../../shared/protocol';

export interface LightboxImage {
  image: ImageRef;
  caption: string;
}

export interface ScreenshotLightboxProps {
  images: readonly LightboxImage[];
  /** null = closed */
  index: number | null;
  onIndexChange: (index: number) => void;
  onClose: () => void;
}

/**
 * Full-screen screenshot viewer: fit / actual size (click the image), ←/→ between screenshots, Esc closes.
 * The root also carries `lc-modal-backdrop` so global shortcuts (Esc-to-abort, prompt keys) treat it as an overlay.
 */
export function ScreenshotLightbox({ images, index, onIndexChange, onClose }: ScreenshotLightboxProps) {
  const open = index !== null && index >= 0 && index < images.length;
  const [actualSize, setActualSize] = useState(false);

  useEffect(() => setActualSize(false), [index]);

  useEffect(() => {
    if (!open || index === null) return;
    const count = images.length;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      } else if (e.key === 'ArrowRight' && count > 1) {
        e.preventDefault();
        e.stopPropagation();
        onIndexChange((index + 1) % count);
      } else if (e.key === 'ArrowLeft' && count > 1) {
        e.preventDefault();
        e.stopPropagation();
        onIndexChange((index - 1 + count) % count);
      }
    };
    document.addEventListener('keydown', onKey, true);
    return () => document.removeEventListener('keydown', onKey, true);
  }, [open, index, images.length, onClose, onIndexChange]);

  if (!open || index === null) return null;
  const current = images[index];
  const { image } = current;
  const multiple = images.length > 1;

  return createPortal(
    <div
      className="lc-modal-backdrop lc-rf-lightbox"
      role="dialog"
      aria-modal="true"
      aria-label={current.caption}
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="lc-rf-lightbox-bar">
        <span className="lc-rf-eyebrow">
          {index + 1} / {images.length}
        </span>
        <span className="lc-rf-lightbox-caption" title={current.caption}>
          {current.caption}
        </span>
        {image.width !== null && image.height !== null && (
          <span className="lc-rf-mono-faint">
            {image.width}×{image.height}
          </span>
        )}
        <button
          type="button"
          className="lc-rf-btn lc-rf-btn-sm"
          onClick={() => setActualSize((v) => !v)}
          aria-pressed={actualSize}
          title={actualSize ? 'Fit to the window' : 'Show at actual size'}
        >
          {actualSize ? 'Fit' : '100%'}
        </button>
        <a className="lc-rf-btn lc-rf-btn-sm" href={image.url} target="_blank" rel="noreferrer" title="Open in a new tab">
          Open <ExternalLink size={12} aria-hidden="true" />
        </a>
        <button type="button" className="lc-rf-icon-btn" onClick={onClose} aria-label="Close" title="Close (Esc)">
          <X size={16} aria-hidden="true" />
        </button>
      </div>
      <div
        className={clsx('lc-rf-lightbox-stage', actualSize && 'is-actual')}
        onMouseDown={(e) => {
          if (e.target === e.currentTarget) onClose();
        }}
      >
        <img
          src={image.url}
          alt={current.caption}
          width={image.width ?? undefined}
          height={image.height ?? undefined}
          draggable={false}
          onClick={() => setActualSize((v) => !v)}
        />
      </div>
      {multiple && (
        <>
          <button
            type="button"
            className="lc-rf-lightbox-nav is-prev"
            onClick={() => onIndexChange((index - 1 + images.length) % images.length)}
            aria-label="Previous screenshot"
          >
            <ChevronLeft size={22} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="lc-rf-lightbox-nav is-next"
            onClick={() => onIndexChange((index + 1) % images.length)}
            aria-label="Next screenshot"
          >
            <ChevronRight size={22} aria-hidden="true" />
          </button>
        </>
      )}
    </div>,
    document.body,
  );
}
