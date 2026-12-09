import { useState } from 'react';
import { useApp } from '../state/store';
import type { AppSection } from '../state/storeTypes';
import './SetupBanner.css';

/**
 * Shown above the section content until Somnus can chat: Ollama must be running and at least one model installed.
 * It points to "This PC", which has the steps. Dismissing hides it for this visit only.
 */
export default function SetupBanner({ section }: { section: AppSection }) {
  const ollama = useApp((s) => s.ollama);
  const models = useApp((s) => s.models);
  const [dismissed, setDismissed] = useState(false);

  // Nothing to say until the first status arrives, and no nagging on the page that already explains it.
  if (dismissed || section === 'pc' || !ollama) return null;
  if (ollama.ok && models.length > 0) return null;

  const title = ollama.ok ? 'No model installed yet' : 'Ollama is not running';
  const detail = ollama.ok
    ? 'Somnus needs one model to chat. Pick one that fits this PC.'
    : 'Somnus runs models through Ollama. Install it and start it, then Somnus connects.';

  return (
    <div className="lc-setup-banner" role="status">
      <div className="lc-setup-banner-text">
        <strong>{title}.</strong> <span>{detail}</span>
      </div>
      <div className="lc-setup-banner-actions">
        <button type="button" className="lc-btn lc-btn-primary" onClick={() => useApp.getState().setSection('pc')}>
          Set up on This PC
        </button>
        <button type="button" className="lc-setup-banner-close" onClick={() => setDismissed(true)} aria-label="Hide this message">
          ×
        </button>
      </div>
    </div>
  );
}
