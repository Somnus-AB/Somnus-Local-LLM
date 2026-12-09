import { useEffect, useRef, useState } from 'react';
import './SafetyNotice.css';

/**
 * First-launch notice: Somnus runs AI models on this PC and can run commands and change files. The user must
 * acknowledge it once on this PC (again when the key's version changes). The full agreement is shown during setup and in
 * Settings → About (resources/legal/EULA.txt).
 */

const ACK_KEY = 'lc.safety.ack.v2';

function readAcknowledged(): boolean {
  try {
    return localStorage.getItem(ACK_KEY) === 'yes';
  } catch {
    return false;
  }
}

export default function SafetyNotice() {
  const [open, setOpen] = useState(() => !readAcknowledged());
  const acceptRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (open) acceptRef.current?.focus();
  }, [open]);

  if (!open) return null;

  const accept = () => {
    try {
      localStorage.setItem(ACK_KEY, 'yes');
    } catch {
      /* private window: the notice shows again next visit */
    }
    setOpen(false);
  };

  return (
    <div className="lc-safety-backdrop">
      <div className="lc-safety" role="dialog" aria-modal="true" aria-labelledby="lc-safety-title">
        <h2 id="lc-safety-title" className="lc-safety-title">
          Before you start
        </h2>
        <p className="lc-safety-lede">Somnus is powerful, so please read these points once.</p>
        <ul className="lc-safety-list">
          <li>
            <strong>Models run on your computer.</strong> Your chats and files stay on this PC, unless you pick a cloud model or approve a
            web request.
          </li>
          <li>
            <strong>It can run commands and change files.</strong> It can read, create, edit and delete files, run terminal commands and control a
            browser on this PC.
          </li>
          <li>
            <strong>Review what it does.</strong> Check commands and file changes before you approve them, and keep backups of anything
            important.
          </li>
          <li>
            <strong>Answers can be wrong.</strong> Check important output before you rely on it. It is not legal, medical or financial
            advice.
          </li>
          <li>
            <strong>You are responsible for how you use it.</strong> Use it only lawfully and on computers and data you are allowed to use.
            Somnus is a free tool, provided as is, without warranty or support; its authors are not liable for misuse, damage or loss. Full terms: Settings → About →
            Licence agreement.
          </li>
        </ul>
        <div className="lc-safety-actions">
          <button ref={acceptRef} type="button" className="lc-btn lc-btn-primary" onClick={accept}>
            I understand and agree
          </button>
        </div>
      </div>
    </div>
  );
}
