import { useCallback, useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react';
import { clsx } from 'clsx';
import { Check, Copy, Cpu, Download, ExternalLink, HardDrive, MemoryStick, Monitor, RefreshCw, Search } from 'lucide-react';
import type { ModelFit } from '../../../server/system/fit';
import type { InstallsStatus, ModelDownload } from '../../../server/system/installs';
import type { SystemProfile } from '../../../server/system/profile';
import { systemApi } from '../../api/systemApi';
import { useApp } from '../../state/store';
import '../../styles/pc.css';

/**
 * "This PC": what this computer can run well, which installed models fit, and getting Ollama and models onto it.
 * Every download starts from a click here: models through the local Ollama, Ollama itself from its official
 * installer (checked for Ollama Inc.'s signature before it is opened).
 */

const POLL_MS = 1000;

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/** Follows downloads and the Ollama installer while they run; `onFinished` fires when one of them ends. */
function useInstalls(onFinished: () => void): [InstallsStatus | null, (next: InstallsStatus) => void] {
  const [status, setStatus] = useState<InstallsStatus | null>(null);
  const finishedRef = useRef(onFinished);
  finishedRef.current = onFinished;
  const active = (s: InstallsStatus | null) =>
    !!s && (Object.values(s.models).some((m) => !m.done) || s.ollama?.phase === 'downloading' || s.ollama?.phase === 'verifying');

  useEffect(() => {
    systemApi.installs().then(setStatus, () => {});
  }, []);

  useEffect(() => {
    if (!active(status)) return;
    const t = window.setTimeout(() => {
      systemApi.installs().then((next) => {
        if (!active(next)) finishedRef.current();
        setStatus(next);
      }, () => {});
    }, POLL_MS);
    return () => window.clearTimeout(t);
  }, [status]);

  return [status, setStatus];
}

const FIT_LABEL: Record<ModelFit, string> = {
  fast: 'Runs fully on the graphics card',
  slow: 'Runs, but slower (uses system memory)',
  'too-big': 'Too big for this PC',
  cloud: 'Cloud model (runs on ollama.com)',
  unknown: 'Size unknown',
};

const FIT_TONE: Record<ModelFit, 'good' | 'warn' | 'bad' | 'info' | 'dim'> = {
  fast: 'good',
  slow: 'warn',
  'too-big': 'bad',
  cloud: 'info',
  unknown: 'dim',
};

export default function PcView() {
  const [profile, setProfile] = useState<SystemProfile | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    setBusy(true);
    try {
      setProfile(await systemApi.profile());
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const [installs, setInstalls] = useInstalls(() => {
    void load();
    void useApp.getState().refreshModels();
  });
  const pull = async (name: string) => {
    try {
      setInstalls(await systemApi.pull(name));
    } catch (err) {
      useApp.getState().addToast('error', errorText(err));
    }
  };

  return (
    <div className="lc-pc" aria-busy={busy || undefined}>
      <header className="lc-pc-head">
        <div>
          <h1 className="lc-pc-title">This PC</h1>
          <p className="lc-pc-lede">{profile ? profile.summary : error ? 'Could not check this PC.' : 'Checking this PC…'}</p>
        </div>
        <button type="button" className="lc-pc-btn" onClick={() => void load()} disabled={busy}>
          <RefreshCw size={14} aria-hidden="true" className={clsx(busy && 'lc-pc-spin')} />
          Check again
        </button>
      </header>

      {error && (
        <p className="lc-pc-error" role="alert">
          {error}
        </p>
      )}

      {profile && (
        <>
          <GetStarted profile={profile} />

          <section className="lc-pc-grid" aria-label="Hardware">
            <Card icon={<Cpu size={16} aria-hidden="true" />} title="Processor" value={profile.cpu.name} detail={`${profile.cpu.threads} threads`} />
            <Card icon={<MemoryStick size={16} aria-hidden="true" />} title="Memory" value={`${profile.ramGb} GB RAM`} detail="System memory, shared with other programs" />
            <Card
              icon={<Monitor size={16} aria-hidden="true" />}
              title="Graphics"
              value={profile.gpu?.name ?? 'No graphics card found'}
              detail={
                profile.gpu && !profile.gpu.integrated && profile.gpu.memoryGb
                  ? profile.gpu.vendor === 'apple'
                    ? `Shares the main memory: about ${profile.gpu.memoryGb} GB can hold models, which then run fastest.`
                    : `${profile.gpu.memoryGb} GB video memory. Models that fit here run fastest.`
                  : 'Models run on the processor, which is much slower.'
              }
            />
            <Card
              icon={<HardDrive size={16} aria-hidden="true" />}
              title="Free disk space"
              value={profile.diskFreeGb === null ? 'Unknown' : `${profile.diskFreeGb} GB`}
              detail="Models take 2–20 GB each. Keep some space free."
            />
          </section>

          <section className="lc-pc-panel" aria-labelledby="pc-ollama">
            <h2 id="pc-ollama" className="lc-pc-h2">
              Ollama
            </h2>
            {profile.ollama.running ? (
              <p className="lc-pc-text">
                Running{profile.ollama.version ? ` (version ${profile.ollama.version})` : ''} at <code>{profile.ollama.url}</code>.
              </p>
            ) : (
              <OllamaSetup install={installs?.ollama ?? null} onStart={async () => setInstalls(await systemApi.installOllama())} />
            )}
          </section>

          <section className="lc-pc-panel" aria-labelledby="pc-models">
            <h2 id="pc-models" className="lc-pc-h2">
              Installed models
            </h2>
            {profile.models.length === 0 ? (
              <p className="lc-pc-text">No models installed yet. Pick one from the suggestions below.</p>
            ) : (
              <ul className="lc-pc-list">
                {profile.models.map((m) => (
                  <li key={m.name} className="lc-pc-row">
                    <div className="lc-pc-row-main">
                      <span className="lc-pc-name">{m.name}</span>
                      <span className="lc-pc-meta">
                        {[m.parameterSize, m.quantization, m.sizeGb === null ? null : `${m.sizeGb} GB`].filter(Boolean).join(' · ')}
                      </span>
                    </div>
                    <FitBadge fit={m.fit} />
                  </li>
                ))}
              </ul>
            )}
          </section>

          <section className="lc-pc-panel" aria-labelledby="pc-suggest">
            <h2 id="pc-suggest" className="lc-pc-h2">
              Suggested for this PC
            </h2>
            <p className="lc-pc-text">Download a model with one click. It is saved by Ollama and shows up in every model picker.</p>
            <ul className="lc-pc-list">
              {profile.recommended.map((m) => (
                <li key={m.name} className="lc-pc-row">
                  <div className="lc-pc-row-main">
                    <span className="lc-pc-name">{m.name}</span>
                    <span className="lc-pc-meta">
                      {m.purpose} · about {m.approxSizeGb} GB
                    </span>
                  </div>
                  <div className="lc-pc-row-side">
                    <FitBadge fit={m.fit} />
                    {m.installed ? (
                      <span className="lc-pc-installed">Installed</span>
                    ) : (
                      <DownloadButton
                        name={m.name}
                        state={installs?.models[m.name] ?? null}
                        disabled={!profile.ollama.running}
                        onDownload={() => void pull(m.name)}
                      />
                    )}
                  </div>
                </li>
              ))}
            </ul>
          </section>

          <AnyModel running={profile.ollama.running} installs={installs} installed={profile.models.map((m) => m.name)} onDownload={(name) => void pull(name)} />
        </>
      )}
    </div>
  );
}

/** First-run path: Ollama running, a model installed, then a first chat. Hidden once the first two are done. */
function GetStarted({ profile }: { profile: SystemProfile }) {
  const hasModel = profile.models.length > 0;
  const steps = [
    { title: 'Ollama is running', done: profile.ollama.running, hint: 'Click “Install Ollama” below, finish its setup, then click “Check again”.' },
    { title: 'A model is installed', done: hasModel, hint: 'Click Download on one of the models suggested for this PC.' },
    { title: 'Send your first message', done: false, hint: 'Open Chat and ask something. The first answer can take a minute while the model loads.' },
  ];
  if (steps.slice(0, 2).every((s) => s.done)) return null;
  return (
    <section className="lc-pc-panel lc-pc-start" aria-labelledby="pc-start">
      <h2 id="pc-start" className="lc-pc-h2">
        Get started
      </h2>
      <ol className="lc-pc-checklist">
        {steps.map((s) => (
          <li key={s.title} className={clsx('lc-pc-check', s.done && 'is-done')}>
            <span className="lc-pc-check-mark" aria-hidden="true">
              {s.done ? '✓' : ''}
            </span>
            <div>
              <div className="lc-pc-check-title">{s.title}</div>
              {!s.done && <div className="lc-pc-check-hint">{s.hint}</div>}
            </div>
          </li>
        ))}
      </ol>
      {profile.ollama.running && hasModel && (
        <button type="button" className="lc-pc-btn" onClick={() => useApp.getState().setMode('chat')}>
          Open Chat
        </button>
      )}
    </section>
  );
}

/** Ollama missing: one button that downloads the official installer, checks its signature and opens it. */
function OllamaSetup({ install, onStart }: { install: InstallsStatus['ollama']; onStart: () => Promise<void> }) {
  const windows = typeof navigator !== 'undefined' && /Windows/i.test(navigator.userAgent);
  const start = async () => {
    try {
      await onStart();
    } catch (err) {
      useApp.getState().addToast('error', errorText(err));
    }
  };
  const working = install?.phase === 'downloading' || install?.phase === 'verifying';
  return (
    <div className="lc-pc-ollama">
      <p className="lc-pc-text">
        Ollama is the free program that runs AI models on this PC. Somnus needs it before it can chat. If it is already installed, start it
        from the Start menu and click “Check again”.
      </p>
      {windows && !working && install?.phase !== 'started' && (
        <button type="button" className="lc-pc-btn lc-pc-btn-primary" onClick={() => void start()}>
          <Download size={14} aria-hidden="true" /> Install Ollama
        </button>
      )}
      {install?.phase === 'downloading' && <Bar label="Downloading the Ollama installer" fraction={install.fraction} />}
      {install?.phase === 'verifying' && <p className="lc-pc-text">Checking that the installer is really from Ollama…</p>}
      {install?.phase === 'started' && (
        <p className="lc-pc-text">
          The Ollama installer is open. Finish it, then click “Check again” above. Ollama starts on its own after installing.
        </p>
      )}
      {install?.phase === 'error' && install.error && <p className="lc-pc-error">{install.error}</p>}
      <p className="lc-pc-meta">
        {windows ? 'Somnus downloads the official installer and opens it only if it is signed by Ollama Inc. ' : ''}
        You can also get it yourself from{' '}
        <a href="https://ollama.com/download" target="_blank" rel="noreferrer">
          ollama.com/download
          <ExternalLink size={11} aria-hidden="true" />
        </a>
        .
      </p>
    </div>
  );
}

function DownloadButton({ name, state, disabled, onDownload }: { name: string; state: ModelDownload | null; disabled: boolean; onDownload: () => void }) {
  if (state && !state.done) return <Bar label={`Downloading ${name}`} fraction={state.fraction} compact />;
  if (state?.done && !state.error) return <span className="lc-pc-installed">Downloaded</span>;
  return (
    <span className="lc-pc-download">
      {state?.error && <span className="lc-pc-error-inline" title={state.error}>Failed</span>}
      <button type="button" className="lc-pc-btn lc-pc-btn-small" onClick={onDownload} disabled={disabled} title={disabled ? 'Start Ollama first' : `Download ${name}`}>
        <Download size={12} aria-hidden="true" /> {state?.error ? 'Try again' : 'Download'}
      </button>
    </span>
  );
}

/** Any model from ollama.com/library by name: size and fit first, then a download. */
function AnyModel({ running, installs, installed, onDownload }: { running: boolean; installs: InstallsStatus | null; installed: string[]; onDownload: (name: string) => void }) {
  const [name, setName] = useState('');
  const [result, setResult] = useState<{ name: string; sizeGb: number; fit: ModelFit } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const check = async (e: FormEvent) => {
    e.preventDefault();
    const wanted = name.trim().toLowerCase();
    if (!wanted) return;
    setBusy(true);
    setResult(null);
    try {
      setResult(await systemApi.lookup(wanted));
      setError(null);
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  };
  const have = result && (installed.includes(result.name) || installed.includes(`${result.name}:latest`));
  return (
    <section className="lc-pc-panel" aria-labelledby="pc-any">
      <h2 id="pc-any" className="lc-pc-h2">
        Get any model
      </h2>
      <p className="lc-pc-text">
        Browse{' '}
        <a href="https://ollama.com/library" target="_blank" rel="noreferrer">
          ollama.com/library
          <ExternalLink size={11} aria-hidden="true" />
        </a>
        , then type the name here (with a size tag like <code>qwen3:14b</code> when there is one). Somnus checks how it would run on this PC before
        downloading.
      </p>
      <form className="lc-pc-any" onSubmit={(e) => void check(e)}>
        <input
          className="lc-pc-input"
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="e.g. qwen3:14b"
          aria-label="Model name"
          spellCheck={false}
          autoCapitalize="off"
        />
        <button type="submit" className="lc-pc-btn" disabled={busy || !name.trim()}>
          <Search size={13} aria-hidden="true" /> Check
        </button>
      </form>
      {error && <p className="lc-pc-error">{error}</p>}
      {result && (
        <div className="lc-pc-row">
          <div className="lc-pc-row-main">
            <span className="lc-pc-name">{result.name}</span>
            <span className="lc-pc-meta">{result.sizeGb} GB download</span>
          </div>
          <div className="lc-pc-row-side">
            <FitBadge fit={result.fit} />
            {have ? (
              <span className="lc-pc-installed">Installed</span>
            ) : (
              <>
                <DownloadButton name={result.name} state={installs?.models[result.name] ?? null} disabled={!running} onDownload={() => onDownload(result.name)} />
                <CopyCommand command={`ollama pull ${result.name}`} />
              </>
            )}
          </div>
        </div>
      )}
    </section>
  );
}

function Bar({ label, fraction, compact }: { label: string; fraction: number; compact?: boolean }) {
  const pct = Math.round(Math.max(0, Math.min(1, fraction)) * 100);
  return (
    <div className={clsx('lc-pc-progress', compact && 'is-compact')}>
      <span className="lc-pc-meta">
        {label} · {pct}%
      </span>
      <div className="lc-pc-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct} aria-label={label}>
        <div className="lc-pc-bar-fill" style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

function Card({ icon, title, value, detail }: { icon: ReactNode; title: string; value: string; detail: string }) {
  return (
    <article className="lc-pc-card">
      <header className="lc-pc-card-head">
        {icon}
        <span>{title}</span>
      </header>
      <p className="lc-pc-card-value">{value}</p>
      <p className="lc-pc-card-detail">{detail}</p>
    </article>
  );
}

function FitBadge({ fit }: { fit: ModelFit }) {
  return (
    <span className="lc-pc-badge" data-tone={FIT_TONE[fit]} title={FIT_LABEL[fit]}>
      {FIT_LABEL[fit]}
    </span>
  );
}

function CopyCommand({ command }: { command: string }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(command);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  };
  return (
    <button type="button" className="lc-pc-btn lc-pc-btn-small" onClick={() => void copy()} aria-label={`Copy command ${command}`}>
      {copied ? <Check size={12} aria-hidden="true" /> : <Copy size={12} aria-hidden="true" />}
      <code>{command}</code>
    </button>
  );
}
