import { useState } from 'react';
import type { TrainingEnvStatus } from '../../../shared/training';
import { useApp } from '../../state/store';
import { selectActiveJobCount, useTraining } from '../../state/trainingStore';
import { HudRing, Horizon, Starfield } from './brandParts';
import { JobRow } from './JobsTab';
import { ConfirmModal, EmptyNote, LogConsole, Stat, StatusChip, useNow } from './TrainUi';
import { METHODS, objectiveFromTopic, type StatusTone } from './trainLogic';

/** OVERVIEW: hero with "Become the best at …", environment card, method cards, recent jobs. */
export default function OverviewTab() {
  const activeJobs = useTraining(selectActiveJobCount);
  const setTab = useTraining((s) => s.setTab);

  return (
    <div className="lc-tr-overview">
      <section className="lc-tr-hero">
        <div className="lc-tr-hero-bg" aria-hidden="true">
          <Starfield density={0.7} />
          <Horizon />
        </div>
        <div className="lc-tr-hero-copy">
          <div className="lc-eyebrow">Your data. Your model.</div>
          <h1 className="lc-display lc-tr-hero-title">
            <span>Train it.</span>
            <span>Test it.</span>
            <strong>Own it.</strong>
          </h1>
          <p className="lc-tr-hero-lede">
            Turn documents, conversations and public datasets into models that run in Ollama on this machine — from an
            instant specialization to rounds of reinforcement learning on your GPU.
          </p>
          <BecomeBestInput />
        </div>
        <div className="lc-tr-hero-ring">
          <HudRing
            size={380}
            spinning={activeJobs > 0}
            labels={[
              { id: 'datasets', label: 'Data', onClick: () => setTab('datasets') },
              { id: 'jobs', label: 'Train', active: activeJobs > 0, onClick: () => setTab('jobs') },
              { id: 'compare', label: 'Test', onClick: () => setTab('compare') },
              { id: 'own', label: 'Own', onClick: () => useTraining.getState().openWizard() },
            ]}
          />
        </div>
      </section>

      <div className="lc-tr-overview-grid">
        <EnvCard />
        <RecentJobs />
      </div>

      <MethodCards />
    </div>
  );
}

function BecomeBestInput() {
  const [topic, setTopic] = useState('');
  const submit = () => {
    const t = topic.trim();
    useTraining.getState().openWizard({ method: 'rl', ...(t ? { objective: objectiveFromTopic(t) } : {}) });
  };
  return (
    <form
      className="lc-tr-best"
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
    >
      <label htmlFor="lc-tr-best-input" className="lc-tr-best-prefix">
        Become the best at
      </label>
      <input
        id="lc-tr-best-input"
        className="lc-tr-best-input"
        value={topic}
        onChange={(e) => setTopic(e.target.value)}
        placeholder="writing PostgreSQL queries"
        autoComplete="off"
        spellCheck={false}
        maxLength={300}
      />
      <button type="submit" className="lc-tr-best-go" aria-label="Start the Become the best wizard" title="Start →">
        →
      </button>
    </form>
  );
}

function envStatus(env: TrainingEnvStatus | null, loaded: boolean): { tone: StatusTone | 'warning'; label: string } {
  if (!env) return { tone: 'muted', label: loaded ? 'Unknown' : 'Checking' };
  if (env.setupRunning) return { tone: 'running', label: 'Setting up' };
  if (env.ready) return { tone: 'ok', label: 'Ready' };
  if (env.venv.exists) return { tone: 'warning', label: 'Incomplete' };
  return { tone: 'muted', label: 'Not set up' };
}

function deviceLabel(device: TrainingEnvStatus['device']): string {
  switch (device) {
    case 'rocm':
      return 'AMD ROCm';
    case 'cuda':
      return 'NVIDIA CUDA';
    case 'cpu':
      return 'CPU';
    default:
      return '—';
  }
}

export function EnvCard() {
  const env = useTraining((s) => s.env);
  const envBusy = useTraining((s) => s.envBusy);
  const envLog = useTraining((s) => s.envLog);
  const loaded = useTraining((s) => s.loaded);
  const settingsDevice = useApp((s) => s.settings?.trainingDevice ?? 'auto');
  const [device, setDevice] = useState<'auto' | 'gpu' | 'cpu' | null>(null);
  const [confirm, setConfirm] = useState(false);
  const chosen = device ?? settingsDevice;
  const setupRunning = !!env?.setupRunning || envBusy === 'setup';
  const status = envStatus(env, loaded);
  const packages = env ? Object.entries(env.packages) : [];
  const checkedAgo = useNow(30_000);

  return (
    <section className="lc-tr-card lc-tr-env" aria-label="Training environment">
      <header className="lc-tr-card-head">
        <span className="lc-eyebrow">Training environment</span>
        <StatusChip tone={status.tone}>{status.label}</StatusChip>
        <span className="lc-tr-spacer" />
        <button
          type="button"
          className="lc-tr-textbtn"
          onClick={() => void useTraining.getState().refreshEnv()}
          disabled={!!envBusy || setupRunning}
          title={env ? `Checked ${Math.max(0, Math.round((checkedAgo - env.checkedAt) / 60000))} min ago` : undefined}
        >
          {envBusy === 'refresh' ? 'Checking…' : 'Refresh'}
        </button>
      </header>

      {env ? (
        <>
          <div className="lc-tr-stats">
            <Stat label="Device" value={deviceLabel(env.device)} />
            <Stat label="GPU" value={env.gpuName ?? '—'} title={env.gpuName ?? undefined} />
            <Stat label="VRAM" value={env.gpuMemoryGb !== null ? `${Math.round(env.gpuMemoryGb * 10) / 10} GB` : '—'} />
            <Stat
              label="Python"
              value={env.venv.pythonVersion ?? (env.python.found && env.python.version ? `${env.python.version} (system)` : '—')}
              title={env.venv.exists ? env.venv.path : (env.python.path ?? undefined)}
            />
            <Stat label="Disk free" value={env.diskFreeGb !== null ? `${Math.round(env.diskFreeGb)} GB` : '—'} />
            <Stat label="GGUF converter" value={env.converter.available ? 'Installed' : '—'} title={env.converter.path ?? undefined} />
          </div>
          {packages.length > 0 && (
            <div className="lc-tr-pkgs" aria-label="Python packages">
              {packages.map(([name, version]) => (
                <span
                  key={name}
                  className="lc-tr-pkg"
                  data-ok={version ? 'true' : 'false'}
                  title={version ? `${name} ${version}` : `${name} is not installed`}
                >
                  <span>{name}</span>
                  <span className="lc-tr-pkg-ver">{version ?? '—'}</span>
                </span>
              ))}
            </div>
          )}
          {env.issues.length > 0 && (
            <ul className="lc-tr-issues">
              {env.issues.map((issue, i) => (
                <li key={i}>{issue}</li>
              ))}
            </ul>
          )}
        </>
      ) : (
        <div className="lc-tr-muted lc-tr-env-empty">
          {loaded ? "Couldn't read the environment status. Try Refresh." : 'Checking Python, PyTorch and your GPU…'}
        </div>
      )}

      <div className="lc-tr-env-actions">
        <label className="lc-eyebrow" htmlFor="lc-tr-env-device">
          Device
        </label>
        <select
          id="lc-tr-env-device"
          className="lc-input lc-select lc-tr-select"
          value={chosen}
          onChange={(e) => setDevice(e.target.value as 'auto' | 'gpu' | 'cpu')}
          disabled={setupRunning}
        >
          <option value="auto">Auto — GPU when available</option>
          <option value="gpu">GPU — AMD ROCm / NVIDIA CUDA</option>
          <option value="cpu">CPU only</option>
        </select>
        <button
          type="button"
          className="lc-btn lc-btn-primary lc-tr-arrowbtn"
          onClick={() => setConfirm(true)}
          disabled={setupRunning || !!envBusy}
        >
          {setupRunning ? 'Setting up…' : env?.ready ? 'Repair / update environment →' : 'Set up training environment →'}
        </button>
      </div>
      <p className="lc-tr-note">
        Downloads roughly 5–8 GB (a private Python 3.12, PyTorch, transformers, llama.cpp's converter) and needs about 15 GB
        of free disk. Expect 15–45 minutes. Everything goes into Somnus's data folder — nothing is installed
        system-wide, and re-running skips finished steps.
      </p>

      {(setupRunning || envLog.length > 0) && (
        <LogConsole text={envLog} label="Setup log" live={setupRunning} emptyText="Waiting for output…" height={240} />
      )}

      <ConfirmModal
        open={confirm}
        title="Set up the training environment?"
        confirmLabel="Start setup"
        onCancel={() => setConfirm(false)}
        onConfirm={async () => {
          setConfirm(false);
          await useTraining.getState().setupEnv(chosen);
        }}
        message={
          <>
            <p>This installs, inside Somnus's data folder:</p>
            <ul className="lc-tr-list">
              <li>uv and a private Python 3.12 (no admin rights needed)</li>
              <li>
                PyTorch for{' '}
                {chosen === 'cpu' ? 'the CPU' : 'your GPU (AMD ROCm wheels on Windows, CUDA on NVIDIA; CPU as a fallback)'}
              </li>
              <li>transformers, peft, trl, datasets, accelerate — and Unsloth when it installs cleanly</li>
              <li>llama.cpp's GGUF converter (git clone)</li>
            </ul>
            <p>
              <strong>≈ 5–8 GB download · ≈ 15 GB disk · 15–45 min.</strong> You can keep using the app; the log streams
              live on this page.
            </p>
          </>
        }
      />
    </section>
  );
}

function RecentJobs() {
  const jobs = useTraining((s) => s.jobs);
  const loaded = useTraining((s) => s.loaded);
  const now = useNow(5000);
  const recent = jobs.slice(0, 5);
  return (
    <section className="lc-tr-card lc-tr-recent" aria-label="Recent jobs">
      <header className="lc-tr-card-head">
        <span className="lc-eyebrow">Recent jobs</span>
        <span className="lc-tr-spacer" />
        <button type="button" className="lc-tr-textbtn" onClick={() => useTraining.getState().openJob(null)}>
          All jobs →
        </button>
      </header>
      {recent.length === 0 ? (
        <EmptyNote
          action={
            <button
              type="button"
              className="lc-btn lc-tr-arrowbtn"
              onClick={() => useTraining.getState().openWizard({ method: 'modelfile' })}
            >
              Specialize a model →
            </button>
          }
        >
          {loaded ? 'No training jobs yet. Specialize takes about a minute and needs no GPU.' : 'Loading jobs…'}
        </EmptyNote>
      ) : (
        <ul className="lc-tr-joblist">
          {recent.map((job) => (
            <JobRow key={job.id} job={job} now={now} compact />
          ))}
        </ul>
      )}
    </section>
  );
}

function MethodCards() {
  const env = useTraining((s) => s.env);
  return (
    <section className="lc-tr-methods" aria-label="Training methods">
      <div className="lc-tr-section-head">
        <span className="lc-eyebrow">Three ways to train</span>
      </div>
      <div className="lc-tr-methods-grid">
        {METHODS.map((m) => (
          <article key={m.method} className="lc-tr-method">
            <div className="lc-tr-method-top">
              <span className="lc-hud-label">{m.index}</span>
              <span className="lc-tr-method-tag">{m.tagline}</span>
            </div>
            <h3 className="lc-tr-method-title">{m.title}</h3>
            <p className="lc-tr-method-desc">{m.description}</p>
            <dl className="lc-tr-method-notes">
              <dt>Time</dt>
              <dd>{m.time}</dd>
              <dt>Hardware</dt>
              <dd>{m.hardware}</dd>
            </dl>
            {m.needsEnv && env && !env.ready && (
              <div className="lc-tr-method-warn">Needs the training environment — set it up above first.</div>
            )}
            <button
              type="button"
              className="lc-btn lc-tr-arrowbtn lc-tr-method-cta"
              onClick={() => useTraining.getState().openWizard({ method: m.method })}
            >
              Start →
            </button>
          </article>
        ))}
      </div>
    </section>
  );
}
