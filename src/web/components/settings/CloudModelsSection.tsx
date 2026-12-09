import { useCallback, useEffect, useState } from 'react';
import { Cloud, KeyRound, Lock, LockOpen, Pencil, Plug, Plus, Trash2, TriangleAlert } from 'lucide-react';
import {
  PROVIDER_PRESETS,
  providerModelName,
  type ProviderAuth,
  type ProviderInput,
  type ProviderKind,
  type ProviderView,
} from '../../../shared/providers';
import { providersApi } from '../../api/providersApi';
import { useApp } from '../../state/store';
import '../../styles/cloud.css';

/**
 * Settings → Cloud models: the user's own API keys for Anthropic, Azure AI Foundry, OpenAI or any OpenAI-compatible
 * service. Their models then show up in every model picker as `@<id>/<model>`. No key ships with Somnus.
 */

function message(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

interface Draft {
  id: string;
  kind: ProviderKind;
  name: string;
  baseUrl: string;
  auth: ProviderAuth;
  apiVersion: string;
  models: string;
  contextLength: number;
  apiKey: string;
  help: string;
}

function draftFrom(p: ProviderView): Draft {
  return { id: p.id, kind: p.kind, name: p.name, baseUrl: p.baseUrl, auth: p.auth, apiVersion: p.apiVersion, models: p.models.join('\n'), contextLength: p.contextLength, apiKey: '', help: '' };
}

function inputFrom(d: Draft): ProviderInput {
  return {
    id: d.id.trim(),
    kind: d.kind,
    name: d.name.trim(),
    baseUrl: d.baseUrl.trim(),
    auth: d.auth,
    apiVersion: d.apiVersion.trim(),
    models: d.models.split(/[\s,]+/).filter(Boolean),
    contextLength: d.contextLength,
    ...(d.apiKey.trim() ? { apiKey: d.apiKey.trim() } : {}),
  };
}

export function CloudModelsSection() {
  const [providers, setProviders] = useState<ProviderView[] | null>(null);
  const [editing, setEditing] = useState<{ draft: Draft; existing: string | null } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      setProviders(await providersApi.list());
      setError(null);
    } catch (err) {
      setError(message(err));
    }
  }, []);
  useEffect(() => {
    void load();
  }, [load]);

  const changed = async () => {
    await load();
    await useApp.getState().refreshModels();
  };

  return (
    <div className="lc-cloud">
      <section className="lc-settings-section">
        <div className="lc-settings-section-head">
          <h3>Cloud models</h3>
        </div>
        <p className="lc-cloud-intro">
          Use models from Anthropic (Claude), Azure AI Foundry, OpenAI or any OpenAI-compatible service with <strong>your own API key</strong>.
          They appear in every model picker next to your local models, marked as cloud.
        </p>
        <p className="lc-cloud-warning">
          <TriangleAlert size={14} aria-hidden /> Messages, attached files, Library passages and tool results sent to a cloud model leave this PC
          and are handled and billed by that provider under their terms. Local models stay the default and keep everything on this PC.
        </p>
        {error && <p className="lc-cloud-error">{error}</p>}

        {providers && providers.length > 0 && (
          <ul className="lc-cloud-list">
            {providers.map((p) => (
              <ProviderCard key={p.id} p={p} onEdit={() => setEditing({ draft: draftFrom(p), existing: p.id })} onChange={changed} />
            ))}
          </ul>
        )}

        {editing ? (
          <ProviderForm
            // a new form per provider: its fields and saved id must never carry over to another provider
            key={`${editing.existing ?? 'new'}|${editing.draft.name}|${editing.draft.baseUrl}`}
            initial={editing.draft}
            existing={editing.existing}
            onCancel={() => {
              setEditing(null);
              // "Load models" may already have saved a new provider
              void changed();
            }}
            onSaved={async () => {
              setEditing(null);
              await changed();
            }}
          />
        ) : (
          <div className="lc-cloud-presets">
            <div className="lc-cloud-presets-label">
              <Plus size={13} aria-hidden /> Add a provider
            </div>
            {PROVIDER_PRESETS.map((preset) => (
              <button
                key={preset.label}
                type="button"
                className="lc-cloud-preset"
                onClick={() => {
                  const taken = new Set((providers ?? []).map((p) => p.id));
                  let id = preset.input.id;
                  for (let n = 2; taken.has(id); n++) id = `${preset.input.id}-${n}`;
                  setEditing({
                    draft: { ...preset.input, id, models: preset.input.models.join('\n'), apiKey: '', help: preset.help },
                    existing: null,
                  });
                }}
              >
                <span className="lc-cloud-preset-title">{preset.label}</span>
                <span className="lc-cloud-preset-desc">{preset.description}</span>
              </button>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}

function ProviderCard({ p, onEdit, onChange }: { p: ProviderView; onEdit: () => void; onChange: () => Promise<void> }) {
  const [busy, setBusy] = useState<string | null>(null);
  const [result, setResult] = useState<{ ok: boolean; message: string } | null>(null);
  const toast = useApp((s) => s.addToast);

  const test = async () => {
    setBusy('test');
    setResult(null);
    try {
      setResult(await providersApi.test(p.id));
    } catch (err) {
      setResult({ ok: false, message: message(err) });
    } finally {
      setBusy(null);
    }
  };
  const toggle = async () => {
    setBusy('toggle');
    try {
      await providersApi.update(p.id, { enabled: !p.enabled });
      await onChange();
    } catch (err) {
      toast('error', message(err));
    } finally {
      setBusy(null);
    }
  };
  const remove = async () => {
    if (!window.confirm(`Remove ${p.name} and its saved API key? Chats that use its models will ask you to pick another model.`)) return;
    try {
      await providersApi.remove(p.id);
      await onChange();
    } catch (err) {
      toast('error', message(err));
    }
  };

  return (
    <li className="lc-cloud-card" data-enabled={p.enabled || undefined}>
      <div className="lc-cloud-card-head">
        <Cloud size={15} aria-hidden />
        <span className="lc-cloud-card-name">{p.name}</span>
        <span className="lc-cloud-card-meta">
          {p.kind === 'anthropic' ? 'Anthropic API' : 'OpenAI-compatible'} · {p.baseUrl}
        </span>
      </div>
      <div className="lc-cloud-card-key">
        <KeyRound size={13} aria-hidden />
        {p.hasKey ? (
          <>
            Key saved (…{p.keyHint})
            {p.keyEncrypted ? (
              <span className="lc-cloud-badge" title="Encrypted with your operating system's key store">
                <Lock size={11} aria-hidden /> encrypted
              </span>
            ) : (
              <span className="lc-cloud-badge is-warn" title="Somnus runs outside the desktop app, so the key is stored as plain text in the data folder">
                <LockOpen size={11} aria-hidden /> not encrypted
              </span>
            )}
          </>
        ) : (
          'No key saved'
        )}
      </div>
      <div className="lc-cloud-models">
        {p.models.length === 0 ? (
          <span className="lc-cloud-card-meta">No models yet. Edit and click "Load models", or type model names.</span>
        ) : (
          p.models.map((m) => (
            <code key={m} title={`Shown in pickers as ${providerModelName(p.id, m)}`}>
              {m}
            </code>
          ))
        )}
      </div>
      {result && <p className={result.ok ? 'lc-cloud-ok' : 'lc-cloud-error'}>{result.message}</p>}
      <div className="lc-cloud-actions">
        <label className="lc-cloud-switch">
          <input type="checkbox" checked={p.enabled} onChange={() => void toggle()} disabled={busy !== null} /> Show in model pickers
        </label>
        <button type="button" className="lc-btn lc-btn-sm" onClick={() => void test()} disabled={busy !== null || p.models.length === 0} title="Sends one tiny message to the first model">
          <Plug size={12} aria-hidden /> {busy === 'test' ? 'Testing…' : 'Test'}
        </button>
        <button type="button" className="lc-btn lc-btn-sm" onClick={onEdit}>
          <Pencil size={12} aria-hidden /> Edit
        </button>
        <button type="button" className="lc-btn lc-btn-sm lc-lib-danger" onClick={() => void remove()} aria-label={`Remove ${p.name}`}>
          <Trash2 size={12} aria-hidden />
        </button>
      </div>
    </li>
  );
}

function ProviderForm({ initial, existing, onCancel, onSaved }: { initial: Draft; existing: string | null; onCancel: () => void; onSaved: () => Promise<void> }) {
  const [d, setD] = useState<Draft>(initial);
  const [savedId, setSavedId] = useState<string | null>(existing);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const set = <K extends keyof Draft>(k: K, v: Draft[K]) => setD((x) => ({ ...x, [k]: v }));

  const persist = async (): Promise<string> => {
    const input = inputFrom(d);
    const saved = savedId ? await providersApi.update(savedId, input) : await providersApi.create(input);
    setSavedId(saved.id);
    setD((x) => ({ ...x, apiKey: '' }));
    return saved.id;
  };

  const save = async () => {
    setBusy('save');
    setError(null);
    try {
      await persist();
      await onSaved();
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(null);
    }
  };

  const loadModels = async () => {
    setBusy('models');
    setError(null);
    try {
      const id = await persist();
      const { models } = await providersApi.models(id);
      if (models.length === 0) setError('The service listed no models. Type the model or deployment names yourself.');
      else {
        const have = new Set(d.models.split(/[\s,]+/).filter(Boolean));
        const merged = [...have, ...models.filter((m) => !have.has(m))];
        set('models', merged.join('\n'));
      }
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="lc-cloud-form">
      <h4>{existing ? `Edit ${initial.name}` : `Add ${initial.name}`}</h4>
      {d.help && <p className="lc-cloud-help">{d.help}</p>}
      <div className="lc-cloud-grid">
        <label>
          Name
          <input value={d.name} onChange={(e) => set('name', e.target.value)} maxLength={60} />
        </label>
        <label>
          Short name (used in model names)
          <input value={d.id} onChange={(e) => set('id', e.target.value.toLowerCase())} maxLength={31} disabled={!!existing} />
        </label>
        <label>
          API type
          <select value={d.kind} onChange={(e) => set('kind', e.target.value as ProviderKind)}>
            <option value="anthropic">Anthropic Messages API</option>
            <option value="openai">OpenAI-compatible (/chat/completions)</option>
          </select>
        </label>
        <label>
          Key header
          <select value={d.auth} onChange={(e) => set('auth', e.target.value as ProviderAuth)}>
            <option value="x-api-key">x-api-key (Anthropic)</option>
            <option value="api-key">api-key (Azure)</option>
            <option value="bearer">Authorization: Bearer (OpenAI and most others)</option>
          </select>
        </label>
        <label className="is-wide">
          Base URL
          <input value={d.baseUrl} onChange={(e) => set('baseUrl', e.target.value)} spellCheck={false} />
        </label>
        <label className="is-wide">
          API key {existing ? '(leave empty to keep the saved key)' : ''}
          <input type="password" value={d.apiKey} onChange={(e) => set('apiKey', e.target.value)} autoComplete="off" spellCheck={false} placeholder={existing ? '••••••••' : 'Paste your key'} />
        </label>
        <label>
          api-version (only older Azure endpoints)
          <input value={d.apiVersion} onChange={(e) => set('apiVersion', e.target.value)} placeholder="empty = none" spellCheck={false} />
        </label>
        <label>
          Context window (tokens)
          <input type="number" min={2048} step={1024} value={d.contextLength} onChange={(e) => set('contextLength', Number(e.target.value))} />
        </label>
        <label className="is-wide">
          Models (one per line; for Azure, your deployment names)
          <textarea value={d.models} onChange={(e) => set('models', e.target.value)} rows={4} spellCheck={false} />
        </label>
      </div>
      {error && <p className="lc-cloud-error">{error}</p>}
      <div className="lc-cloud-actions">
        <button type="button" className="lc-btn" onClick={() => void loadModels()} disabled={busy !== null} title="Saves, then asks the service which models your key can use">
          {busy === 'models' ? 'Loading…' : 'Load models'}
        </button>
        <span className="lc-cloud-spacer" />
        <button type="button" className="lc-btn" onClick={onCancel} disabled={busy !== null}>
          {savedId && !existing ? 'Close' : 'Cancel'}
        </button>
        <button type="button" className="lc-btn lc-btn-primary" onClick={() => void save()} disabled={busy !== null}>
          {busy === 'save' ? 'Saving…' : 'Save'}
        </button>
      </div>
    </div>
  );
}
