import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { clsx } from 'clsx';
import type { BaseModelCatalog, BaseModelOption, HfModelHit } from '../../../shared/training';
import { trainingApi } from '../../api/trainingApi';
import { errorMessage } from '../../lib/format';
import { EmptyNote } from './TrainUi';
import {
  AUTO_BASE,
  fallbackCatalog,
  findBaseOption,
  formatParamsB,
  hitParamsB,
  isAutoBase,
  isHfRepoId,
  isInstructModel,
  optionFit,
  parseParamsB,
  rankHfModels,
  resolveAutoBase,
  vramFit,
  type FitLevel,
} from './trainLogic';

/**
 * Base model picker for LoRA / RL jobs (SPEC-PHASE3.md §9.2): Auto, recommended cards with fit badges, "Recommend for
 * me", installed-Ollama matches, not-trainable explanations and a Hugging Face search.
 */

export interface BaseFacts {
  gated: boolean | null;
  paramsB: number | null;
}

export interface BaseModelPickerProps {
  /** Hugging Face repo id or `auto` */
  value: string;
  onSelect(id: string, facts: BaseFacts): void;
  catalog: BaseModelCatalog | null;
  loading: boolean;
  error: string | null;
  onReload(): void;
  /** VRAM from the environment status, used when the catalog is unavailable */
  vramGb: number | null;
  tokenSet: boolean;
}

function factsOf(option: BaseModelOption): BaseFacts {
  return { gated: option.gated, paramsB: option.paramsB };
}

export function FitBadge({ level, label }: { level: FitLevel; label: string }) {
  return (
    <span className="lc-tr-fit" data-level={level}>
      {label}
    </span>
  );
}

export default function BaseModelPicker({ value, onSelect, catalog, loading, error, onReload, vramGb, tokenSet }: BaseModelPickerProps) {
  const offline = !catalog && !loading;
  const effective = useMemo(() => catalog ?? fallbackCatalog(vramGb), [catalog, vramGb]);
  const vram = effective.gpuMemoryGb ?? vramGb;
  const auto = isAutoBase(value);
  const autoPick = resolveAutoBase(catalog ?? effective, vram);
  const autoOption = findBaseOption(effective, autoPick.id);
  const selected = auto ? null : findBaseOption(effective, value);
  const recommended = effective.options.filter((o) => o.recommended);
  const others = effective.options.filter((o) => !o.recommended);
  const [showOthers, setShowOthers] = useState(() => !!selected && !selected.recommended);
  const matches = effective.options.filter((o) => o.installedOllamaMatch);

  useEffect(() => {
    if (selected && !selected.recommended) setShowOthers(true);
  }, [selected]);

  const recommend = () => {
    const id = effective.recommendedId ?? autoPick.id;
    const option = findBaseOption(effective, id);
    onSelect(id, option ? factsOf(option) : { gated: false, paramsB: autoPick.paramsB });
  };

  return (
    <div className="lc-tr-basepick">
      <div className="lc-tr-basepick-head">
        <div>
          <div className="lc-eyebrow">Base model</div>
          <p className="lc-tr-note">
            Small instruct models (0.5–4 B) train quickly and fit {vram ? `your ${Math.round(vram)} GB` : 'a 20 GB'} GPU. VRAM
            estimates assume bf16 LoRA with a 2,048-token sequence and gradient checkpointing.
          </p>
        </div>
        <div className="lc-tr-basepick-actions">
          <button type="button" className="lc-btn lc-tr-arrowbtn" onClick={recommend} disabled={loading && !catalog}>
            Recommend for me →
          </button>
          <button type="button" className="lc-tr-textbtn" onClick={onReload} disabled={loading}>
            {loading ? 'Checking…' : 'Reload'}
          </button>
        </div>
      </div>

      {offline && (
        <div className="lc-tr-banner is-warn" role="status">
          Couldn't load the model catalog{error ? ` (${error})` : ''}. Showing the built-in list — availability and download
          state aren't verified.{' '}
          <button type="button" className="lc-tr-textbtn" onClick={onReload}>
            Retry
          </button>
        </div>
      )}

      <button
        type="button"
        role="radio"
        aria-checked={auto}
        className={clsx('lc-tr-basecard lc-tr-basecard-auto', auto && 'is-selected')}
        onClick={() => onSelect(AUTO_BASE, { gated: null, paramsB: null })}
      >
        <span className="lc-tr-basecard-top">
          <span className="lc-hud-label" data-active={auto ? '' : undefined}>
            Auto
          </span>
          <span className="lc-tr-basecard-label">Pick the best fit when the job starts</span>
          <span className="lc-tr-spacer" />
          {autoOption && <FitBadge {...optionFit(autoOption, vram)} />}
        </span>
        <span className="lc-tr-basecard-notes">
          {loading && !catalog ? (
            'Checking your GPU and the Hugging Face catalog…'
          ) : (
            <>
              Currently <strong>{autoPick.label}</strong> <span className="lc-mono">({autoPick.id})</span> — the largest recommended
              ungated model that fits with 20 % headroom.
            </>
          )}
        </span>
      </button>

      <div className="lc-tr-section-head">
        <span className="lc-eyebrow">Recommended</span>
        {vram ? <span className="lc-tr-muted">for {Math.round(vram)} GB of VRAM</span> : <span className="lc-tr-muted">GPU memory unknown</span>}
      </div>
      {loading && !catalog ? (
        <div className="lc-tr-basegrid" aria-busy="true">
          {[0, 1, 2].map((i) => (
            <div key={i} className="lc-tr-basecard is-skeleton" />
          ))}
        </div>
      ) : recommended.length === 0 ? (
        <EmptyNote>No recommended models fit this machine — pick a small model below or search Hugging Face.</EmptyNote>
      ) : (
        <div className="lc-tr-basegrid" role="radiogroup" aria-label="Recommended base models">
          {recommended.map((o) => (
            <OptionCard
              key={o.id}
              option={o}
              selected={!auto && selected?.id === o.id}
              vram={vram}
              tokenSet={tokenSet}
              isPick={o.id === effective.recommendedId}
              onSelect={() => onSelect(o.id, factsOf(o))}
            />
          ))}
        </div>
      )}

      {others.length > 0 && (
        <div className="lc-tr-subsection">
          <button type="button" className="lc-tr-textbtn" onClick={() => setShowOthers((s) => !s)} aria-expanded={showOthers}>
            {showOthers ? '− Hide' : '+ Show'} {others.length} more model{others.length === 1 ? '' : 's'}
          </button>
          {showOthers && (
            <div className="lc-tr-basegrid" role="radiogroup" aria-label="More base models">
              {others.map((o) => (
                <OptionCard
                  key={o.id}
                  option={o}
                  selected={!auto && selected?.id === o.id}
                  vram={vram}
                  tokenSet={tokenSet}
                  isPick={false}
                  onSelect={() => onSelect(o.id, factsOf(o))}
                />
              ))}
            </div>
          )}
        </div>
      )}

      {(matches.length > 0 || effective.notTrainable.length > 0) && (
        <div className="lc-tr-subsection">
          <div className="lc-tr-section-head">
            <span className="lc-eyebrow">Your Ollama models</span>
          </div>
          <p className="lc-tr-note">
            Ollama models are quantized GGUF files and can't be trained directly — training starts from the original Hugging Face
            weights of the same model and imports the result back into Ollama.
          </p>
          <ul className="lc-tr-ollamamap">
            {matches.map((o) => {
              const isSel = !auto && selected?.id === o.id;
              return (
                <li key={`m-${o.id}`}>
                  <span className="lc-mono lc-tr-ollamamap-from">{o.installedOllamaMatch}</span>
                  <span className="lc-tr-ollamamap-arrow" aria-hidden="true">
                    →
                  </span>
                  <span className="lc-mono lc-tr-ollamamap-to">{o.id}</span>
                  <FitBadge {...optionFit(o, vram)} />
                  <span className="lc-tr-spacer" />
                  <button type="button" className="lc-tr-textbtn" onClick={() => onSelect(o.id, factsOf(o))} disabled={isSel}>
                    {isSel ? 'Selected' : 'Train this →'}
                  </button>
                </li>
              );
            })}
            {effective.notTrainable.map((n) => {
              const suggestion = n.suggestedId ? findBaseOption(effective, n.suggestedId) : null;
              const suggestedId = n.suggestedId;
              return (
                <li key={`n-${n.ollamaModel}`} className="is-nottrainable">
                  <span className="lc-mono lc-tr-ollamamap-from">{n.ollamaModel}</span>
                  <span className="lc-tr-ollamamap-reason">{n.reason}</span>
                  <span className="lc-tr-spacer" />
                  {suggestedId && (
                    <button
                      type="button"
                      className="lc-tr-textbtn"
                      onClick={() =>
                        onSelect(suggestedId, suggestion ? factsOf(suggestion) : { gated: null, paramsB: parseParamsB(suggestedId) })
                      }
                    >
                      Use {suggestion?.label ?? suggestedId} →
                    </button>
                  )}
                </li>
              );
            })}
          </ul>
          {effective.suggestedTeachers.length > 0 && (
            <p className="lc-tr-note">
              Too large to fine-tune here, but strong teachers and judges: <span className="lc-mono">{effective.suggestedTeachers.join(', ')}</span>
            </p>
          )}
        </div>
      )}

      <HfSearch value={value} vram={vram} tokenSet={tokenSet} catalog={effective} onSelect={onSelect} />
    </div>
  );
}

function OptionCard({
  option,
  selected,
  vram,
  tokenSet,
  isPick,
  onSelect,
}: {
  option: BaseModelOption;
  selected: boolean;
  vram: number | null;
  tokenSet: boolean;
  isPick: boolean;
  onSelect: () => void;
}) {
  const fit = optionFit(option, vram);
  return (
    <button
      type="button"
      role="radio"
      aria-checked={selected}
      className={clsx('lc-tr-basecard', selected && 'is-selected', fit.level === 'too-big' && 'is-dim')}
      onClick={onSelect}
      title={option.id}
    >
      <span className="lc-tr-basecard-top">
        <span className="lc-tr-basecard-label">{option.label}</span>
        {isPick && (
          <span className="lc-hud-label" data-active="">
            Pick
          </span>
        )}
        <span className="lc-tr-spacer" />
        <FitBadge {...fit} />
      </span>
      <span className="lc-tr-basecard-id lc-mono">{option.id}</span>
      <span className="lc-tr-basecard-tags">
        <span className="lc-tr-tag">{formatParamsB(option.paramsB)}</span>
        {option.contextLength ? <span className="lc-tr-tag">{Math.round(option.contextLength / 1024)}k ctx</span> : null}
        {option.license && <span className="lc-tr-tag">{option.license}</span>}
        {option.gated && (
          <span className="lc-tr-tag" data-tone={tokenSet ? undefined : 'warn'}>
            {tokenSet ? 'Gated · token set' : 'Gated · needs token'}
          </span>
        )}
        {option.downloaded && (
          <span className="lc-tr-tag" data-tone="ok">
            Downloaded
          </span>
        )}
        {option.installedOllamaMatch && <span className="lc-tr-tag">= {option.installedOllamaMatch}</span>}
      </span>
      {option.notes && <span className="lc-tr-basecard-notes">{option.notes}</span>}
    </button>
  );
}

function compact(n: number): string {
  if (!Number.isFinite(n)) return '0';
  if (n >= 1e6) return `${Math.round(n / 1e5) / 10}M`;
  if (n >= 1e3) return `${Math.round(n / 100) / 10}k`;
  return String(n);
}

function HfSearch({
  value,
  vram,
  tokenSet,
  catalog,
  onSelect,
}: {
  value: string;
  vram: number | null;
  tokenSet: boolean;
  catalog: BaseModelCatalog;
  onSelect(id: string, facts: BaseFacts): void;
}) {
  const searchId = useId();
  const repoId = useId();
  const [query, setQuery] = useState('');
  const [hits, setHits] = useState<HfModelHit[] | null>(null);
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [manual, setManual] = useState('');
  const requestRef = useRef(0);

  useEffect(() => {
    const q = query.trim();
    if (q.length < 2) {
      requestRef.current++;
      setHits(null);
      setSearching(false);
      setError(null);
      return;
    }
    const request = ++requestRef.current;
    setSearching(true);
    const timer = window.setTimeout(async () => {
      try {
        const result = await trainingApi.searchHfModels(q);
        if (request !== requestRef.current) return;
        setHits(Array.isArray(result) ? rankHfModels(result, vram) : []);
        setError(null);
      } catch (err) {
        if (request === requestRef.current) setError(errorMessage(err));
      } finally {
        if (request === requestRef.current) setSearching(false);
      }
    }, 400);
    return () => window.clearTimeout(timer);
  }, [query, vram]);

  const custom = !isAutoBase(value) && !!value && !findBaseOption(catalog, value);
  const manualId = manual.trim();

  return (
    <div className="lc-tr-subsection">
      <div className="lc-tr-section-head">
        <span className="lc-eyebrow">Search Hugging Face</span>
        <span className="lc-tr-muted">Text-generation models, most downloaded first; models that fit are listed first.</span>
      </div>
      <input
        id={searchId}
        className="lc-input"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder="qwen coder, llama 3.2, smollm, phi…"
        aria-label="Search Hugging Face models"
        spellCheck={false}
        autoComplete="off"
      />
      {(searching || error || hits) && (
        <div className="lc-tr-hits" aria-busy={searching}>
          {error ? (
            <div className="lc-tr-banner is-error">{error}</div>
          ) : searching && !hits ? (
            <div className="lc-tr-muted">Searching the Hub…</div>
          ) : hits && hits.length === 0 ? (
            <div className="lc-tr-muted">No models found.</div>
          ) : (
            hits?.map((h) => {
              const params = hitParamsB(h);
              const fit = vramFit(params, vram);
              const isSel = value.toLowerCase() === h.id.toLowerCase();
              return (
                <button
                  key={h.id}
                  type="button"
                  className={clsx('lc-tr-hit', isSel && 'is-active', fit.level === 'too-big' && 'is-dim')}
                  onClick={() => onSelect(h.id, { gated: h.gated, paramsB: params })}
                >
                  <span className="lc-tr-hit-top">
                    <span className="lc-tr-hit-id lc-mono">{h.id}</span>
                    {h.sizeHint && <span className="lc-tr-tag">{h.sizeHint}</span>}
                    {!isInstructModel(h.id) && <span className="lc-tr-tag">base</span>}
                    {h.gated && (
                      <span className="lc-tr-tag" data-tone={tokenSet ? undefined : 'warn'}>
                        {tokenSet ? 'Gated' : 'Gated · needs token'}
                      </span>
                    )}
                    <span className="lc-tr-spacer" />
                    <FitBadge {...fit} />
                    <span className="lc-tr-muted lc-mono">
                      ↓ {compact(h.downloads)} · ♥ {compact(h.likes)}
                    </span>
                  </span>
                </button>
              );
            })
          )}
        </div>
      )}
      <div className="lc-tr-inline">
        <input
          id={repoId}
          className="lc-input lc-mono"
          value={manual}
          onChange={(e) => setManual(e.target.value)}
          placeholder="or enter a repo id, e.g. Qwen/Qwen3-1.7B"
          aria-label="Hugging Face repo id"
          spellCheck={false}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && isHfRepoId(manualId)) {
              e.preventDefault();
              onSelect(manualId, { gated: null, paramsB: parseParamsB(manualId) });
            }
          }}
        />
        <button
          type="button"
          className="lc-btn"
          disabled={!isHfRepoId(manualId)}
          onClick={() => onSelect(manualId, { gated: null, paramsB: parseParamsB(manualId) })}
        >
          Use
        </button>
      </div>
      {custom && (
        <div className="lc-tr-basepick-custom">
          <span className="lc-hud-label" data-active="">
            Selected
          </span>
          <span className="lc-mono">{value}</span>
          <FitBadge {...vramFit(parseParamsB(value), vram)} />
          {!isInstructModel(value) && <span className="lc-tr-muted">Not an instruct/chat model — expect weaker chat behaviour.</span>}
        </div>
      )}
    </div>
  );
}
