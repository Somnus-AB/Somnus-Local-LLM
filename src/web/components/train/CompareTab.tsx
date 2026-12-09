import { useId, useMemo, useState, type CSSProperties } from 'react';
import { clsx } from 'clsx';
import { formatDuration } from '../../lib/format';
import { useApp } from '../../state/store';
import { COMPARE_MAX_MODELS, toggleCompareModel, useTraining } from '../../state/trainingStore';
import { chatWithModel } from './JobDetail';
import { EmptyNote, Field, OllamaModelSelect, ProgressBar, useNow } from './TrainUi';
import { compareAverages, compareWins, formatScore, parsePromptList } from './trainLogic';

/** COMPARE: 2–3 Ollama models on an eval dataset or ad-hoc prompts, side by side with judge scores. */

const MAX_PROMPTS = 50;

export default function CompareTab() {
  const compare = useTraining((s) => s.compare);
  const datasets = useTraining((s) => s.datasets);
  const jobs = useTraining((s) => s.jobs);
  const models = useApp((s) => s.models);
  const [filter, setFilter] = useState('');
  const promptsId = useId();
  const datasetId = useId();
  const judgeId = useId();
  const now = useNow(1000, compare.running);

  const usable = useMemo(() => models.filter((m) => m.capabilities.completion), [models]);
  const trained = useMemo(() => {
    const names = new Set<string>();
    for (const j of jobs) {
      if (!j.outputModel) continue;
      const found = usable.find((m) => m.name === j.outputModel || m.name === `${j.outputModel}:latest`);
      if (found) names.add(found.name);
    }
    return [...names];
  }, [jobs, usable]);
  const visible = useMemo(() => {
    const q = filter.trim().toLowerCase();
    return q ? usable.filter((m) => m.name.toLowerCase().includes(q)) : usable;
  }, [usable, filter]);

  const prompts = useMemo(() => parsePromptList(compare.promptsText), [compare.promptsText]);
  const evalDatasets = datasets.filter((d) => d.examples > 0);
  const selectedDataset = evalDatasets.find((d) => d.id === compare.datasetId) ?? null;

  const problems: string[] = [];
  if (compare.models.length < 2) problems.push(`Pick ${compare.models.length === 0 ? 'two or three models' : 'one more model'}.`);
  if (compare.source === 'prompts') {
    if (prompts.length === 0) problems.push('Write at least one prompt.');
    else if (prompts.length > MAX_PROMPTS) problems.push(`Use at most ${MAX_PROMPTS} prompts per comparison.`);
  } else if (!selectedDataset) {
    problems.push('Pick a dataset with examples.');
  }
  const canRun = problems.length === 0 && !compare.running;
  const setCompare = useTraining.getState().setCompare;
  const toggle = (name: string) => setCompare({ models: toggleCompareModel(compare.models, name) });
  const promptCount = compare.source === 'prompts' ? prompts.length : Math.min(selectedDataset?.examples ?? 0, 40);

  return (
    <div className="lc-tr-page lc-tr-compare">
      <header className="lc-tr-page-head">
        <div>
          <div className="lc-eyebrow">Compare</div>
          <h2 className="lc-display lc-tr-page-title">Test it.</h2>
          <p className="lc-tr-page-lede">
            Run the same prompts through two or three models — your trained model next to its base or a bigger model — and let a
            judge score every answer.
          </p>
        </div>
      </header>

      <div className="lc-tr-compare-setup">
        <section className="lc-tr-card" aria-label="Models">
          <div className="lc-tr-card-head">
            <span className="lc-eyebrow">Models</span>
            <span className="lc-tr-muted lc-mono">
              {compare.models.length} / {COMPARE_MAX_MODELS}
            </span>
            <span className="lc-tr-spacer" />
            {compare.models.length > 0 && (
              <button type="button" className="lc-tr-textbtn" onClick={() => setCompare({ models: [] })}>
                Clear
              </button>
            )}
          </div>
          {compare.models.length > 0 && (
            <ol className="lc-tr-cmp-selected">
              {compare.models.map((m, i) => (
                <li key={m}>
                  <span className="lc-hud-label" data-active="">
                    {String.fromCharCode(65 + i)}
                  </span>
                  <span className="lc-mono">{m}</span>
                  {!usable.some((x) => x.name === m) && <span className="lc-tr-tag" data-tone="warn">not installed</span>}
                  <span className="lc-tr-spacer" />
                  <button type="button" className="lc-icon-btn lc-icon-btn-xs" onClick={() => toggle(m)} aria-label={`Remove ${m}`}>
                    ×
                  </button>
                </li>
              ))}
            </ol>
          )}
          {trained.length > 0 && (
            <div className="lc-tr-cmp-chips">
              <span className="lc-eyebrow">Your trained models</span>
              <div className="lc-tr-chiprow">
                {trained.map((name) => (
                  <ModelChip key={name} name={name} selected={compare.models.includes(name)} full={compare.models.length >= COMPARE_MAX_MODELS} onToggle={toggle} />
                ))}
              </div>
            </div>
          )}
          <input
            className="lc-input"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter installed models"
            aria-label="Filter installed models"
            spellCheck={false}
          />
          {usable.length === 0 ? (
            <EmptyNote>No Ollama models found — is Ollama running?</EmptyNote>
          ) : (
            <div className="lc-tr-chiprow lc-tr-cmp-models">
              {visible.map((m) => (
                <ModelChip
                  key={m.name}
                  name={m.name}
                  meta={m.isCloud ? 'cloud' : m.parameterSize}
                  selected={compare.models.includes(m.name)}
                  full={compare.models.length >= COMPARE_MAX_MODELS}
                  onToggle={toggle}
                />
              ))}
              {visible.length === 0 && <span className="lc-tr-muted">No matching models.</span>}
            </div>
          )}
        </section>

        <section className="lc-tr-card lc-tr-stack" aria-label="Prompts">
          <div className="lc-tr-card-head">
            <span className="lc-eyebrow">Prompts</span>
            <span className="lc-tr-spacer" />
            <div className="lc-tr-seg" role="radiogroup" aria-label="Prompt source">
              {(['prompts', 'dataset'] as const).map((src) => (
                <button
                  key={src}
                  type="button"
                  role="radio"
                  aria-checked={compare.source === src}
                  className={clsx('lc-tr-seg-btn', compare.source === src && 'is-active')}
                  onClick={() => setCompare({ source: src })}
                >
                  {src === 'prompts' ? 'Ad-hoc prompts' : 'Eval dataset'}
                </button>
              ))}
            </div>
          </div>
          {compare.source === 'prompts' ? (
            <Field
              label="Prompts"
              htmlFor={promptsId}
              hint={`${prompts.length} prompt${prompts.length === 1 ? '' : 's'} — one per line, or separate multi-line prompts with a line containing only ---`}
            >
              <textarea
                id={promptsId}
                className="lc-input"
                rows={8}
                value={compare.promptsText}
                onChange={(e) => setCompare({ promptsText: e.target.value })}
                placeholder={'Write a SQL query that returns the 5 customers with the highest total order value.\nExplain the difference between a LEFT JOIN and an INNER JOIN.'}
              />
            </Field>
          ) : (
            <Field label="Dataset" htmlFor={datasetId} hint="Uses the dataset's prompts (up to the server's limit) — its answers serve as references for the judge.">
              <select
                id={datasetId}
                className="lc-input lc-select lc-tr-select"
                value={compare.datasetId ?? ''}
                onChange={(e) => setCompare({ datasetId: e.target.value || null })}
              >
                <option value="">{evalDatasets.length === 0 ? 'No datasets with examples' : 'Choose a dataset'}</option>
                {evalDatasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} · {d.examples.toLocaleString()} examples
                  </option>
                ))}
              </select>
            </Field>
          )}
          <Field label="Judge" htmlFor={judgeId} help="Scores each answer 0–100. A strong model gives much more reliable scores; without a judge you only see the answers.">
            <OllamaModelSelect
              id={judgeId}
              value={compare.judgeModel}
              onChange={(name) => setCompare({ judgeModel: name })}
              models={models}
              allowEmpty
              emptyLabel="No judge — answers only"
            />
          </Field>
          <div className="lc-tr-cmp-run">
            {problems.length > 0 && !compare.running && <span className="lc-tr-muted">{problems[0]}</span>}
            <span className="lc-tr-spacer" />
            {compare.results && !compare.running && (
              <button type="button" className="lc-btn lc-btn-ghost" onClick={() => useTraining.getState().clearCompareResults()}>
                Clear results
              </button>
            )}
            <button
              type="button"
              className="lc-btn lc-btn-primary lc-btn-lg lc-tr-arrowbtn"
              disabled={!canRun}
              onClick={() => void useTraining.getState().runCompare(prompts)}
            >
              {compare.running ? 'Comparing…' : 'Run comparison →'}
            </button>
          </div>
        </section>
      </div>

      {compare.running && (
        <section className="lc-tr-runstate" role="status">
          <div className="lc-tr-runstate-row">
            <span className="lc-tr-runstate-phase">
              Running {promptCount || 'the'} prompt{promptCount === 1 ? '' : 's'} on {compare.models.length} models
              {compare.judgeModel ? ', then judging' : ''}
            </span>
            <span className="lc-tr-spacer" />
            <span className="lc-mono lc-tr-muted">
              {formatDuration(Math.floor(Math.max(0, now - (compare.startedAt ?? now)) / 1000) * 1000 || 1000)}
            </span>
            <button type="button" className="lc-tr-textbtn" onClick={() => useTraining.getState().clearCompareResults()}>
              Discard
            </button>
          </div>
          <ProgressBar value={null} label="Comparison running" />
          <p className="lc-tr-note">Models run one after another so each gets the GPU to itself — larger models take longer.</p>
        </section>
      )}

      {compare.error && (
        <div className="lc-tr-banner is-error" role="alert">
          {compare.error}
        </div>
      )}

      {compare.results && <CompareResults />}
    </div>
  );
}

function ModelChip({
  name,
  meta,
  selected,
  full,
  onToggle,
}: {
  name: string;
  meta?: string;
  selected: boolean;
  full: boolean;
  onToggle: (name: string) => void;
}) {
  return (
    <button
      type="button"
      className={clsx('lc-tr-modelchip', selected && 'is-selected')}
      aria-pressed={selected}
      disabled={!selected && full}
      onClick={() => onToggle(name)}
      title={!selected && full ? `Up to ${COMPARE_MAX_MODELS} models` : name}
    >
      <span className="lc-mono">{name}</span>
      {meta && <span className="lc-tr-modelchip-meta">{meta}</span>}
    </button>
  );
}

function CompareResults() {
  const results = useTraining((s) => s.compare.results);
  const models = useTraining((s) => s.compare.resultModels);
  const [expanded, setExpanded] = useState(false);
  const averages = useMemo(() => compareAverages(results ?? [], models), [results, models]);
  const wins = useMemo(() => compareWins(results ?? [], models), [results, models]);
  if (!results) return null;
  const scored = models.some((m) => averages[m] !== null);
  const bestAvg = scored ? Math.max(...models.map((m) => averages[m] ?? -Infinity)) : null;
  const cols = { '--lc-tr-cols': String(Math.max(1, models.length)) } as CSSProperties;

  return (
    <section className="lc-tr-section" aria-label="Results">
      <div className="lc-tr-section-head">
        <span className="lc-eyebrow">Results</span>
        <span className="lc-tr-muted">
          {results.length} prompt{results.length === 1 ? '' : 's'}
          {!scored && ' · no judge scores'}
        </span>
        <span className="lc-tr-spacer" />
        <button type="button" className="lc-tr-textbtn" onClick={() => setExpanded((v) => !v)}>
          {expanded ? 'Collapse answers' : 'Expand answers'}
        </button>
      </div>

      <div className="lc-tr-cmp-summary" style={cols}>
        {models.map((m, i) => {
          const avg = averages[m];
          const best = scored && avg !== null && avg === bestAvg;
          return (
            <div key={m} className={clsx('lc-tr-cmp-model', best && 'is-best')}>
              <div className="lc-tr-cmp-model-head">
                <span className="lc-hud-label" data-active={best ? '' : undefined}>
                  {String.fromCharCode(65 + i)}
                </span>
                <span className="lc-mono lc-tr-cmp-model-name" title={m}>
                  {m}
                </span>
              </div>
              <div className="lc-tr-cmp-model-score">
                <span className="lc-tr-cmp-avg">{avg !== null ? formatScore(avg) : '—'}</span>
                <span className="lc-tr-muted">avg score</span>
              </div>
              <span className="lc-tr-evalbars-track" aria-hidden="true">
                <span className="lc-tr-evalbars-fill" style={{ width: `${Math.min(100, Math.max(0, avg ?? 0))}%` }} />
              </span>
              <div className="lc-tr-cmp-model-foot">
                <span className="lc-tr-muted lc-mono">
                  {wins[m] ?? 0} win{(wins[m] ?? 0) === 1 ? '' : 's'}
                </span>
                <span className="lc-tr-spacer" />
                <button type="button" className="lc-tr-textbtn" onClick={() => void chatWithModel(m)}>
                  Chat →
                </button>
              </div>
            </div>
          );
        })}
      </div>

      {results.length === 0 ? (
        <EmptyNote>The comparison returned no prompts.</EmptyNote>
      ) : (
        <ol className="lc-tr-cmp-rows">
          {results.map((r, i) => {
            const scores = r.outputs.filter((o) => models.includes(o.model) && typeof o.score === 'number').map((o) => o.score as number);
            const top = scores.length > 0 ? Math.max(...scores) : null;
            return (
              <li key={i} className="lc-tr-cmp-row">
                <div className="lc-tr-cmp-prompt">
                  <span className="lc-hud-label">#{i + 1}</span>
                  <div className="lc-tr-cmp-prompt-text">{r.prompt}</div>
                </div>
                <div className="lc-tr-cmp-cols" style={cols}>
                  {models.map((m, k) => {
                    const o = r.outputs.find((x) => x.model === m);
                    const best = top !== null && o?.score === top && scores.length > 1;
                    return (
                      <div key={m} className={clsx('lc-tr-cmp-cell', best && 'is-best')}>
                        <div className="lc-tr-cmp-cell-head">
                          <span className="lc-hud-label">{String.fromCharCode(65 + k)}</span>
                          <span className="lc-mono lc-tr-cmp-cell-model" title={m}>
                            {m}
                          </span>
                          <span className="lc-tr-spacer" />
                          {o && typeof o.score === 'number' && <span className="lc-tr-scorechip">{formatScore(o.score, 0)}</span>}
                        </div>
                        <div className={clsx('lc-tr-cmp-text', !expanded && 'is-clamped')}>
                          {o?.text ? o.text : <span className="lc-tr-muted">(no output)</span>}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </li>
            );
          })}
        </ol>
      )}
    </section>
  );
}
