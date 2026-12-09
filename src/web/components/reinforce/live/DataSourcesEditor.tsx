import { clsx } from 'clsx';
import { Plus, X } from 'lucide-react';
import type { LiveDataSource, LiveHistorySource } from '../../../../shared/reinforce';
import { FolderField } from '../FolderField';
import { DecimalInput, Switch } from './liveParts';
import {
  DATA_SOURCE_LIMITS,
  HISTORY_LIMITS,
  addCatalogueSource,
  addDataSource,
  addHistorySource,
  cadenceLabel,
  catalogueChoices,
  cleanSourceId,
  fieldsToText,
  removeDataSource,
  removeHistorySource,
  textToFields,
  updateDataSource,
  updateHistorySource,
} from './dataSourcesLogic';

export interface DataSourcesEditorProps {
  sources: readonly LiveDataSource[];
  onChange: (sources: LiveDataSource[]) => void;
  disabled?: boolean;
  /** id prefix for the inputs (forms with several editors) */
  idPrefix?: string;
}

/**
 * Extra data sources of a LIVE run (§21.1): one card per source — id, label, kind, URL, cadence, the http options
 * (JSON path, fields) or the rss options (items, sentiment), a note and an on / off switch — plus "Add from catalogue"
 * (one pick adds a key-less entry) and a blank custom source.
 */
export function DataSourcesEditor({ sources, onChange, disabled, idPrefix = 'lc-rl-ds' }: DataSourcesEditorProps) {
  const choices = catalogueChoices(sources);
  const full = sources.length >= DATA_SOURCE_LIMITS.maxSources;
  const fid = (id: string, field: string) => `${idPrefix}-${id}-${field}`;
  return (
    <div className="lc-rl-ds-editor" data-testid="data-sources-editor">
      {sources.length === 0 ? (
        <p className="lc-rl-empty lc-rl-ds-empty">
          No extra data yet. Pick a key-less source from the catalogue (Binance, OKX, Coinbase, Fear &amp; Greed, news) or
          add any http JSON / RSS URL — the latest value lands in every observation under <code>context.&lt;id&gt;</code>.
        </p>
      ) : (
        <ol className="lc-rl-ds-list">
          {sources.map((s, i) => {
            const off = s.enabled === false;
            return (
              <li key={s.id} className={clsx('lc-rl-ds-row', off && 'is-off', s.kind === 'rss' && 'is-rss')} data-testid="data-source-row">
                <div className="lc-rl-ds-head">
                  <Switch
                    id={fid(s.id, 'enabled')}
                    checked={!off}
                    label={`Poll ${s.label || s.id}`}
                    disabled={disabled}
                    onChange={(enabled) => onChange(updateDataSource(sources, s.id, { enabled }))}
                  />
                  <input
                    id={fid(s.id, 'id')}
                    className="lc-input lc-rl-ds-id"
                    value={s.id}
                    maxLength={DATA_SOURCE_LIMITS.idChars}
                    placeholder="id"
                    aria-label={`Data source ${i + 1} id`}
                    spellCheck={false}
                    disabled={disabled}
                    onChange={(e) => onChange(updateDataSource(sources, s.id, { id: cleanSourceId(e.target.value, s.id) }))}
                  />
                  <input
                    id={fid(s.id, 'label')}
                    className="lc-input lc-rl-ds-label"
                    value={s.label}
                    maxLength={DATA_SOURCE_LIMITS.labelChars}
                    placeholder="Label"
                    aria-label={`Data source ${i + 1} label`}
                    disabled={disabled}
                    onChange={(e) => onChange(updateDataSource(sources, s.id, { label: e.target.value }))}
                  />
                  <select
                    id={fid(s.id, 'kind')}
                    className="lc-input lc-rl-ds-kind"
                    value={s.kind}
                    aria-label={`Data source ${i + 1} kind`}
                    disabled={disabled}
                    onChange={(e) => onChange(updateDataSource(sources, s.id, { kind: e.target.value === 'rss' ? 'rss' : 'http' }))}
                  >
                    <option value="http">http JSON</option>
                    <option value="rss">RSS / Atom</option>
                  </select>
                  <button
                    type="button"
                    className="lc-icon-btn lc-rl-ds-remove"
                    onClick={() => onChange(removeDataSource(sources, s.id))}
                    aria-label={`Remove data source ${i + 1}`}
                    title="Remove source"
                    disabled={disabled}
                  >
                    <X size={14} aria-hidden="true" />
                  </button>
                </div>
                <input
                  id={fid(s.id, 'url')}
                  className="lc-input lc-rl-ds-url"
                  value={s.url}
                  maxLength={DATA_SOURCE_LIMITS.urlChars}
                  placeholder={s.kind === 'rss' ? 'https://example.com/feed.xml' : 'https://api.example.com/ticker?symbol=BTCUSDT'}
                  aria-label={`Data source ${i + 1} URL`}
                  spellCheck={false}
                  autoComplete="off"
                  disabled={disabled}
                  onChange={(e) => onChange(updateDataSource(sources, s.id, { url: e.target.value }))}
                />
                <div className="lc-rl-ds-opts">
                  <label className="lc-rl-ds-opt" htmlFor={fid(s.id, 'every')}>
                    <span className="lc-rl-mini-label">Every (s)</span>
                    <DecimalInput
                      id={fid(s.id, 'every')}
                      integer
                      value={s.everySeconds}
                      min={DATA_SOURCE_LIMITS.minEverySeconds}
                      max={DATA_SOURCE_LIMITS.maxEverySeconds}
                      disabled={disabled}
                      onChange={(v) => v !== null && onChange(updateDataSource(sources, s.id, { everySeconds: v }))}
                    />
                  </label>
                  {s.kind === 'rss' ? (
                    <>
                      <label className="lc-rl-ds-opt" htmlFor={fid(s.id, 'items')}>
                        <span className="lc-rl-mini-label">Headlines</span>
                        <DecimalInput
                          id={fid(s.id, 'items')}
                          integer
                          allowEmpty
                          placeholder={String(DATA_SOURCE_LIMITS.defaultItems)}
                          value={s.maxItems ?? null}
                          min={DATA_SOURCE_LIMITS.minItems}
                          max={DATA_SOURCE_LIMITS.maxItems}
                          disabled={disabled}
                          onChange={(maxItems) => onChange(updateDataSource(sources, s.id, { maxItems }))}
                        />
                      </label>
                      <div className="lc-rl-ds-opt lc-rl-ds-switch">
                        <Switch
                          id={fid(s.id, 'sentiment')}
                          checked={s.sentiment === true}
                          label="Rate the headlines with the judge model"
                          disabled={disabled}
                          onChange={(sentiment) => onChange(updateDataSource(sources, s.id, { sentiment }))}
                        />
                        <span className="lc-rl-ds-switch-text">Sentiment (−1 … +1) and a one-line summary by the judge model</span>
                      </div>
                    </>
                  ) : (
                    <>
                      <label className="lc-rl-ds-opt" htmlFor={fid(s.id, 'path')}>
                        <span className="lc-rl-mini-label">JSON path</span>
                        <input
                          id={fid(s.id, 'path')}
                          className="lc-input lc-rl-ds-mono"
                          value={s.jsonPath ?? ''}
                          maxLength={DATA_SOURCE_LIMITS.jsonPathChars}
                          placeholder="whole body, e.g. data.0"
                          spellCheck={false}
                          disabled={disabled}
                          onChange={(e) => onChange(updateDataSource(sources, s.id, { jsonPath: e.target.value.trim() || null }))}
                        />
                      </label>
                      <label className="lc-rl-ds-opt lc-rl-ds-opt-wide" htmlFor={fid(s.id, 'fields')}>
                        <span className="lc-rl-mini-label">Keep fields</span>
                        <input
                          id={fid(s.id, 'fields')}
                          className="lc-input lc-rl-ds-mono"
                          defaultValue={fieldsToText(s.fields)}
                          key={`${s.id}:${fieldsToText(s.fields)}`}
                          placeholder="all, e.g. lastPrice, volume"
                          spellCheck={false}
                          disabled={disabled}
                          onBlur={(e) => {
                            const fields = textToFields(e.target.value);
                            if (fieldsToText(fields) !== fieldsToText(s.fields)) onChange(updateDataSource(sources, s.id, { fields }));
                          }}
                        />
                      </label>
                    </>
                  )}
                </div>
                <input
                  id={fid(s.id, 'note')}
                  className="lc-input lc-rl-ds-note"
                  value={s.note ?? ''}
                  maxLength={DATA_SOURCE_LIMITS.noteChars}
                  placeholder="What it is for (shown to the policy builder)"
                  aria-label={`Data source ${i + 1} note`}
                  disabled={disabled}
                  onChange={(e) => onChange(updateDataSource(sources, s.id, { note: e.target.value || null }))}
                />
                <span className="lc-rl-ds-meta">
                  <code>context.{s.id}</code>
                  {s.everySeconds > 0 ? ` · ${cadenceLabel(s.everySeconds)}` : ''}
                </span>
              </li>
            );
          })}
        </ol>
      )}
      <div className="lc-rl-rule-actions lc-rl-ds-actions">
        <select
          className="lc-input lc-rl-ds-picker"
          value=""
          aria-label="Add a data source from the catalogue"
          disabled={disabled || full || choices.length === 0}
          onChange={(e) => {
            if (e.target.value) onChange(addCatalogueSource(sources, e.target.value));
          }}
        >
          <option value="">{choices.length ? 'Add from catalogue…' : 'Catalogue added'}</option>
          {choices.map((c) => (
            <option key={c.id} value={c.id}>
              {c.label} · {cadenceLabel(c.everySeconds)}
            </option>
          ))}
        </select>
        <button type="button" className="lc-btn lc-btn-mono lc-rl-add" onClick={() => onChange(addDataSource(sources))} disabled={disabled || full}>
          <Plus size={12} aria-hidden="true" />
          Add custom
        </button>
        <span className="lc-rl-rule-count">
          {sources.length} / {DATA_SOURCE_LIMITS.maxSources}
        </span>
      </div>
    </div>
  );
}

export interface HistoryEditorProps {
  sources: readonly LiveHistorySource[];
  onChange: (sources: LiveHistorySource[]) => void;
  disabled?: boolean;
  idPrefix?: string;
}

/** Old data of a LIVE run (§21.2): folders / files of past episodes or bets, each with an id and a note. */
export function HistoryEditor({ sources, onChange, disabled, idPrefix = 'lc-rl-hist' }: HistoryEditorProps) {
  const full = sources.length >= HISTORY_LIMITS.maxSources;
  return (
    <div className="lc-rl-ds-editor" data-testid="history-editor">
      {sources.length === 0 ? (
        <p className="lc-rl-empty lc-rl-ds-empty">
          No old data yet. Point the run at folders or files of past rounds or bets — it measures them for the starting
          point (which signals tell, how the price is calibrated) before the first policy is written.
        </p>
      ) : (
        <ol className="lc-rl-ds-list">
          {sources.map((h, i) => (
            <li key={h.id} className="lc-rl-ds-row is-history" data-testid="history-row">
              <div className="lc-rl-ds-head">
                <input
                  id={`${idPrefix}-${h.id}-id`}
                  className="lc-input lc-rl-ds-id"
                  value={h.id}
                  maxLength={HISTORY_LIMITS.idChars}
                  placeholder="id"
                  aria-label={`Old data ${i + 1} id`}
                  spellCheck={false}
                  disabled={disabled}
                  onChange={(e) => onChange(updateHistorySource(sources, h.id, { id: cleanSourceId(e.target.value, h.id) }))}
                />
                <div className={clsx('lc-rl-ds-path', disabled && 'is-disabled')}>
                  <FolderField id={`${idPrefix}-${h.id}-path`} value={h.path} onChange={(path) => onChange(updateHistorySource(sources, h.id, { path }))} />
                </div>
                <button
                  type="button"
                  className="lc-icon-btn lc-rl-ds-remove"
                  onClick={() => onChange(removeHistorySource(sources, h.id))}
                  aria-label={`Remove old data ${i + 1}`}
                  title="Remove"
                  disabled={disabled}
                >
                  <X size={14} aria-hidden="true" />
                </button>
              </div>
              <input
                id={`${idPrefix}-${h.id}-note`}
                className="lc-input lc-rl-ds-note"
                value={h.note ?? ''}
                maxLength={HISTORY_LIMITS.noteChars}
                placeholder="What it holds, in your words — e.g. 608 July rounds as JSONL, one file per day"
                aria-label={`Old data ${i + 1} note`}
                disabled={disabled}
                onChange={(e) => onChange(updateHistorySource(sources, h.id, { note: e.target.value || null }))}
              />
            </li>
          ))}
        </ol>
      )}
      <div className="lc-rl-rule-actions lc-rl-ds-actions">
        <button type="button" className="lc-btn lc-btn-mono lc-rl-add" onClick={() => onChange(addHistorySource(sources))} disabled={disabled || full}>
          <Plus size={12} aria-hidden="true" />
          Add folder or file
        </button>
        <span className="lc-rl-rule-count">
          {sources.length} / {HISTORY_LIMITS.maxSources}
        </span>
      </div>
    </div>
  );
}
