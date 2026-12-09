import { clsx } from 'clsx';
import type { LiveConfig, LiveRunState } from '../../../../shared/reinforce';
import { cadenceLabel, dataSourceRows, dataSourceStatusClass, sentimentLabel, sentimentTone } from './dataSourcesLogic';

export interface DataSourcesCardProps {
  cfg: LiveConfig;
  live: Pick<LiveRunState, 'dataSourceStates'> | null;
  now: number;
}

/**
 * Dashboard card (§21.1): every extra data source with its status chip, when it last updated, the latest value's
 * preview and — for news — the judge model's rating and summary. Read from `run.live.dataSourceStates`.
 */
export function DataSourcesCard({ cfg, live, now }: DataSourcesCardProps) {
  const rows = dataSourceRows(cfg.dataSources, live?.dataSourceStates, now);
  const polling = rows.filter((r) => r.status !== 'off').length;
  return (
    <section className="lc-rl-card lc-rl-ds-card" aria-label="Data sources" data-testid="data-sources-card">
      <header className="lc-rl-card-head">
        <div className="lc-rl-card-titles">
          <span className="lc-eyebrow">Data sources</span>
          <span className="lc-rl-mono-faint">
            {polling} / {rows.length}
          </span>
        </div>
      </header>
      {rows.length === 0 ? (
        <p className="lc-rl-hint lc-rl-pad">No extra data sources — add some in SETTINGS → Data, or ask the run chat for more data.</p>
      ) : (
        <ul className="lc-rl-ds-cards">
          {rows.map((row) => {
            const tone = row.news ? sentimentTone(row.news.sentiment) : null;
            return (
              <li key={row.source.id} className={clsx('lc-rl-ds-item', `is-${row.status}`)} data-testid="data-source-item">
                <div className="lc-rl-ds-item-head">
                  <span className="lc-rl-ds-item-title" title={row.source.url || row.source.id}>
                    <strong>{row.source.label || row.source.id}</strong>
                    <code className="lc-rl-ds-item-id">context.{row.source.id}</code>
                  </span>
                  <span className={clsx('lc-rl-chip', row.status === 'off' ? 'is-feed-idle' : dataSourceStatusClass(row.status))} data-testid="data-source-status">
                    <span className="lc-rl-chip-dot" aria-hidden="true" />
                    {row.statusLabel}
                  </span>
                </div>
                <div className="lc-rl-ds-item-meta">
                  <span>{row.source.everySeconds > 0 ? cadenceLabel(row.source.everySeconds) : ''}</span>
                  <span title={row.state?.lastAt ? new Date(row.state.lastAt).toLocaleString() : undefined}>last update {row.ago}</span>
                </div>
                {row.news ? (
                  <div className="lc-rl-ds-news">
                    <span className={clsx('lc-rl-ds-sentiment', tone && `is-${tone}`)} data-testid="data-source-sentiment">
                      {sentimentLabel(row.news.sentiment)}
                    </span>
                    {row.news.summary ? (
                      <p className="lc-rl-ds-summary">{row.news.summary}</p>
                    ) : row.news.count !== null ? (
                      <p className="lc-rl-ds-summary is-faint">
                        {row.news.count} headline{row.news.count === 1 ? '' : 's'} kept
                      </p>
                    ) : null}
                    {row.news.topics.length > 0 && <span className="lc-rl-ds-topics">{row.news.topics.join(' · ')}</span>}
                  </div>
                ) : row.preview ? (
                  <pre className="lc-rl-ds-preview" title={row.preview}>
                    {row.preview}
                  </pre>
                ) : null}
                {row.error && (
                  <p className="lc-rl-ds-error" role="status">
                    {row.error}
                  </p>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
