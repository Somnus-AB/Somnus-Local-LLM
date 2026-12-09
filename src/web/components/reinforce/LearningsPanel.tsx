import type { ReinforceKind } from '../../../shared/reinforce';

/** Lessons the run has learned so far (merged into .localclaude/LEARNINGS.md by the engine). */
export function LearningsPanel({ learnings, kind = 'goal' }: { learnings: string[]; kind?: ReinforceKind }) {
  const source = kind === 'live' ? 'improvement cycle' : 'iteration';
  return (
    <section className="lc-rf-card lc-rf-learnings" aria-label="Learnings">
      <header className="lc-rf-card-head">
        <span className="lc-rf-eyebrow">Learnings</span>
        <span className="lc-rf-card-meta">{learnings.length}</span>
      </header>
      {learnings.length === 0 ? (
        <p className="lc-rf-muted">
          Lessons appear after each {source}&apos;s reflection. They are saved to <code>.localclaude/LEARNINGS.md</code>{' '}
          and every Code session in this folder reads them.
        </p>
      ) : (
        <>
          <ol className="lc-rf-learning-list">
            {learnings.map((lesson, i) => (
              <li key={`${i}:${lesson}`}>
                <span className="lc-rf-learning-n" aria-hidden="true">
                  {String(i + 1).padStart(2, '0')}
                </span>
                <span>{lesson}</span>
              </li>
            ))}
          </ol>
          <p className="lc-rf-footnote">
            Saved to <code>.localclaude/LEARNINGS.md</code>. Every Code session in this folder reads them.
          </p>
        </>
      )}
    </section>
  );
}
