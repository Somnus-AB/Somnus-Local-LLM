import { useReinforce } from '../../state/reinforceStore';
import type { ReinforceKind } from '../../../shared/reinforce';

interface KindCard {
  kind: ReinforceKind;
  n: string;
  name: string;
  title: string;
  lead: string;
  points: string[];
  cta: string;
}

const CARDS: readonly KindCard[] = [
  {
    kind: 'goal',
    n: '01',
    name: 'Goal',
    title: 'Build & improve a project',
    lead: 'Tests, browser, score. Point it at a folder, describe the result, and it iterates until the checks pass.',
    points: ['Plan → build → test → learn, every iteration', 'Scored by commands, HTTP, browser and a judge', 'Git checkpoint per iteration, regressions rolled back'],
    cta: 'New goal run',
  },
  {
    kind: 'live',
    n: '02',
    name: 'Live',
    title: 'Learn from live data',
    lead: 'Data every X seconds. You define the + and −, it writes a policy, scores every step and keeps improving it.',
    points: ['Stream, poll a command or URL, tail a file, or replay', 'Champion vs challenger, validated on held-out data', 'Shadow mode by default: actions are only logged'],
    cta: 'New live run',
  },
];

/** Step-line glyph (goal) or reward bars (live) drawn in the card corner. */
function KindGlyph({ kind }: { kind: ReinforceKind }) {
  if (kind === 'goal') {
    return (
      <svg className="lc-rf-kind-glyph" viewBox="0 0 96 40" aria-hidden="true" focusable="false">
        <line x1="0" y1="8" x2="96" y2="8" className="is-target" />
        <path d="M2 36 H22 V28 H44 V20 H62 V14 H94" className="is-line" />
        <circle cx="22" cy="28" r="2.4" />
        <circle cx="44" cy="20" r="2.4" />
        <circle cx="62" cy="14" r="2.4" />
      </svg>
    );
  }
  const bars = [6, -4, 9, 5, -7, 11, 8, -3, 13, 10, 15, -5, 12];
  return (
    <svg className="lc-rf-kind-glyph" viewBox="0 0 96 40" aria-hidden="true" focusable="false">
      <line x1="0" y1="20" x2="96" y2="20" className="is-axis" />
      {bars.map((v, i) => (
        <rect
          key={i}
          x={2 + i * 7.2}
          y={v > 0 ? 20 - v : 20}
          width="4"
          height={Math.abs(v)}
          className={v > 0 ? 'is-up' : 'is-down'}
        />
      ))}
    </svg>
  );
}

/** ADVANCED SETUP kind chooser: GOAL (build & improve a project) or LIVE (learn from streaming data). */
export function KindChooser() {
  const hasDraft = useReinforce((s) => !!s.draft && !s.draft.editingRunId && s.draft.config.goal.trim() !== '');

  return (
    <section className="lc-rf-kinds" id="lc-rf-kinds" aria-labelledby="lc-rf-kinds-title">
      <div className="lc-rf-kinds-head">
        <span id="lc-rf-kinds-title" className="lc-rf-eyebrow">
          Advanced setup · choose a kind
        </span>
      </div>
      <div className="lc-rf-kinds-grid">
        {CARDS.map((card) => (
          <button
            key={card.kind}
            type="button"
            className="lc-rf-kind"
            data-kind={card.kind}
            onClick={() => useReinforce.getState().startNewRun(card.kind)}
          >
            <span className="lc-rf-kind-top">
              <span className="lc-rf-kind-n">{card.n}</span>
              <span className="lc-rf-kind-name">{card.name}</span>
              <KindGlyph kind={card.kind} />
            </span>
            <span className="lc-rf-kind-title">{card.title}</span>
            <span className="lc-rf-kind-lead">{card.lead}</span>
            <span className="lc-rf-kind-points">
              {card.points.map((p) => (
                <span key={p} className="lc-rf-kind-point">
                  {p}
                </span>
              ))}
            </span>
            <span className="lc-rf-kind-cta">
              {card.kind === 'goal' && hasDraft ? 'Continue draft' : card.cta}
              <span className="lc-rf-arrow" aria-hidden="true" />
            </span>
          </button>
        ))}
      </div>
    </section>
  );
}
