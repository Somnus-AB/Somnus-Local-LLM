import { useEffect, useRef, useState } from 'react';
import { clsx } from 'clsx';
import { ArrowRight, Film, Play } from 'lucide-react';
import { useApp } from '../../state/store';
import { GUIDE_TOPICS, TOUR_FILE, formatClock, guideMediaUrl, type GuideTopic, type GuideVideo } from './guideTopics';
import '../../styles/guide.css';

/**
 * Guide: how every part of Somnus works, as short steps and tips plus the matching part of a video. Videos ship in
 * resources/guide and play from this PC (no internet needed).
 */

const SECTION_NAMES: Record<string, string> = {
  chat: 'Chat',
  code: 'Code',
  reinforce: 'Reinforce',
  train: 'Train',
  library: 'Library (RAG)',
  pc: 'This PC',
};

export default function GuideView() {
  const [topicId, setTopicId] = useState(GUIDE_TOPICS[0].id);
  const topic = GUIDE_TOPICS.find((t) => t.id === topicId) ?? GUIDE_TOPICS[0];

  return (
    <div className="lc-guide">
      <header className="lc-guide-head">
        <h1 className="lc-guide-title">Guide</h1>
        <p className="lc-guide-lede">
          How everything in Somnus works, step by step. Pick a topic; most have a short video. The videos play from this PC, no internet
          needed.
        </p>
      </header>

      <div className="lc-guide-body">
        <nav className="lc-guide-topics" aria-label="Guide topics">
          {GUIDE_TOPICS.map((t, i) => (
            <button
              key={t.id}
              type="button"
              className={clsx('lc-guide-topic', t.id === topic.id && 'is-active')}
              aria-current={t.id === topic.id ? 'true' : undefined}
              onClick={() => setTopicId(t.id)}
            >
              <span className="lc-guide-topic-num">{String(i + 1).padStart(2, '0')}</span>
              <span className="lc-guide-topic-name">{t.title}</span>
              {t.video && <Film size={13} className="lc-guide-topic-film" aria-label="has a video" />}
            </button>
          ))}
          <button type="button" className="lc-guide-topic lc-guide-tour" onClick={() => setTopicId('__tour')}>
            <Play size={13} />
            <span className="lc-guide-topic-name">Watch the full tour</span>
          </button>
        </nav>

        {topicId === '__tour' ? <FullTour /> : <TopicDetail key={topic.id} topic={topic} />}
      </div>
    </div>
  );
}

function TopicDetail({ topic }: { topic: GuideTopic }) {
  const setSection = useApp((s) => s.setSection);
  return (
    <article className="lc-guide-detail" aria-labelledby="lc-guide-topic-title">
      <h2 id="lc-guide-topic-title" className="lc-guide-h2">
        {topic.title}
      </h2>
      <p className="lc-guide-summary">{topic.summary}</p>

      {topic.video && <ChapterPlayer video={topic.video} label={topic.title} />}

      <h3 className="lc-guide-h3">Steps</h3>
      <ol className="lc-guide-steps">
        {topic.steps.map((s) => (
          <li key={s}>{s}</li>
        ))}
      </ol>

      {topic.tips.length > 0 && (
        <>
          <h3 className="lc-guide-h3">Good to know</h3>
          <ul className="lc-guide-tips">
            {topic.tips.map((s) => (
              <li key={s}>{s}</li>
            ))}
          </ul>
        </>
      )}

      {topic.open && (
        <button type="button" className="lc-btn lc-btn-primary lc-guide-open" onClick={() => setSection(topic.open!)}>
          Open {SECTION_NAMES[topic.open] ?? topic.open} <ArrowRight size={14} />
        </button>
      )}
    </article>
  );
}

/** Plays one chapter of a video: starts at `start`, pauses at `end`. "Replay" jumps back to the start. */
function ChapterPlayer({ video, label }: { video: GuideVideo; label: string }) {
  const ref = useRef<HTMLVideoElement>(null);
  const [error, setError] = useState(false);
  const [ended, setEnded] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const onTime = () => {
      if (video.end !== null && el.currentTime >= video.end) {
        el.pause();
        setEnded(true);
      }
    };
    const onPlay = () => {
      // Clicking play after the chapter ended (or seeking outside it) starts the chapter again.
      if (video.end !== null && (el.currentTime >= video.end - 0.05 || el.currentTime < video.start - 1)) el.currentTime = video.start;
      setEnded(false);
    };
    el.addEventListener('timeupdate', onTime);
    el.addEventListener('play', onPlay);
    return () => {
      el.removeEventListener('timeupdate', onTime);
      el.removeEventListener('play', onPlay);
    };
  }, [video]);

  const replay = () => {
    const el = ref.current;
    if (!el) return;
    el.currentTime = video.start;
    setEnded(false);
    void el.play().catch(() => {});
  };

  if (error) {
    return <p className="lc-guide-novideo">The video for this topic is not installed with this copy of Somnus. The steps below cover the same.</p>;
  }
  return (
    <figure className="lc-guide-video">
      <video
        ref={ref}
        src={`${guideMediaUrl(video.file)}#t=${video.start}`}
        controls
        preload="metadata"
        playsInline
        aria-label={`Video: ${label}`}
        onError={() => setError(true)}
      />
      <figcaption className="lc-guide-video-caption">
        <span>
          {formatClock(video.start)} to {video.end === null ? 'the end' : formatClock(video.end)} of the tour (no sound)
        </span>
        {ended && (
          <button type="button" className="lc-btn lc-btn-sm" onClick={replay}>
            <Play size={12} /> Replay
          </button>
        )}
      </figcaption>
    </figure>
  );
}

function FullTour() {
  return (
    <article className="lc-guide-detail" aria-labelledby="lc-guide-tour-title">
      <h2 id="lc-guide-tour-title" className="lc-guide-h2">
        The full tour
      </h2>
      <p className="lc-guide-summary">Every section of Somnus in under four minutes.</p>
      <ChapterPlayer video={{ file: TOUR_FILE, start: 0, end: null }} label="Somnus tour" />
      <h3 className="lc-guide-h3">Chapters</h3>
      <ul className="lc-guide-tips">
        {GUIDE_TOPICS.filter((t) => t.video?.file === TOUR_FILE).map((t) => (
          <li key={t.id}>
            {formatClock(t.video!.start)} · {t.title}
          </li>
        ))}
      </ul>
    </article>
  );
}
