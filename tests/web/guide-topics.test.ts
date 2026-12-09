import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { GUIDE_TOPICS, TOUR_FILE, formatClock } from '../../src/web/components/guide/guideTopics';

const GUIDE_DIR = path.resolve(__dirname, '..', '..', 'resources', 'guide');

describe('Guide topics', () => {
  it('have unique ids, steps, and videos that exist with sensible chapters', () => {
    const ids = GUIDE_TOPICS.map((t) => t.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const t of GUIDE_TOPICS) {
      expect(t.steps.length, t.id).toBeGreaterThan(1);
      if (!t.video) continue;
      expect(t.video.file, t.id).toMatch(/^[a-z0-9][a-z0-9-]{0,80}\.(webm|mp4)$/);
      expect(fs.existsSync(path.join(GUIDE_DIR, t.video.file)), t.video.file).toBe(true);
      expect(t.video.start, t.id).toBeGreaterThanOrEqual(0);
      if (t.video.end !== null) expect(t.video.end, t.id).toBeGreaterThan(t.video.start);
    }
  });

  it('tour chapters follow each other without gaps or overlaps', () => {
    const chapters = GUIDE_TOPICS.flatMap((t) => (t.video?.file === TOUR_FILE ? [t.video] : []));
    for (let i = 1; i < chapters.length; i++) expect(chapters[i].start).toBe(chapters[i - 1].end);
    expect(chapters[0].start).toBe(0);
    expect(chapters[chapters.length - 1].end).toBeNull();
  });

  it('formats clock times', () => {
    expect(formatClock(0)).toBe('0:00');
    expect(formatClock(87)).toBe('1:27');
  });
});
