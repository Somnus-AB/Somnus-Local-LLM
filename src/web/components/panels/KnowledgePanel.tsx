import { BookOpen, Check, RefreshCw, Search, Sparkles, Trash2, X } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import type { Session } from '../../../shared/protocol';
import { knowledgeApi, type KnowledgeCard, type SkillInfo } from '../../api/knowledgeApi';
import { useApp } from '../../state/store';

/**
 * Skills & Knowledge panel (SPEC-PHASE3 §23.6): the skills this machine has (and which apps are missing), the cards
 * the agent knows, and the inbox of cards proposed from finished sessions (accept / reject). "Learn from this session"
 * runs the distillation on demand.
 */

type View = 'inbox' | 'known' | 'skills';

function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

export function KnowledgePanel({ session }: { session: Session | null }) {
  const inboxBadge = useApp((s) => s.knowledgeInbox);
  const setKnowledgeInbox = useApp((s) => s.setKnowledgeInbox);
  const addToast = useApp((s) => s.addToast);
  const workspace = session?.workspace ?? null;

  const [view, setView] = useState<View>('inbox');
  const [inbox, setInbox] = useState<KnowledgeCard[]>([]);
  const [cards, setCards] = useState<KnowledgeCard[]>([]);
  const [skills, setSkills] = useState<SkillInfo[]>([]);
  const [detectedLines, setDetectedLines] = useState<string[]>([]);
  const [query, setQuery] = useState('');
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<string | null>(null);

  const loadInbox = useCallback(async () => {
    try {
      const r = await knowledgeApi.inbox();
      setInbox(r.cards);
      setKnowledgeInbox(r.cards.length);
    } catch (e) {
      setError(errText(e));
    }
  }, [setKnowledgeInbox]);
  const loadCards = useCallback(async () => {
    try {
      setCards((await knowledgeApi.cards(query, workspace)).cards);
    } catch (e) {
      setError(errText(e));
    }
  }, [query, workspace]);
  const loadSkills = useCallback(async () => {
    try {
      const r = await knowledgeApi.skills(workspace);
      setSkills(r.skills);
      setDetectedLines(r.detectedLines);
    } catch (e) {
      setError(errText(e));
    }
  }, [workspace]);

  useEffect(() => {
    setError(null);
    if (view === 'inbox') void loadInbox();
    else if (view === 'known') void loadCards();
    else void loadSkills();
  }, [view, loadInbox, loadCards, loadSkills, inboxBadge]);

  const act = async (key: string, fn: () => Promise<void>, done?: string) => {
    setBusy(key);
    setError(null);
    try {
      await fn();
      if (done) addToast('success', done);
    } catch (e) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const accept = (c: KnowledgeCard) => act(c.id, async () => { await knowledgeApi.accept(c.id); await loadInbox(); }, `Kept "${c.title}".`);
  const reject = (c: KnowledgeCard) => act(c.id, async () => { await knowledgeApi.remove(c.id); if (c.status === 'inbox') await loadInbox(); else await loadCards(); });
  const learnNow = () =>
    session &&
    act('learn', async () => {
      const r = await knowledgeApi.distill(session.id, true);
      await loadInbox();
      addToast(r.cards.length ? 'success' : 'info', r.cards.length ? `${r.cards.length} new card(s) proposed — review them below.` : r.skipped ?? 'Nothing new worth keeping from this session.');
    });
  const redetect = () => act('detect', async () => { const r = await knowledgeApi.detectApps(); setDetectedLines(r.detectedLines); await loadSkills(); }, 'App detection refreshed.');

  const cardRow = (c: KnowledgeCard, kind: 'inbox' | 'known') => {
    const isOpen = open === c.id;
    return (
      <li key={c.id} className="lc-kn-card" data-status={c.status}>
        <button type="button" className="lc-kn-card-head" onClick={() => setOpen(isOpen ? null : c.id)} title={isOpen ? 'Collapse' : 'Show the card'}>
          <span className="lc-kn-card-title">{c.title}</span>
          <span className="lc-kn-card-meta">
            {c.scope !== 'global' ? 'this project' : 'all projects'}
            {c.verified ? ` · verified ${c.verified}` : ''}
            {c.source.startsWith('distill:') ? ' · learned' : c.source.startsWith('agent:') ? ' · by the agent' : c.source === 'import' ? ' · imported' : ''}
          </span>
        </button>
        {isOpen && (
          <div className="lc-kn-card-body">
            <pre>{c.body}</pre>
            {c.tags.length > 0 && <div className="lc-kn-tags">{c.tags.map((t) => <span key={t}>{t}</span>)}</div>}
          </div>
        )}
        <div className="lc-kn-card-actions">
          {kind === 'inbox' && (
            <button type="button" className="lc-kn-btn" data-tone="ok" disabled={busy === c.id} onClick={() => accept(c)} title="Keep this card — the agent will use it">
              <Check size={13} aria-hidden /> Keep
            </button>
          )}
          <button type="button" className="lc-kn-btn" data-tone="danger" disabled={busy === c.id} onClick={() => reject(c)} title={kind === 'inbox' ? 'Reject' : 'Delete this card'}>
            {kind === 'inbox' ? <X size={13} aria-hidden /> : <Trash2 size={13} aria-hidden />} {kind === 'inbox' ? 'Reject' : 'Delete'}
          </button>
        </div>
      </li>
    );
  };

  return (
    <div className="lc-kn">
      <div className="lc-kn-views" role="tablist" aria-label="Knowledge views">
        {(['inbox', 'known', 'skills'] as View[]).map((v) => (
          <button key={v} type="button" role="tab" aria-selected={view === v} className="lc-kn-view" data-selected={view === v || undefined} onClick={() => setView(v)}>
            {v === 'inbox' ? `To review${inboxBadge ? ` (${inboxBadge})` : ''}` : v === 'known' ? 'What it knows' : 'Skills'}
          </button>
        ))}
      </div>
      {error && <div className="lc-kn-error">{error}</div>}

      {view === 'inbox' && (
        <div className="lc-kn-section">
          <div className="lc-kn-toolbar">
            <span className="lc-kn-hint">Cards the model proposed after finishing work. Keep the true ones; they become part of what it knows.</span>
            <button type="button" className="lc-kn-btn" disabled={!session || session.mode !== 'code' || busy === 'learn'} onClick={learnNow} title="Read this session now and propose cards">
              <Sparkles size={13} aria-hidden /> {busy === 'learn' ? 'Learning…' : 'Learn from this session'}
            </button>
          </div>
          {inbox.length === 0 ? (
            <div className="lc-rp-empty">
              <BookOpen size={26} aria-hidden className="lc-rp-empty-icon" />
              <div className="lc-rp-empty-title">Nothing to review</div>
              <div className="lc-rp-empty-text">After a Code session with real work, the model proposes what it learned here.</div>
            </div>
          ) : (
            <ul className="lc-kn-list">{inbox.map((c) => cardRow(c, 'inbox'))}</ul>
          )}
        </div>
      )}

      {view === 'known' && (
        <div className="lc-kn-section">
          <form className="lc-kn-toolbar" onSubmit={(e) => { e.preventDefault(); void loadCards(); }}>
            <Search size={14} aria-hidden />
            <input className="lc-kn-search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search what it knows…" aria-label="Search knowledge" />
            <button type="submit" className="lc-kn-btn">Search</button>
          </form>
          {cards.length === 0 ? (
            <div className="lc-rp-empty">
              <BookOpen size={26} aria-hidden className="lc-rp-empty-icon" />
              <div className="lc-rp-empty-title">{query ? 'No matching cards' : 'No cards yet'}</div>
              <div className="lc-rp-empty-text">The agent saves facts with remember; accepted inbox cards land here too.</div>
            </div>
          ) : (
            <ul className="lc-kn-list">{cards.map((c) => cardRow(c, 'known'))}</ul>
          )}
        </div>
      )}

      {view === 'skills' && (
        <div className="lc-kn-section">
          <div className="lc-kn-toolbar">
            <span className="lc-kn-hint">Procedures the agent loads when a task matches. Greyed = the program is not installed.</span>
            <button type="button" className="lc-kn-btn" disabled={busy === 'detect'} onClick={redetect} title="Re-detect installed programs">
              <RefreshCw size={13} aria-hidden /> {busy === 'detect' ? 'Detecting…' : 'Re-detect apps'}
            </button>
          </div>
          <ul className="lc-kn-list">
            {skills.map((s) => (
              <li key={s.name} className="lc-kn-skill" data-available={s.available || undefined}>
                <div className="lc-kn-skill-head">
                  <span className="lc-kn-skill-name">{s.name}</span>
                  <span className="lc-kn-card-meta">
                    {s.scope === 'project' ? 'project' : s.starter ? 'built-in' : 'yours'}
                    {s.verified ? ` · verified ${s.verified}` : ''}
                    {!s.available ? ` · needs ${s.missingApps.join(', ')}` : ''}
                  </span>
                </div>
                <div className="lc-kn-skill-desc">{s.description}</div>
                <div className="lc-kn-tags">{s.triggers.slice(0, 8).map((t) => <span key={t}>{t}</span>)}</div>
              </li>
            ))}
          </ul>
          {detectedLines.length > 0 && (
            <details className="lc-kn-detected">
              <summary>Detected programs ({detectedLines.filter((l) => !l.includes('not found')).length} found)</summary>
              <pre>{detectedLines.join('\n')}</pre>
            </details>
          )}
        </div>
      )}
    </div>
  );
}
