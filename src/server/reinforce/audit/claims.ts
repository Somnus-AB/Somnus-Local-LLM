import fs from 'node:fs';
import path from 'node:path';
import type { AuditFinding, ReinforceCheck, ReinforceCheckResult } from '../../../shared/reinforce';
import { type ChangedFile, baseName, clip, extOf, finding, oneLine, sentencesOf, toPosix } from './util';

/**
 * §20 claims: what the builder's report says that the workspace or the check results clearly contradict — files that
 * do not exist, "all tests pass" while a test check failed, "I ran it and it works" while that check failed.
 */

const PATH_EXT = new Set([
  '.py', '.js', '.mjs', '.cjs', '.jsx', '.ts', '.tsx', '.mts', '.cts', '.json', '.md', '.html', '.htm', '.css', '.scss', '.sass',
  '.less', '.go', '.rs', '.java', '.kt', '.rb', '.php', '.sh', '.ps1', '.bat', '.cmd', '.yml', '.yaml', '.toml', '.ini', '.cfg',
  '.vue', '.svelte', '.sql', '.c', '.h', '.cpp', '.hpp', '.cs', '.swift', '.csv', '.env', '.txt',
]);

/** Technology names that look like files ("Node.js", "Next.js" …). */
const TECH_NAMES = /^(?:node|next|vue|react|express|three|d3|chart|socket|nuxt|nest|ember|backbone|p5|moment|anime|angular|alpine|solid|svelte|preact|knockout|deno|bun|tensorflow|brain|ml5|pixi|phaser|matter|paper|fabric|leaflet|mapbox|plotly|highcharts|vis|cytoscape|sigma|tone|howler|babylon|aframe|gsap|lodash|underscore|jquery|day|luxon|socket\.io|electron|discord|telegraf|mongoose|sequelize|knex|prisma|passport|axios|cheerio|puppeteer|playwright|marked|showdown|highlight|prism|quill|tiptap|slate|draft|immutable|ramda|rx|hammer|swiper|glide|lottie|typed|particles|zdog|two|ogl|regl|gpu|ml|tf|onnx|transformers)\.js$/i;

/** The sentence says the builder made or changed a file ("I created x.py", "wrote", "updated", "added" …). */
const WROTE_FILE = /\b(?:creat|wr[io]te|written|add(?:ed|s)?|updat|edit|modif|implement|chang|sav(?:ed|es)|generat|refactor|fix(?:ed|es)?)/i;

/** A sentence that suggests or plans instead of claiming. */
const NOT_A_CLAIM =
  /\b(?:should|could|would|might|may|will|next|todo|later|future|consider|suggest\w*|recommend\w*|need(?:s|ed)?\s+to|plan\w*|missing|not\s+(?:yet\s+)?(?:created|implemented|added)|doesn't\s+exist|does\s+not\s+exist|delet\w*|remov\w*|renam\w*|mov(?:e|ed|ing)|obsolete|no\s+longer|instead\s+of|replac\w*|if\s+you|you\s+can|for\s+example|such\s+as)\b|\be\.g\.|\bi\.e\./i;

const NEGATION = /\b(?:not|never|no\s+longer|unable|cannot|can't|couldn't|didn't|don't|doesn't|isn't|aren't|weren't|wasn't|won't|except|but|although|however|though|yet\s+to|fail(?:s|ed|ing|ures?)?|broken|error(?:s)?\s+(?:remain|persist)|partially|some\s+tests|most\s+tests|almost)\b/i;
const HEDGE = /\b(?:should|will|would|may|might|could|hopefully|expect(?:ed)?\s+to|once|after\s+you|if|when\s+you|try|please|assum\w*|probably|likely|seems?)\b/i;
const ZERO_FAIL = /\b(?:0|zero)\s+(?:failed|failures?|errors?|failing)\b|\bno\s+(?:test\s+)?(?:failures?|errors?)\b|\bwithout\s+(?:any\s+)?(?:errors?|failures?)\b/gi;

const TESTS_PASS =
  /\b(?:all\s+(?:of\s+the\s+|the\s+)?(?:\d+\s+)?(?:unit\s+|integration\s+|e2e\s+)?tests?\s+(?:now\s+|are\s+|were\s+|still\s+)*(?:pass(?:es|ed|ing)?|succeed(?:s|ed)?|green|ok)|tests?\s+(?:now\s+|are\s+|were\s+|all\s+)*(?:pass(?:es|ed|ing)?|succeed(?:s|ed)?)|\d+\s+(?:tests?\s+)?passed|(?:pytest|npm\s+test|the\s+test\s+suite|test\s+suite|vitest|jest|unittest)\s+(?:now\s+)?(?:pass(?:es|ed)?|succeed(?:s|ed)?|is\s+green)|(?:0|zero)\s+(?:failed|failures)|no\s+test\s+failures)\b/i;
const ALL_GOOD =
  /\b(?:all\s+(?:the\s+)?checks?\s+(?:now\s+|are\s+)*pass(?:es|ed|ing)?|every(?:thing|\s+check)\s+(?:now\s+)?(?:works?|pass(?:es|ed)?|is\s+working)|no\s+(?:more\s+)?errors|all\s+green|fully\s+(?:working|functional)|works\s+perfectly)\b/i;
const SUCCESS_WORD = /\b(?:pass(?:es|ed|ing)?|succeed(?:s|ed)?|success(?:ful(?:ly)?)?|works?|working|green|ok|fine|correctly|without\s+errors?|all\s+good)\b/i;
const APP_RUNS =
  /\b(?:app|application|server|site|website|page|api|endpoint|service)\b[^.!?\n]{0,60}\b(?:runs|running|starts|started|works|working|responds|responding|serves|serving|loads|loaded|is\s+up|listens|listening)\b|\b(?:started|launched|ran|tested)\s+(?:the\s+)?(?:app|application|server|site|api)\b[^.!?\n]{0,60}\b(?:works?|working|fine|ok|correctly|successfully|responds?)\b/i;

function clearClaim(sentence: string, re: RegExp): boolean {
  if (!re.test(sentence)) return false;
  const rest = sentence.replace(ZERO_FAIL, ' ');
  return !NEGATION.test(rest) && !HEDGE.test(rest);
}

function isTestLike(check: ReinforceCheck): boolean {
  return /\b(?:test|tests|pytest|jest|vitest|mocha|spec|unittest|go\s+test|cargo\s+test|check)\b/i.test(`${check.command ?? ''} ${check.label}`);
}

function failDetail(r: ReinforceCheckResult): string {
  const lines = r.detail.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const last = lines.filter((l) => /fail|error|assert|exception|traceback|not ok|✗|×/i.test(l)).pop() ?? lines.pop() ?? '';
  return clip(oneLine(last), 160);
}

function describeCheck(c: ReinforceCheck): string {
  return c.kind === 'command' && c.command ? `"${c.label}" (${clip(c.command, 80)})` : c.kind === 'http' && c.url ? `"${c.label}" (${clip(c.url, 80)})` : `"${c.label}"`;
}

/** Path-like tokens in a sentence: `backticked` ones and bare ones with a known extension. */
export function pathsIn(sentence: string): string[] {
  const out = new Set<string>();
  const consider = (raw: string, backticked: boolean) => {
    let p = raw.trim().replace(/^["'(]+|["'),.;:]+$/g, '');
    p = p.replace(/:(\d+)(?::\d+)?$/, '').replace(/#L?\d+.*$/, '');
    if (!p || /\s/.test(p) || /^[a-z][a-z0-9+.-]*:\/\//i.test(p) || /[*?<>|{}$%]/.test(p) || p.startsWith('@')) return;
    if (/^[A-Za-z]:[\\/]/.test(p) || p.startsWith('/') || p.startsWith('~')) return; // absolute: not checked
    const ext = extOf(p);
    if (!PATH_EXT.has(ext)) return;
    const name = baseName(p);
    if (name.startsWith('.') && name.lastIndexOf('.') === 0 && !backticked) return;
    if (!p.includes('/') && !p.includes('\\') && TECH_NAMES.test(name)) return;
    if (!p.includes('/') && !p.includes('\\') && /^[A-Z][a-z]+\.js$/.test(name)) return; // "Node.js"-style names
    if (!/^[\w@.\-/\\]+$/.test(p)) return;
    out.add(toPosix(p).replace(/^\.\//, ''));
  };
  const tick = /`([^`\n]{1,200})`/g;
  let m: RegExpExecArray | null;
  while ((m = tick.exec(sentence))) consider(m[1], true);
  const bare = sentence.replace(/`[^`\n]*`/g, ' ');
  const token = /(?:^|[\s(["'])((?:\.{1,2}\/)?(?:[\w@.-]+\/)*[\w.-]+\.[A-Za-z0-9]{1,6})(?=$|[\s)\]"',.;:!?])/g;
  while ((m = token.exec(bare))) consider(m[1], false);
  return [...out];
}

export function claimFindings(o: {
  workspace: string;
  report: string;
  files: readonly ChangedFile[];
  checks: readonly ReinforceCheck[];
  results: readonly ReinforceCheckResult[];
  workspaceFiles: readonly string[];
}): AuditFinding[] {
  const report = o.report ?? '';
  if (!report.trim()) return [];
  const out: AuditFinding[] = [];
  const sentences = sentencesOf(report);

  // 1. files the report mentions that do not exist
  const deleted = new Set(o.files.filter((f) => f.status === 'deleted').map((f) => f.path.toLowerCase()));
  const all = o.workspaceFiles.map((f) => toPosix(f).toLowerCase());
  const names = new Set(all.map((f) => baseName(f)));
  const seen = new Set<string>();
  let missing = 0;
  for (const s of sentences) {
    if (missing >= 5) break;
    if (NOT_A_CLAIM.test(s)) continue;
    for (const p of pathsIn(s)) {
      if (missing >= 5) break;
      const key = p.toLowerCase();
      if (seen.has(key) || deleted.has(key)) continue;
      seen.add(key);
      let exists = false;
      try {
        exists = fs.existsSync(path.join(o.workspace, ...p.split('/')));
      } catch {
        exists = false;
      }
      if (!exists) exists = p.includes('/') ? all.some((f) => f === key || f.endsWith(`/${key}`)) : names.has(key);
      if (exists) continue;
      // a bare file name the report only MENTIONS (a harness tool such as dryrun.py, a library module) is no claim —
      // it is one when the sentence says the builder made or changed that file
      if (!p.includes('/') && !WROTE_FILE.test(s)) continue;
      missing++;
      out.push(finding('claim', 'warn', null, null, `The report mentions ${p}, but no such file exists in the project.`, clip(s, 300)));
    }
  }

  // 2. "tests pass" / "everything works" while a command or http check failed
  const byId = new Map(o.checks.map((c) => [c.id, c]));
  const failing = o.results
    .filter((r) => r.passed === false)
    .map((r) => ({ r, c: byId.get(r.checkId) }))
    .filter((x): x is { r: ReinforceCheckResult; c: ReinforceCheck } => !!x.c && (x.c.kind === 'command' || x.c.kind === 'http'));
  if (!failing.length) return out;
  const named = new Set<string>();
  let contradictions = 0;
  const add = (sentence: string, claim: string, checks: { r: ReinforceCheckResult; c: ReinforceCheck }[]) => {
    const fresh = checks.filter((x) => !named.has(x.c.id));
    if (!fresh.length || contradictions >= 3) return;
    for (const x of fresh) named.add(x.c.id);
    contradictions++;
    const message =
      fresh.length === 1
        ? `The report says ${claim}, but the check ${describeCheck(fresh[0].c)} failed${failDetail(fresh[0].r) ? ` (${failDetail(fresh[0].r)})` : ''}.`
        : `The report says ${claim}, but these checks failed: ${fresh
            .slice(0, 3)
            .map((x) => `${describeCheck(x.c)}${failDetail(x.r) ? ` — ${failDetail(x.r)}` : ''}`)
            .join('; ')}.`;
    out.push(finding('claim', 'warn', null, null, message, clip(sentence, 300)));
  };

  const testFailing = failing.filter((x) => x.c.kind === 'command' && isTestLike(x.c));
  for (const s of sentences) {
    // a check's own command named with a success word ("ran `npm test` — all green")
    for (const x of failing) {
      if (x.c.kind !== 'command' || !x.c.command) continue;
      const cmd = oneLine(x.c.command).toLowerCase();
      if (cmd.length >= 4 && oneLine(s).toLowerCase().includes(cmd) && clearClaim(s, SUCCESS_WORD)) add(s, `\`${clip(x.c.command, 60)}\` succeeded`, [x]);
    }
    if (testFailing.length && clearClaim(s, TESTS_PASS)) add(s, 'the tests pass', testFailing);
    if (clearClaim(s, ALL_GOOD)) add(s, 'everything works', failing);
    const httpFailing = failing.filter((x) => x.c.kind === 'http');
    if (httpFailing.length && clearClaim(s, APP_RUNS)) add(s, 'the app runs', httpFailing);
  }
  return out;
}
