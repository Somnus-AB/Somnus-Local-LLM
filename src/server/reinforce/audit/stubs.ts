import type { AuditFinding } from '../../../shared/reinforce';
import { type ChangedFile, addedLines, clip, finding, isCodeFile, isTestFile, splitLines, toPosix } from './util';

/** §20 placeholder code: TODO stubs, NotImplementedError, "not implemented" errors, lorem ipsum, dummy data … in ADDED lines. */

export const MAX_STUB_FINDINGS = 10;

interface StubRule {
  re: RegExp;
  what: string;
  /** skipped in fixture / mock / seed / sample files */
  notInFixtures?: boolean;
  /** extra check with the file's lines (false = not a stub here) */
  accept?: (lines: readonly string[], index: number) => boolean;
  /** only in .py files */
  pythonOnly?: boolean;
}

/** The nearest enclosing `def` above line `index` (Python), with its decorators. */
function enclosingDef(lines: readonly string[], index: number): { name: string; decorators: string[]; indent: number } | null {
  const ownIndent = /^\s*/.exec(lines[index] ?? '')![0].length;
  for (let i = index - 1; i >= 0; i--) {
    const m = /^(\s*)(?:async\s+)?def\s+(\w+)/.exec(lines[i]);
    if (!m) continue;
    if (m[1].length >= ownIndent) continue;
    const decorators: string[] = [];
    for (let j = i - 1; j >= 0 && /^\s*@/.test(lines[j]); j--) decorators.push(lines[j].trim());
    return { name: m[2], decorators, indent: m[1].length };
  }
  return null;
}

const isDunder = (name: string) => /^__\w+__$/.test(name);
const isAbstract = (decorators: readonly string[]) => decorators.some((d) => /abstract|overload|override/i.test(d));

const RULES: StubRule[] = [
  { re: /^\s*(?:pass|\.\.\.)\s*#\s*(?:TODO|FIXME)\b/i, what: '`pass  # TODO` — the body was never written' },
  { re: /(?:#|\/\/|\/\*+|<!--|^\s*\*|^\s*--)\s*(?:TODO|FIXME)\b/, what: 'a TODO / FIXME comment' },
  { re: /\bXXX\s*:/, what: 'an XXX: marker' },
  {
    re: /\braise\s+NotImplementedError\b/,
    what: '`raise NotImplementedError`',
    accept: (lines, i) => {
      const def = enclosingDef(lines, i);
      return !(def && isAbstract(def.decorators));
    },
  },
  {
    re: /\bNotImplemented\b(?!Error)/,
    what: '`NotImplemented`',
    pythonOnly: true,
    accept: (lines, i) => {
      const def = enclosingDef(lines, i);
      return !(def && (isDunder(def.name) || isAbstract(def.decorators)));
    },
  },
  {
    re: /\bthrow\s+(?:new\s+)?\w*Error\s*\(\s*(['"`])\s*(?:not\s+(?:yet\s+)?implemented|unimplemented|todo\b|implement\s+me)/i,
    what: 'an error thrown because the code is not implemented',
  },
  { re: /\bimplement\s+me\b/i, what: '"implement me"' },
  { re: /\byour\s+(?:code|implementation|logic)\s+(?:goes\s+)?here\b/i, what: 'a "your code here" placeholder' },
  { re: /\blorem\s+ipsum\b/i, what: 'lorem ipsum placeholder text' },
  { re: /\b(?:dummy|fake|mock)\s+data\b/i, what: 'dummy / fake / mock data', notInFixtures: true },
  {
    // a Python function whose whole body is `pass`
    re: /^\s*pass\s*$/,
    what: 'a function whose body is only `pass`',
    pythonOnly: true,
    accept: (lines, i) => {
      let prev = i - 1;
      while (prev >= 0 && !lines[prev].trim()) prev--;
      if (prev < 0) return false;
      const head = /^(\s*)(?:async\s+)?def\s+(\w+)\s*\(.*\)\s*(?:->.*)?:\s*(?:#.*)?$/.exec(lines[prev]);
      if (!head) return false;
      let next = i + 1;
      while (next < lines.length && !lines[next].trim()) next++;
      const ownIndent = /^\s*/.exec(lines[i])![0].length;
      if (next < lines.length && /^\s*/.exec(lines[next])![0].length >= ownIndent) return false; // more body follows
      const decorators: string[] = [];
      for (let j = prev - 1; j >= 0 && /^\s*@/.test(lines[j]); j--) decorators.push(lines[j].trim());
      return !isDunder(head[2]) && !isAbstract(decorators);
    },
  },
];

const FIXTURE_PATH = /(?:^|\/)(?:fixtures?|__mocks__|mocks?|seeds?|samples?|examples?|demos?|stories|storybook)(?:\/|$)|(?:mock|fixture|seed|sample|stories|story)[^/]*$/i;

/** Placeholder findings (warn) for the ADDED lines of non-test source files, at most 10. */
export function stubFindings(files: readonly ChangedFile[]): AuditFinding[] {
  const out: AuditFinding[] = [];
  for (const f of files) {
    if (out.length >= MAX_STUB_FINDINGS) break;
    if (f.after === null || isTestFile(f.path) || !isCodeFile(f.path)) continue;
    const isPy = /\.pyw?$/i.test(f.path);
    const lines = splitLines(f.after);
    const fixture = FIXTURE_PATH.test(toPosix(f.path));
    for (const added of addedLines(f.before, f.after)) {
      if (out.length >= MAX_STUB_FINDINGS) break;
      for (const rule of RULES) {
        if (rule.notInFixtures && fixture) continue;
        if (rule.pythonOnly && !isPy) continue;
        if (!rule.re.test(added.text)) continue;
        if (rule.accept && !rule.accept(lines, added.line - 1)) continue;
        out.push(
          finding('stub', 'warn', f.path, added.line, `Placeholder code was added in ${f.path} (line ${added.line}): ${rule.what}.`, clip(added.text.trim(), 300)),
        );
        break;
      }
    }
  }
  return out;
}
