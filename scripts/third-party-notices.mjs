// Writes resources/legal/THIRD-PARTY-NOTICES.txt: the licence of every open-source package that ships inside the app
// (production dependencies from package-lock.json, nested ones included). Run by `npm run dist:win` / `dist:mac`;
// run it by hand with `node scripts/third-party-notices.mjs` after changing dependencies.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const lock = JSON.parse(fs.readFileSync(path.join(root, 'package-lock.json'), 'utf8'));
const out = path.join(root, 'resources', 'legal', 'THIRD-PARTY-NOTICES.txt');

const LICENSE_FILE = /^(licen[cs]e|copying|notice)(\.(md|txt|markdown))?$/i;

function licenceText(dir) {
  let names;
  try {
    names = fs.readdirSync(dir);
  } catch {
    return null;
  }
  const files = names.filter((n) => LICENSE_FILE.test(n)).sort();
  if (files.length === 0) return null;
  return files.map((n) => fs.readFileSync(path.join(dir, n), 'utf8').replace(/\r\n/g, '\n').trim()).join('\n\n');
}

function licenceName(pkg) {
  if (typeof pkg.license === 'string') return pkg.license;
  if (pkg.license && typeof pkg.license.type === 'string') return pkg.license.type;
  if (Array.isArray(pkg.licenses)) return pkg.licenses.map((l) => l.type ?? l).join(' OR ');
  return 'UNKNOWN';
}

const seen = new Map();
for (const [key, meta] of Object.entries(lock.packages ?? {})) {
  if (!key.startsWith('node_modules/') || meta.dev || meta.devOptional || meta.link) continue;
  const dir = path.join(root, key);
  let pkg;
  try {
    pkg = JSON.parse(fs.readFileSync(path.join(dir, 'package.json'), 'utf8'));
  } catch {
    continue; // optional dependency not installed on this platform
  }
  const id = `${pkg.name}@${pkg.version}`;
  if (seen.has(id)) continue;
  seen.set(id, {
    id,
    licence: licenceName(pkg),
    homepage: typeof pkg.homepage === 'string' ? pkg.homepage : typeof pkg.repository === 'string' ? pkg.repository : pkg.repository?.url ?? '',
    text: licenceText(dir),
  });
}

const entries = [...seen.values()].sort((a, b) => a.id.localeCompare(b.id));
const unknown = entries.filter((e) => e.licence === 'UNKNOWN');
const parts = [
  'SOMNUS AI DEVTOOL - THIRD-PARTY NOTICES',
  '',
  'Somnus AI DevTool includes the open-source software listed below. Each component is licensed under its own',
  'licence, reproduced here. These licences apply to those components only, not to Somnus AI DevTool itself.',
  '',
  'The desktop runtime (Electron and Chromium) ships its own notices next to the program: LICENSE.electron.txt and',
  'LICENSES.chromium.html in the install folder.',
  '',
  'Not included in the installer and covered by their own terms: Ollama, AI models, and the Python packages',
  '(such as PyTorch and Hugging Face Transformers) that the Train tab downloads when you ask it to.',
  '',
  `Components: ${entries.length}`,
  '',
];
for (const e of entries) {
  parts.push('='.repeat(78), `${e.id}  (${e.licence})`, ...(e.homepage ? [e.homepage.replace(/^git\+/, '')] : []), '-'.repeat(78));
  parts.push(e.text ?? `Licence: ${e.licence}. No licence file is included in this package.`, '');
}
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, parts.join('\n') + '\n');
console.log(`[third-party-notices] ${entries.length} packages → ${path.relative(root, out)}${unknown.length ? ` (no licence field: ${unknown.map((e) => e.id).join(', ')})` : ''}`);
