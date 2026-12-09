// Builds the macOS installers (release/Somnus-AI-DevTool-<version>-<arch>.dmg and .zip, Apple Silicon and Intel).
// Must run on a Mac: Apple's signing and disk-image tools exist only there (or use .github/workflows/build-mac.yml).
//
//   npm run dist:mac
//
// Signing and notarisation (needs an Apple Developer account), environment variables:
//   CSC_LINK, CSC_KEY_PASSWORD        the "Developer ID Application" certificate (.p12, base64 or path) and its password
//   APPLE_ID, APPLE_APP_SPECIFIC_PASSWORD, APPLE_TEAM_ID   for Apple's notary service
// With none of them set, the build is unsigned: macOS then blocks the app until the user allows it in
// System Settings → Privacy & Security. Fine for testing, not for publishing.
import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

if (process.platform !== 'darwin') {
  console.error('[dist-mac] Mac installers can only be built on a Mac. Use a Mac, or the GitHub workflow in .github/workflows/build-mac.yml.');
  process.exit(1);
}

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SIGN = ['CSC_LINK', 'CSC_KEY_PASSWORD'];
const NOTARY = ['APPLE_ID', 'APPLE_APP_SPECIFIC_PASSWORD', 'APPLE_TEAM_ID'];
const has = (k) => Boolean(process.env[k]?.trim());
const all = [...SIGN, ...NOTARY];
const set = all.filter(has);
const args = ['--mac'];

if (set.length === all.length) {
  args.push('-c.mac.notarize=true');
  console.log('[dist-mac] Signing with your Developer ID certificate and notarising with Apple.');
} else if (set.length > 0) {
  console.error(`[dist-mac] Signing is half configured. Missing: ${all.filter((k) => !has(k)).join(', ')}. Set all five or none.`);
  process.exit(1);
} else {
  args.push('-c.mac.identity=null');
  console.warn('[dist-mac] Building UNSIGNED Mac installers. macOS will block them until the user allows the app in Privacy & Security.');
}

const cli = path.join(root, 'node_modules', 'electron-builder', 'cli.js');
const child = spawn(process.execPath, [cli, ...args], { cwd: root, stdio: 'inherit' });
child.on('exit', (code) => process.exit(code ?? 1));
