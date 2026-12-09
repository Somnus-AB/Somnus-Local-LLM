// Builds the Windows installer (release/Somnus-AI-DevTool-Setup-<version>.exe), signed with Azure Artifact Signing
// when the signing settings are present, unsigned (with a warning) when none are.
//
//   npm run dist:win
//
// Signing settings (environment variables — names and URLs, not secrets):
//   SOMNUS_SIGN_ENDPOINT   e.g. https://weu.codesigning.azure.net (the "Account URI" on the signing account page)
//   SOMNUS_SIGN_ACCOUNT    the Artifact Signing account name
//   SOMNUS_SIGN_PROFILE    the certificate profile name
//   SOMNUS_SIGN_PUBLISHER  the publisher name exactly as verified in the identity validation
// Authentication is your own `az login` (the TrustedSigning PowerShell module uses the Azure CLI credential); the
// signing identity needs the "Artifact Signing Certificate Profile Signer" role on the profile. No keys are stored here.
import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const KEYS = {
  endpoint: 'SOMNUS_SIGN_ENDPOINT',
  codeSigningAccountName: 'SOMNUS_SIGN_ACCOUNT',
  certificateProfileName: 'SOMNUS_SIGN_PROFILE',
  publisherName: 'SOMNUS_SIGN_PUBLISHER',
};

const values = Object.fromEntries(Object.entries(KEYS).map(([opt, env]) => [opt, process.env[env]?.trim() || '']));
const set = Object.entries(values).filter(([, v]) => v);
const args = ['--win', '--x64'];

if (set.length === Object.keys(KEYS).length) {
  args.push('-c.win.signExecutable=true');
  for (const [opt, v] of Object.entries(values)) args.push(`-c.win.azureSignOptions.${opt}=${v}`);
  console.log(`[dist-win] Signing with Azure Artifact Signing as "${values.publisherName}".`);
} else if (set.length > 0) {
  const missing = Object.entries(KEYS)
    .filter(([opt]) => !values[opt])
    .map(([, env]) => env);
  console.error(`[dist-win] Signing is half configured. Missing: ${missing.join(', ')}. Set all four or none.`);
  process.exit(1);
} else {
  console.warn('[dist-win] Building an UNSIGNED installer. Windows will warn users before running it.');
  console.warn('[dist-win] Set SOMNUS_SIGN_ENDPOINT, SOMNUS_SIGN_ACCOUNT, SOMNUS_SIGN_PROFILE and SOMNUS_SIGN_PUBLISHER to sign.');
}

// The CLI's own JS entry with this Node, no shell: a publisher name with spaces reaches electron-builder intact.
const cli = path.join(root, 'node_modules', 'electron-builder', 'cli.js');
const child = spawn(process.execPath, [cli, ...args], { cwd: root, stdio: 'inherit' });
child.on('exit', (code) => process.exit(code ?? 1));
