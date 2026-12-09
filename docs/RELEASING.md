# Releasing Somnus AI DevTool (Windows)

The installer is a per-user setup wizard (no administrator rights): licence page, install folder, desktop and Start
menu shortcuts, "Launch Somnus" at the end. Uninstalling removes the program and keeps the user's data in
`~/.localclaude`. Ollama, models and the training tools are not bundled: the app's **This PC** page and Train guide
walk new users through them.

Run all commands from the project folder (the one with `package.json`).

## 1. Build

```bash
npm install
npm run dist:win
```

Output: `release/Somnus-AI-DevTool-Setup-<version>.exe` (about 170 MB, of which about 45 MB is the Guide tour video in
`resources/guide/`) and its `.blockmap`.

- No C++ compiler is needed. `node-pty` ships prebuilt binaries (N-API, work in Node and Electron), so
  `npmRebuild` is off in `package.json`. Do not turn it on: building `node-pty` from source fails on Windows.
- The package contains `dist/`, `electron/`, `resources/`, `python/` and production `node_modules`. `python/`,
  `resources/` and `node-pty` are unpacked next to `app.asar`, because programs the app starts cannot read inside it.
- `dist:win` first regenerates `resources/legal/THIRD-PARTY-NOTICES.txt` (the licences of every bundled package);
  the installer shows `resources/legal/EULA.txt` as its licence page, and the app shows both in Settings → About.
- Without signing settings the build prints a warning and makes an **unsigned** installer (see step 2).

## 2. Signing (Azure Artifact Signing)

One-time setup in the Azure portal (costs a monthly fee on your Azure bill):

1. Create an **Artifact Signing** account.
2. **Identity validation** (individual or organisation) with your ID. The publisher name users see comes from this.
3. Create a **Public Trust** certificate profile.
4. Give yourself the **Artifact Signing Certificate Profile Signer** role on it.

Then, on the build PC, sign in with `az login` and set the four values before building (names and URLs, not secrets):

```powershell
$env:SOMNUS_SIGN_ENDPOINT  = "https://<region>.codesigning.azure.net"
$env:SOMNUS_SIGN_ACCOUNT   = "<account name>"
$env:SOMNUS_SIGN_PROFILE   = "<certificate profile name>"
$env:SOMNUS_SIGN_PUBLISHER = "<publisher name exactly as validated>"
npm run dist:win
```

`scripts/dist-win.mjs` refuses to build when only some of the four are set. The first signed build installs the
`TrustedSigning` PowerShell module for the current user.

## 3. Test the installer (on the build PC, about 2 minutes)

Uses a throwaway data folder, so your own Somnus data is not touched. Run in PowerShell from the repo folder:

```powershell
$t = "$env:TEMP\somnus-install-test"; $env:LOCALCLAUDE_DATA_DIR = "$t-data"
Start-Process .\release\Somnus-AI-DevTool-Setup-0.2.0.exe -ArgumentList '/S', "/D=$t" -Wait
$app = Start-Process "$t\Somnus AI DevTool.exe" -PassThru
# wait for the window, then check that the app opens, connects to Ollama and shows This PC; close it:
Stop-Process -Id $app.Id
Start-Process "$t\Uninstall Somnus AI DevTool.exe" -ArgumentList '/S' -Wait
```

Check: the app starts, the first-launch notice appears, This PC lists the hardware and models, and after uninstalling
the shortcuts and the Apps & features entry are gone. Also click through the wizard once without `/S` to see the
licence page.

## 4. Before publishing

- [ ] Version bumped in `package.json` (the installer name and Apps & features use it).
- [ ] No `[PUBLISHER NAME]` or other bracketed placeholder left in `resources/legal/EULA.txt`, `LICENSE` and
      `package.json` (`author`); the agreement has been reviewed (ideally by a lawyer).
- [ ] `resources/legal/THIRD-PARTY-NOTICES.txt` was regenerated (done by `dist:*`) and lists no `UNKNOWN` licence.
- [ ] No personal paths or data in shipped folders:
      `Get-ChildItem src,python,resources,electron -Recurse -File | Select-String '<your user name>'` finds nothing.
- [ ] `npm run typecheck` and `npm test` pass.
- [ ] Installer is signed (right-click → Properties → Digital Signatures shows your publisher).
- [ ] Installer test (step 3) passed on the signed build.
- [ ] Checksum written next to the installer:
      `certutil -hashfile release\Somnus-AI-DevTool-Setup-<version>.exe SHA256`
- [ ] No trained models or training data in the release (the app never ships them).

## 5. Publish

Upload the `.exe` and its SHA-256 checksum to the download page (for example a GitHub Release) with short release
notes. Updates are manual for now: users download the new installer and run it over the old version; their data is
kept. Automatic updates (electron-updater) are not set up yet.

## Uninstalling (Windows)

Users uninstall from **Settings → Apps → Somnus AI DevTool**, or with "Uninstall Somnus AI DevTool" in the install
folder. It removes the program and shortcuts, then asks **"Also delete all your Somnus data?"** (default No):

- **No** keeps `%USERPROFILE%\.localclaude` (chats, Library, datasets, training tools) for a later reinstall.
- **Yes** deletes it and `%APPDATA%\Somnus AI DevTool` too. It cannot be undone.
- A silent uninstall (`/S`) and an update over an old version never ask and never delete data
  (`build/installer.nsh`).
- Ollama and its models are a separate program: users remove them from Apps & features if they want.

## macOS

Apple's signing and disk-image tools run only on macOS, so the Mac installers are built **on a Mac** or on a
GitHub-hosted Mac:

```bash
npm install
npm run dist:mac
```

Output: `release/Somnus-AI-DevTool-<version>-arm64.dmg` (Apple Silicon) and `-x64.dmg` (Intel), plus `.zip` files.
Or push the project to GitHub and run **Actions → Build macOS installers**
(`.github/workflows/build-mac.yml`); the installers are attached to the run.

To publish for Mac you need an **Apple Developer account** (yearly fee):

1. Create a **Developer ID Application** certificate and export it as `.p12`.
2. Make an **app-specific password** for your Apple ID.
3. Set `CSC_LINK` (the .p12, base64), `CSC_KEY_PASSWORD`, `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD` and
   `APPLE_TEAM_ID` (as GitHub secrets `MAC_CERT_P12_BASE64`, `MAC_CERT_PASSWORD`, `APPLE_ID`,
   `APPLE_APP_SPECIFIC_PASSWORD`, `APPLE_TEAM_ID` for the workflow). `scripts/dist-mac.mjs` then signs and notarises.

Without them the build is unsigned: macOS blocks it until the user allows it in **System Settings → Privacy &
Security**. Uninstalling on a Mac is dragging the app to the Trash; the data stays in `~/.localclaude` until the user
deletes that folder.

What is different on a Mac:

- **Apple Silicon** (M1 and later): This PC counts the share of memory the graphics may use (about two thirds,
  three quarters on Macs with more than 36 GB) and rates models against that. Intel Macs run models on the processor.
- **Ollama**: users install it from ollama.com (the one-click installer is Windows-only); Somnus opens the Ollama app
  when it is installed but not running.
- **Training**: the training tools install on a Mac, but this version trains on the processor there (no Apple GPU
  support yet), which is slow. Chat, Code, the Library and model downloads work as on Windows.
- **Not tested on a real Mac yet.** Test chat, a Code session with the terminal, the Library and This PC before
  publishing.

## Not covered

- **Windows on ARM**: only x64 is built.
