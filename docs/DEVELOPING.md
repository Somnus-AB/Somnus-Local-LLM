# Developing Somnus AI DevTool

How to run Somnus from source, test it and find your way around the code. For making an installer see
[RELEASING.md](RELEASING.md). The user guide is the [README](../README.md).

## Requirements

| What | Version |
|---|---|
| [Node.js](https://nodejs.org) | 22.12 or newer |
| [Ollama](https://ollama.com/download) | running, with at least one model |
| Windows 10/11, macOS or Linux | Windows is the main target |

No C++ compiler is needed: `node-pty` ships prebuilt binaries.

## Run from source

```powershell
npm install
npm run desktop
```

| Command | What it does |
|---|---|
| `npm run desktop` | Build, then open the desktop app (Electron) |
| `npm start` | Build, then serve at http://127.0.0.1:3737 and open your browser |
| `npm run serve` | Serve the existing build without rebuilding |
| `npm run dev` | Server with reload (port 3737) + Vite with hot reload at http://localhost:5173 |
| `npm run build` | Web UI → `dist/web`, server bundle → `dist/server` |
| `npm run typecheck` | `tsc --noEmit` |
| `npm test` | Unit and integration tests (vitest, `tests/**/*.test.ts`, about 2 minutes) |
| `npm run e2e` | End-to-end test against your real Ollama (below) |
| `npm run dist:win` / `dist:mac` | Installers (see [RELEASING.md](RELEASING.md)) |

`Somnus AI DevTool.cmd` in the project folder does `npm install` on first run and starts the desktop app.

If PowerShell says *"running scripts is disabled on this system"*, use `npm.cmd` instead of `npm`.

Environment variables:

| Variable | Purpose |
|---|---|
| `LOCALCLAUDE_PORT` | Server port for `npm start` / `serve` / `dev` (default 3737) |
| `LOCALCLAUDE_DATA_DIR` | Data folder (default `~/.localclaude`). Use a throwaway folder when testing |
| `OLLAMA_HOST` | Default Ollama address (default `http://127.0.0.1:11434`) |

Tests and experiments must use ports 4100–4999 or port 0, never 3737–3747 (the app) or 5173 (Vite).

## Project layout

```
src/shared/        types shared by server and UI (REST + WebSocket protocol, training, MCP, library)
src/server/        Express + WebSocket server
  agent/           the agent loop, prompts, context compaction
  tools/           the agent's tools, permission rules and the command guard
  reinforce/       Reinforce runs (build/improve loops, LIVE mode)
  training/        datasets, the Python training environment, jobs, export to Ollama
  library/         local vector index (chunking, embeddings, search) and RAG for chats (retrieve.ts)
  documents/       Clean data: read any file (extract.ts), clean tables/text (clean.ts), exports and storage (service.ts)
  providers/       cloud models with the user's own API key: store.ts (keys, encrypted with Electron safeStorage),
                   adapters.ts (Anthropic Messages + OpenAI-compatible chat, streamed), router.ts (`@id/model` names
                   are sent to the provider, everything else to Ollama)
  routes/          REST routes; data.ts measures the data folder for the Saved data page
  mcp/             MCP servers from a project's .mcp.json (with user approval)
  system/          This PC: hardware profile, model fit, downloads, Ollama installer
  security.ts      host/origin checks and the rule that the agent can't reach the app itself
src/web/           React UI (Vite), zustand stores in state/
electron/          desktop shell (main.mjs, preload)
python/            training scripts (localclaude_train) and the LIVE harness (localclaude_live)
resources/         shipped with the app: starter skills, Node LIVE harness, legal texts, Guide videos (guide/)
build/             installer extras (NSIS uninstall script, macOS entitlements)
scripts/           build, packaging and notices scripts; datagen/ holds training-data tools (dev only)
tests/             vitest tests and the e2e runner
docs/design/       design specifications (code comments cite them as SPEC.md §n, SPEC-PHASE3 §n; not in the public repository)
dev/               developer-only material, not shipped (the somnus-self skill, evaluation results)
```

Internal names stay `localclaude` (package name, `~/.localclaude`, `LOCALCLAUDE_*`, the `X-LocalClaude` header) so
existing data keeps working. Text users see says **Somnus**.

## Security rules for contributors

The agent runs commands on the user's PC, so keep these intact:

- The server binds to loopback only, checks the Host header, requires the `X-LocalClaude` header on `/api`, and
  accepts browser requests and WebSocket upgrades only from its **own origin** (same loopback port).
- The agent's `http_request` and `browser` tools refuse the app's own address (`isOwnServerUrl` in
  `src/server/security.ts`), so a model can't change settings or approve its own prompts.
- A project's `.mcp.json` servers start only after the user allowed that exact server list
  (`src/server/mcp/approvals.ts`).
- The command guard (`src/server/tools/commandGuard.ts`) blocks commands that would format disks, shut down the PC or
  kill Somnus/Ollama, in every permission mode.
- Never ship personal paths, keys or data in `resources/`, `python/` or `src/`.

## End-to-end test

`npm run e2e` starts a real server with a temporary data folder and drives it over WebSocket like the UI, using a
real model, and checks the results itself (files on disk, test runs, saved state).

| Scenario | What it checks |
|---|---|
| `hello` | Code/bypass: creates and runs `hello.js` |
| `fix-test` | Code/default: fixes a bug so a failing `node --test` suite passes (auto-approves prompts) |
| `chat` | Chat replies "pong" and the event order matches what the UI expects |
| `abort` | Stopping mid-answer leaves the session valid |

```powershell
npm run e2e
npm run e2e -- --model gpt-oss:latest
npm run e2e -- --scenario chat --scenario abort --verbose
```

Other options: `--effort off|low|medium|high`, `--ctx <tokens>`, `--timeout <seconds>`, `--keep`.

## Developer scripts

- `scripts/eval-code-mode.mjs`: runs real Code sessions for several models on small tasks with automatic checks.
- `scripts/datagen/`: tools that generated and verified training data. Tool locations default to standard install
  folders; override them with `SOMNUS_PYTHON`, `SOMNUS_BLENDER`, `SOMNUS_UNITY_DATA` and `SOMNUS_CSC`.
- Guide videos: files in `resources/guide/` (lower-case name, .webm or .mp4), played by the Guide page through
  `GET /api/guide-media/<file>`. Topics, steps and video chapters are in `src/web/components/guide/guideTopics.ts`.
  A browser recording (MediaRecorder) has no duration; fix it with
  `node scripts/fix-webm-duration.mjs in.webm out.webm <seconds>` so players show the length and can seek.
- `scripts/third-party-notices.mjs`: rebuilds `resources/legal/THIRD-PARTY-NOTICES.txt` after dependency changes
  (the `dist:*` scripts run it automatically).
