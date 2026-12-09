---
name: somnus-self
description: How Somnus AI DevTool itself is built and run (this app) — layout, scripts, tests, ports, data folder, rules for changing it
triggers: [somnus, localclaude, this app, the devtool, src/server, reinforce, train tab, agent loop, system prompt, skills folder, .localclaude]
apps: [node]
version: 1
starter: true
verified:
---
## Facts
- Repo: the folder this source code is checked out in (package name `localclaude`, product name "Somnus AI DevTool"). Specs: `SPEC.md` (core), `SPEC-PHASE2.md`, `SPEC-PHASE3.md` (§23 = skills & knowledge). `GUIDE.md` is the user guide, `README.md` the download page.
- Layout: `src/server` (Express + WebSocket backend: `agent/` loop + prompts, `tools/` the agent's tools, `skills/`, `knowledge/`, `reinforce/`, `training/`, `mcp/`), `src/web` (React UI, zustand stores in `state/`), `src/shared` (protocol types), `tests/server|web|e2e` (vitest), `python/` (train + live harness), `resources/` (starter skills, Node live harness), `electron/` (desktop shell).
- Data dir: `%USERPROFILE%\.localclaude` (sessions, settings.json, skills/, knowledge/, training/, reinforce/). Never delete it.
- Ports: the app serves on 3737 (Electron) / 5173 (vite dev). Tests must use ports 4100–4999 or port 0 — never 3737–3747 or 5173.

## Commands (run from the repo root)
- Typecheck: `npx tsc --noEmit -p tsconfig.json` → no `error TS` lines.
- Tests: `npx vitest run` (all, ~2 min) or `npx vitest run tests/server/<file>.test.ts` → `Tests  N passed`.
- Build: `npm run build` (vite + esbuild → `dist/`). The desktop launcher "Somnus AI DevTool" auto-builds on start.
- Dev: `npm run dev` never exits → start_process only, wait_for `Local:`.

## Rules when changing this app
- Never kill processes by image name (it kills the running app and Ollama) — see the `windows-processes` skill.
- Keep tests green: add or update a test in `tests/server` for every server change; mirror existing test style (vitest, fake Ollama clients, temp dirs under `os.tmpdir()`).
- Prompts for local models need concrete examples, not abstractions (see `src/server/agent/systemPrompt.ts`).
- Skills live in `resources/skills/<name>/SKILL.md` (shipped) and are installed to the data dir on start; a project's own skills go in `<project>/.localclaude/skills/`.

## Verify
Done when typecheck and the relevant test files pass and your answer quotes the summary lines.
