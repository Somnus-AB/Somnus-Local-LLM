---
name: node-project
description: Work in a Node/TypeScript project — npm scripts, vitest/jest, typecheck, dev servers, package pitfalls on Windows
triggers: [node, npm, pnpm, yarn, typescript, tsc, vitest, jest, package.json, vite, next.js, react, express, eslint, node project, javascript project]
apps: [node]
version: 1
starter: true
verified:
---
## Facts for this machine
- Node: `{{apps.node}}`, npm: `{{apps.npm}}`. Check a project's expected version in `package.json` → `engines` or `.nvmrc`.
- Which package manager: `pnpm-lock.yaml` → pnpm, `yarn.lock` → yarn, `package-lock.json` → npm. Never mix them.
- The scripts that matter are in `package.json` → `scripts`: read them first; they tell you how to build (`build`), test (`test`), typecheck (`typecheck`/`tsc`), lint and start the dev server (`dev`).

## Install
`run_command (timeout 600000): npm ci` when `package-lock.json` exists (exact versions), else `npm install`. Check: exit 0, `node_modules\` exists. `npm ci` wipes `node_modules` first — expect it to take a while.

## Build, typecheck, test
- `npm run build` → exit 0 and the output folder (`dist\`, `build\`, `.next\`) exists.
- `npx tsc --noEmit -p tsconfig.json` (or `npm run typecheck`) → exit 0 and no `error TS` lines; if there are, each line is `path(line,col): error TS…` — open that file and line.
- `npx vitest run` / `npm test` → the summary `Tests  N passed` (vitest) or `Tests: N passed` (jest) and exit 0. To run one file: `npx vitest run path/to/file.test.ts`. Never run `vitest` without `run` through run_command — watch mode never exits.
- `npx eslint .` → no errors (warnings are fine unless the task says otherwise).

## Dev servers
`npm run dev`, `vite`, `next dev`, `node server.js` never exit → start_process with wait_for `Local:` / `ready` / `listening`, then `http_request GET http://localhost:<port>/` to check it answers, read_process_output for errors, stop_process when done.

## Windows pitfalls
- `'xyz' is not recognized` → the tool is not on PATH; run it through `npx xyz` or the script in package.json.
- `EPERM`/`EBUSY` on `node_modules` → a dev server or editor holds files; stop processes first (list_processes).
- Line endings: keep CRLF/LF as the file already has them; `git diff --stat` shows accidental whole-file changes.
- ESM vs CommonJS: `"type": "module"` in package.json means `import`/`export` and `.cjs` for CommonJS files.

## Verify
Done when typecheck and tests both pass (quote both summary lines) and, for UI work, the dev server answered the request you made.
