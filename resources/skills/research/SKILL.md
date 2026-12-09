---
name: research
description: Look things up properly — local docs first, then official web docs, note versions, quote what you found, never invent an API
triggers: [look up, research, documentation, docs for, latest version, what is the api, read the docs, search the web, find out how, reference for]
apps: []
version: 1
starter: true
verified:
---
## Order of sources (stop at the first that answers)
1. **The project itself**: README, `docs/`, comments near the code, existing usages of the same API (`grep` the symbol — three real call sites beat any doc).
2. **The installed package/tool**: its `--help`, type definitions (`*.d.ts`, `*.pyi`), `CHANGELOG.md`, `README` inside `node_modules/<pkg>` or the Python `site-packages/<pkg>` folder, sample folders in the install dir. These match the installed version exactly.
3. **Official docs online** (needs network permission — http_request asks): the project's own site or GitHub README/wiki. Get the version first (`--version`, `package.json` dependency range, `pip show <pkg>`) and read the docs for that version.
4. **Search** only when you do not know the docs URL: `http_request GET https://html.duckduckgo.com/html/?q=<words>` and read the first official-looking result; ignore SEO pages and forum guesses unless they show real code with a version.

## How to read
- Copy the exact signature / command / config key into your notes before using it. Prefer examples over prose.
- Watch for version drift: an answer for v1 may be wrong for v3. Say which version your answer applies to.
- If two sources disagree, trust the installed package's own files.

## Record it
Put the found command/API into your answer and into a knowledge card (`remember`) with the version and the source URL/file, so the next task on this machine starts from it.

## Never
- Never invent a function name, flag or endpoint you have not seen in a source. If you cannot find it, say "I could not find X; the closest documented option is Y".
- Never paste large copyrighted docs into files; summarise, link, quote at most a few lines.

## Verify
Done when the thing you looked up was tried once on this machine (step 4 of figure-out-any-tool) or your answer clearly marks it as "from docs, untested".
