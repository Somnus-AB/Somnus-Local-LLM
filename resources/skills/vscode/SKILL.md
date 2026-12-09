---
name: vscode
description: Open folders and files in VS Code (or Cursor) for the user and use its CLI (extensions, diff, settings)
triggers: [vscode, vs code, visual studio code, open in editor, code editor, cursor editor, open the file for me, extension]
apps: [vscode]
version: 1
starter: true
verified:
---
## Facts for this machine
- VS Code CLI: `{{apps.vscode}}`
- Cursor (VS Code fork, same CLI flags with `Cursor.exe`): `{{apps.cursor}}`
- User settings: `%APPDATA%\Code\User\settings.json`; keybindings next to it. Workspace settings: `<project>\.vscode\settings.json`.

## Open things for the user
- A folder: `run_command: "{{apps.vscode}}" "<folder>"` — returns at once (VS Code keeps running on its own; this is fine with run_command).
- A file at a line: `"{{apps.vscode}}" --goto "<file>:<line>:<col>"`.
- Reuse the current window: add `-r`; a new window: `-n`.
- A diff for review: `"{{apps.vscode}}" --diff "<fileA>" "<fileB>"`.
Check: `tasklist /fi "IMAGENAME eq Code.exe"` lists a process (or the user confirms the window opened).

## Extensions
- List: `"{{apps.vscode}}" --list-extensions --show-versions`
- Install: `"{{apps.vscode}}" --install-extension <publisher.name>` (e.g. `ms-python.python`, `dbaeumer.vscode-eslint`). Check: it appears in `--list-extensions`.

## Settings edits
Read `settings.json` first (it is JSON with comments allowed); change only the keys asked for; keep the rest byte-for-byte. VS Code applies the change live — no restart needed.

## Verify
Done when the command exited 0 and (for opens) the user can see the window; for extensions, `--list-extensions` shows it.
