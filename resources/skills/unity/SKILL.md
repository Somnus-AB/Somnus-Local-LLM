---
name: unity
description: Open, test and build a Unity project from the command line (Unity 6, Unity Hub) and read its logs
triggers: [unity, unity project, unity hub, unity editor, editmode, playmode, unity test, .unity, assets folder, c# game, unityengine, build the game]
apps: [unity_editor]
version: 1
starter: true
verified:
---
## Facts for this machine
- Unity Editor: `{{apps.unity_editor}}`
- Unity Hub: `{{apps.unity_hub}}`
- A Unity project is a folder with `Assets/`, `ProjectSettings/` and `Packages/manifest.json`. The project's Unity version is in `ProjectSettings/ProjectVersion.txt` (line `m_EditorVersion: 6000.1.0f1`). If it differs from the installed editor, say so — opening it with another version converts the project.
- The Editor log is `%LOCALAPPDATA%\Unity\Editor\Editor.log`. Every batch run overwrites it; `-logFile <path>` sends the log to a file of your choice instead.
- Only ONE editor can hold a project at a time. If the user has the project open in the Editor, batch commands fail with "Multiple Unity instances cannot open the same project" — ask the user to close it or use a copy.

## Open the project in the Editor (for the user to see it)
Use start_process, never run_command (the Editor never exits):
```
start_process: "{{apps.unity_editor}}" -projectPath "<project folder>"
```
Check: list_processes shows it running; after ~30–90 s `%LOCALAPPDATA%\Unity\Editor\Editor.log` contains `Loaded scene` or `Refreshing native plugins`.

## Run the project's tests headless (the reliable way to verify changes)
```
run_command (timeout 900000): "{{apps.unity_editor}}" -batchmode -nographics -projectPath "<project folder>" -runTests -testPlatform EditMode -testResults "<project folder>\TestResults-EditMode.xml" -logFile "<project folder>\unity-test.log"
```
- `-testPlatform PlayMode` for play-mode tests (slower, needs a scene).
- Exit code 0 = all tests passed, 2 = some failed, 3 = compile error or the run could not start.
Check: open `TestResults-EditMode.xml` — the `<test-run>` root has `total`, `passed`, `failed`. Report those numbers. If the file is missing, read the last 60 lines of `unity-test.log` for the reason (usually a C# compile error: lines starting with `Assets\…cs(line,col): error CS…`).

## Compile only (fast check after editing C#)
```
run_command (timeout 600000): "{{apps.unity_editor}}" -batchmode -nographics -quit -projectPath "<project folder>" -logFile "<project folder>\unity-compile.log"
```
Check: grep `unity-compile.log` for `error CS` — none means it compiled. The log also shows `Compilation succeeded` / `Scripts have compiler errors`.

## Run an Editor script (a static C# method) in batch mode
```
run_command: "{{apps.unity_editor}}" -batchmode -nographics -quit -projectPath "<project folder>" -executeMethod <Namespace.Class.StaticMethod> -logFile "<project folder>\unity-method.log"
```
The method must be `public static`, in a script under an `Editor/` folder (or any folder with `using UnityEditor;`).

## Build the player
Write an editor script with a static build method (BuildPipeline.BuildPlayer with the scenes from EditorBuildSettings) and call it with `-executeMethod` as above; pass the output path with `-buildTarget Win64` + your own argument parsing (`System.Environment.GetCommandLineArgs()`). Check: the output `.exe` exists and the log says `Build succeeded`.

## Adding packages
Edit `Packages/manifest.json` (`"dependencies": { "com.unity.test-framework": "1.4.5", ... }`); the next editor start resolves them. Never edit files under `Library/` — it is a cache; deleting it forces a full reimport (slow but safe).

## Verify
A change is done when: the compile log has no `error CS`, the tests XML shows `failed="0"`, and you quoted those lines in your answer.
