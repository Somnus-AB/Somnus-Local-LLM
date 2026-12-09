---
name: unreal
description: Build, run commandlets and automation tests for an Unreal Engine 5 project from the command line (UE 5.7/5.8)
triggers: [unreal, unreal engine, ue5, ue 5, .uproject, blueprint, unrealeditor, ubt, uat, commandlet, cook, packaging, c++ game, unreal project]
apps: [unreal_editor_cmd]
version: 1
starter: true
verified:
---
## Facts for this machine
- Editor (command-line, no window): `{{apps.unreal_editor_cmd}}`
- Editor (with window, for the user): `{{apps.unreal_editor}}`
- Build script (UnrealBuildTool): `{{apps.unreal_build}}`
- RunUAT (cook / package): `{{apps.unreal_uat}}`
- Other installed versions sit next to it under `C:\Program Files\Epic Games\UE_*`. The project's version is `"EngineAssociation"` in the `.uproject` file — use the matching version folder; a mismatch triggers a conversion prompt.
- Logs: `<project>\Saved\Logs\<ProjectName>.log` (the Editor) and the console output of the commands below.
- A C++ project needs Visual Studio 2022 with "Game development with C++"; a Blueprint-only project has no `Source/` folder and needs no compiler.

## Build the C++ editor target (needed after changing any .cpp/.h)
```
run_command (timeout 1800000): "{{apps.unreal_build}}" <ProjectName>Editor Win64 Development -Project="<path>\<ProjectName>.uproject" -WaitMutex -FromMsBuild
```
Check: the output ends with `Total time in …` / `Result: Succeeded` and no `error C` lines. The first build takes long (minutes); later ones are incremental.

## Generate Visual Studio project files
```
run_command: "{{apps.unreal_build}}" -projectfiles -project="<path>\<ProjectName>.uproject" -game -engine
```

## Open the project for the user
```
start_process: "{{apps.unreal_editor}}" "<path>\<ProjectName>.uproject"
```
Never run_command (the editor never exits). Check with list_processes and `Saved\Logs\<ProjectName>.log` growing.

## Run automation tests headless
```
run_command (timeout 1800000): "{{apps.unreal_editor_cmd}}" "<path>\<ProjectName>.uproject" -ExecCmds="Automation RunTests <ProjectName>; Quit" -unattended -nopause -nosplash -NullRHI -log -ReportExportPath="<path>\Saved\TestReport"
```
`<ProjectName>` after RunTests is the test-name prefix (e.g. `Project.Core`); use `Automation List` first to see names. Check: `Saved\TestReport\index.json` has `"failed": 0`, and the console shows `Automation Test Succeeded`.

## Run a commandlet (e.g. resave packages, cook)
```
run_command: "{{apps.unreal_editor_cmd}}" "<path>\<ProjectName>.uproject" -run=ResavePackages -unattended -nopause
```
Cook / package a Windows build:
```
run_command (timeout 3600000): "{{apps.unreal_uat}}" BuildCookRun -project="<path>\<ProjectName>.uproject" -platform=Win64 -clientconfig=Development -cook -build -stage -pak -archive -archivedirectory="<path>\Packaged"
```
Check: `Packaged\Windows\<ProjectName>.exe` exists and the log ends with `BUILD SUCCESSFUL`.

## Common errors
- `Couldn't find target rules file` → wrong project name in the build command (must match `Source/<Name>.Target.cs`).
- `Unable to find VS 2022 / MSBuild` → Visual Studio C++ workload missing.
- `The project … was made with a different engine version` → use the UE_* folder matching `EngineAssociation`.

## Verify
Done when the build/test/cook command exited 0 and your answer quotes the `Result:` / `failed` / `BUILD SUCCESSFUL` line and the produced file path.
