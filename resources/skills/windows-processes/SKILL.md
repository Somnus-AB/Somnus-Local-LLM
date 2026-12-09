---
name: windows-processes
description: Find, inspect and stop processes and ports on Windows safely — by PID only, never by program name
triggers: [process, kill, task manager, port in use, eaddrinuse, taskkill, stop the server, running processes, netstat, pid, which process]
apps: []
version: 1
starter: true
verified:
---
## The one rule
Stop a process by its PID only. NEVER `taskkill /IM node.exe`, `Stop-Process -Name node`, `pkill node` or anything that names a program — on this machine that kills the user's own running apps (this tool, Ollama, their editors) and is blocked. First choice for processes you started yourself: `stop_process` with the id from `start_process` / `list_processes`.

## Who is using a port
```
run_command: netstat -ano | findstr ":<port> "
```
The last column is the PID. Then: `tasklist /fi "PID eq <pid>"` shows the program name, and
```
run_command: powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter 'ProcessId=<pid>' | Select-Object ProcessId,ParentProcessId,CommandLine | Format-List"
```
shows the full command line (which script/folder it is). Decide from the command line whether it is yours to stop.

## Stop a process you identified
`run_command: taskkill /PID <pid> /T /F` (`/T` = its children too). Check: `tasklist /fi "PID eq <pid>"` says `No tasks are running`. If the PID belongs to something you did not start and that is not clearly the task's own leftover, ask the user first (ask_user) — name the program and its command line.

## List what is running
- Your own: `list_processes`.
- By name, read-only: `tasklist /fi "IMAGENAME eq node.exe" /fo csv`; with command lines: `powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'node.exe' } | Select-Object ProcessId,CommandLine | Format-Table -AutoSize -Wrap"`.
- Windows titled consoles: `tasklist /v /fo csv | findstr "<title>"`.

## Verify
Done when `netstat` no longer lists the port (or the PID is gone) and your answer names the PID and the command line you stopped.
