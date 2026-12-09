@echo off
rem Double-click to start Somnus AI DevTool (desktop app). The first run installs dependencies.
setlocal
cd /d "%~dp0"
if not exist "node_modules\electron\dist\electron.exe" (
  echo First run: installing Somnus AI DevTool dependencies. This can take a few minutes...
  call npm install
  if errorlevel 1 (
    echo.
    echo npm install failed. Make sure Node.js 22+ is installed: https://nodejs.org
    pause
    exit /b 1
  )
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\create-shortcut.ps1"
)
start "" "%~dp0node_modules\electron\dist\electron.exe" "%~dp0."
endlocal
