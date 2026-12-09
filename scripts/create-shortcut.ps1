# Creates "LocalClaude" shortcuts (Desktop + Start menu) that launch the desktop app without a console window.
param([switch]$NoStartMenu)
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$electron = Join-Path $root 'node_modules\electron\dist\electron.exe'
$icon = Join-Path $root 'electron\icon.ico'

if (-not (Test-Path $electron)) {
  Write-Host 'Electron is not installed yet. Run "npm install" in the LocalClaude folder first.'
  exit 1
}

$folders = @([Environment]::GetFolderPath('Desktop'))
if (-not $NoStartMenu) { $folders += (Join-Path ([Environment]::GetFolderPath('StartMenu')) 'Programs') }

$shell = New-Object -ComObject WScript.Shell
foreach ($folder in $folders) {
  if (-not (Test-Path $folder)) { continue }
  $old = Join-Path $folder 'LocalClaude.lnk'
  if (Test-Path $old) { Remove-Item -LiteralPath $old }
  $path = Join-Path $folder 'Somnus AI DevTool.lnk'
  $link = $shell.CreateShortcut($path)
  $link.TargetPath = $electron
  $link.Arguments = '"' + $root + '"'
  $link.WorkingDirectory = $root
  if (Test-Path $icon) { $link.IconLocation = "$icon,0" }
  $link.Description = 'Somnus AI DevTool - local AI chat, coding agent and model training'
  $link.WindowStyle = 1
  $link.Save()
  Write-Host "Created $path"
}
