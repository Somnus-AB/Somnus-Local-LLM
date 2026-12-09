# Hidden check for replayed Unity traces: compiles every .cs file under the current folder against Unity 6000.1's
# engine DLLs (UnityEngine module DLLs only; UnityEditor.dll duplicates their types). Exit 0 = compiles.
#   powershell -NoProfile -File <repo folder>/scripts/datagen/unity-check.ps1 [-Editor]
param([switch]$Editor)
$ErrorActionPreference = 'Stop'
$data = 'C:\Program Files\Unity\Hub\Editor\6000.1.0f1\Editor\Data'
$csc = 'C:\Program Files\dotnet\sdk\9.0.315\Roslyn\bincore\csc.dll'
$refs = @(Get-ChildItem (Join-Path $data 'Managed\UnityEngine') -Filter *.dll | ForEach-Object { "-r:$($_.FullName)" })
$refs += "-r:$(Join-Path $data 'NetStandard\ref\2.1.0\netstandard.dll')"
$files = @(Get-ChildItem -Recurse -Filter *.cs -File | Where-Object { $_.FullName -notmatch '\\node_modules\\' } | ForEach-Object { $_.FullName })
if (-not $files.Count) { Write-Output 'no .cs files'; exit 1 }
$out = Join-Path $env:TEMP ("unity-check-" + [guid]::NewGuid().ToString('N') + '.dll')
& dotnet $csc -nologo -noconfig -nostdlib -langversion:9.0 '-nowarn:CS0414,CS0649,CS0169,CS0067' -t:library "-out:$out" @refs @files
$code = $LASTEXITCODE
Remove-Item $out -ErrorAction SilentlyContinue
exit $code
