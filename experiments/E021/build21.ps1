param(
    [Parameter(Mandatory=$true)] [string]$Archive,
    [Parameter(Mandatory=$true)] [string]$Data,
    [Parameter(Mandatory=$true)] [string]$Output,
    [string]$Python = "python",
    [string]$VisualStudio = "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community"
)
$ErrorActionPreference="Stop"
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:VSROOT=(Resolve-Path $VisualStudio).Path
$env:PLCODE=$PSScriptRoot
$vc=Join-Path $env:VSROOT 'VC/Tools/MSVC/14.29.30133/bin/Hostx64/x64'
$archivePath=(Resolve-Path -LiteralPath $Archive).Path
$dataPath=(Resolve-Path -LiteralPath $Data).Path
$engine=Join-Path $dataPath 'E019/engine'
if (Test-Path -LiteralPath $Output){ throw "Se necesita una carpeta de salida nueva" }
$folder=(New-Item -ItemType Directory -Path $Output).FullName
$testEngine=Join-Path $folder 'engine'
function Get-PlanlockExports([string]$dll) {
    $symbols=& "$vc/dumpbin.exe" /exports "$dll"
    if ($LASTEXITCODE -ne 0){ throw "No se pudieron leer las exportaciones" }
    $symbols | ForEach-Object { if ($_ -match '^\s*\d+\s+[0-9A-F]+\s+[0-9A-F]{8}\s+(\S+)'){ $Matches[1] } }
}
& $Python "$PSScriptRoot/build21.py" $archivePath $dataPath $folder
if ($LASTEXITCODE -ne 0){ throw "Error al preparar o verificar el origen" }
foreach($module in @('ggml','ggml-base')){
    $names=@(Get-PlanlockExports "$engine/$module.dll")
    if ($names.Count -lt 12){ throw 'Símbolos incompletos' }
    (@("LIBRARY $module.dll",'EXPORTS')+$names) | Set-Content "$folder/src/$module.def" -Encoding ascii
}
foreach ($n in @("compile.cmd","CMakeLists.txt")){
    Get-Content -LiteralPath "$PSScriptRoot/$n" -Encoding utf8 | Set-Content "$folder/src/$n" -Encoding ascii
}
& "$folder/src/compile.cmd"
if ($LASTEXITCODE -ne 0){throw 'Falló la compilación'}
$diff=Compare-Object (Get-PlanlockExports "$engine/llama.dll") (Get-PlanlockExports "$folder/build/src/llama.dll")
if ($diff) { throw 'Exportaciones distintas' }
New-Item -ItemType Directory -Path $testEngine |Out-Null
Get-ChildItem -LiteralPath $engine -File | Where-Object { $_.Name -ne 'llama.dll' -and $_.Extension -in @('.exe','.dll','.txt') } | Copy-Item -Destination $testEngine
Copy-Item -LiteralPath "$folder/build/src/llama.dll" -Destination $testEngine
Copy-Item -LiteralPath "$folder/src/LICENSE" -Destination "$testEngine/LICENSE-llama.cpp.txt"
Get-FileHash "$testEngine/llama.dll" | Select-Object -ExpandProperty Hash
& $Python "$PSScriptRoot/build21.py" $archivePath $dataPath $folder --replay
if ($LASTEXITCODE -ne 0){throw 'Falló la simulación'}
