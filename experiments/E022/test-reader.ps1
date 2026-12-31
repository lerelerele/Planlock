param(
    [Parameter(Mandatory=$true)] [string]$Build,
    [string]$VisualStudio = "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community"
)
$ErrorActionPreference="Stop"
$env:VSROOT=(Resolve-Path $VisualStudio).Path
$env:PLCODE=$PSScriptRoot
$src=(Resolve-Path -LiteralPath "$Build/src/src/llama-moe-cache.cpp").Path
if ((Get-FileHash $src).Hash -ne "26B1F92B024D5006C9CAAFDFB7D3D8DC6BA97E321CA16A871AC75A30BF12894C"){
    throw "La fuente no coincide con E0.22"
}
$s=[IO.File]::ReadAllText($src)
function Get-PlanlockSection([string]$From,[string]$Until){
    $start=$s.IndexOf($From,[StringComparison]::Ordinal)
    $end=$s.IndexOf($Until,$start,[StringComparison]::Ordinal)
    if ($start -lt 0 -or $end -lt $start){throw "No se encontró el fragmento del lector"}
    $s.Substring($start,$end-$start)
}
$prefix=Get-PlanlockSection 'struct moe_cache_reader {' '    moe_cache_reader('
$lookup=Get-PlanlockSection '    const file * find(' '    static bool read_piece('
$body=Get-PlanlockSection '    // Only complete, non-overlapping MoE fills' '// process-wide ref-counted host-buffer'
$shim=@'
    bool delay_first=false;
    size_t failed_offset=size_t(-1);
    bool read_piece(const piece & p) {
        if (delay_first && p.offs==0) {
            std::unique_lock<std::mutex> lock(mutex);
            assert(cv_done.wait_for(lock,std::chrono::seconds(2),[&]{return !completed.empty();}));
        }
        if (p.offs==failed_offset) return false;
        std::memcpy(p.buf,p.fd+p.offs,p.n_need);
        return true;
    }
'@
$out=(New-Item -ItemType Directory -Path "$Build/reader-$([guid]::NewGuid().ToString('N'))").FullName
($prefix.Replace('2ull*1024*1024','256ull')+$lookup+$shim+[Environment]::NewLine+$body) | Set-Content "$out/reader_impl.h" -Encoding utf8
@'
@echo off
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cd /d "%~dp0"
cl /nologo /O2 /EHsc /std:c++17 /utf-8 /I. "%PLCODE%\test_reader.cpp" /Fe:reader_test.exe
if errorlevel 1 exit /b 1
reader_test.exe
exit /b %errorlevel%
'@ | Set-Content "$out/check.cmd" -Encoding ascii
& "$out/check.cmd"
if ($LASTEXITCODE -ne 0){throw "Falló el lector simulado"}
