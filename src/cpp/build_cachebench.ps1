# Build cachebench (cache-residency experiment).
#
# MSVC via vcvars64.bat, else g++ from PATH. Only json.cpp is needed for the
# graph/codebook loaders; cachebench.cpp carries its own inference kernels.
# -Avx2 builds cachebench_avx2.exe with explicit AVX2/FMA dot products; the
# default build stays scalar, matching the rest of the project.

param([switch]$Avx2)

$ErrorActionPreference = 'Stop'

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$exe  = Join-Path $here ($(if ($Avx2) { 'cachebench_avx2.exe' } else { 'cachebench.exe' }))
$objDir = Join-Path $here ($(if ($Avx2) { 'obj_cachebench_avx2' } else { 'obj_cachebench' }))

$sources = @('cachebench.cpp', 'json.cpp')

foreach ($s in $sources) {
    if (-not (Test-Path (Join-Path $here $s))) { throw "missing source: $s" }
}

function Find-Vcvars {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $inst = & $vswhere -latest -products * `
                    -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
                    -property installationPath 2>$null
        if ($inst) {
            $candidate = Join-Path $inst 'VC\Auxiliary\Build\vcvars64.bat'
            if (Test-Path $candidate) { return $candidate }
        }
    }
    $known = @(
        'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat',
        'C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat',
        'C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat',
        'C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat',
        'C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat',
        'C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
    )
    foreach ($p in $known) { if (Test-Path $p) { return $p } }
    return $null
}

$vcvars = Find-Vcvars

if ($vcvars) {
    if (Test-Path $objDir) { Remove-Item $objDir -Recurse -Force }
    New-Item -ItemType Directory -Path $objDir | Out-Null
    Write-Host "[build] compiler=msvc vcvars=$vcvars"
    $srcArgs = ($sources | ForEach-Object { '"' + (Join-Path $here $_) + '"' }) -join ' '
    $archFlags = if ($Avx2) { '/arch:AVX2 /fp:fast' } else { '' }
    $cmdLine = 'call "{0}" >nul && cl /nologo /std:c++17 /O2 {4} /W4 /utf-8 /EHsc /Fo:"{1}\\" /Fe:"{2}" {3}' -f `
        $vcvars, $objDir, $exe, $srcArgs, $archFlags
    & cmd.exe /c $cmdLine
    if ($LASTEXITCODE -ne 0) { throw "cl.exe exit=$LASTEXITCODE" }
    Remove-Item $objDir -Recurse -Force
} else {
    $gpp = Get-Command g++ -ErrorAction SilentlyContinue
    if (-not $gpp) {
        throw "no compiler found: neither MSVC (vswhere/vcvars64.bat) nor g++ in PATH"
    }
    Write-Host "[build] compiler=g++ path=$($gpp.Source)"
    $srcArgs = $sources | ForEach-Object { Join-Path $here $_ }
    $archFlags = if ($Avx2) { @('-mavx2', '-mfma', '-ffast-math') } else { @() }
    & $gpp.Source -std=c++17 -O3 -Wall -Wextra -o $exe @archFlags @srcArgs
    if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE" }
}

Write-Host "[build] exe=$exe"
