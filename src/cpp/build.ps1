# Build graph_evolve: MSVC via vswhere/vcvars64.bat, else g++ from PATH.
#
# All translation units except kernels_avx2.cpp use the baseline instruction set.
# kernels_avx2.cpp is compiled with AVX2/FMA; the runtime dispatcher in
# kernels.cpp selects it only when the CPU reports support, so the same binary
# keeps the scalar fallback.

$ErrorActionPreference = 'Stop'

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$exe  = Join-Path $here 'graph_evolve.exe'
$objDir = Join-Path $here 'obj'

$sources = @(
    'main.cpp', 'bench.cpp', 'graph.cpp', 'evolve.cpp', 'tasks.cpp',
    'words.cpp', 'load.cpp', 'query.cpp', 'generate.cpp', 'chat.cpp',
    'json.cpp', 'print.cpp', 'kernels.cpp', 'kernels_avx2.cpp'
)
$avx2Source = 'kernels_avx2.cpp'
$normalSources = $sources | Where-Object { $_ -ne $avx2Source }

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
    $normalArgs = ($normalSources | ForEach-Object { '"' + (Join-Path $here $_) + '"' }) -join ' '
    $avx2Path = Join-Path $here $avx2Source
    $avx2Obj = Join-Path $objDir 'kernels_avx2.obj'
    $objArgs = ($sources | ForEach-Object {
        '"' + (Join-Path $objDir ($_.Replace('.cpp', '.obj'))) + '"'
    }) -join ' '
    $baseFlags = '/nologo /std:c++17 /O2 /W4 /utf-8 /EHsc'
    $cmdLine = ('call "{0}" >nul && cl {1} /c /Fo:"{2}\\" {3} && ' +
                'cl {1} /arch:AVX2 /fp:fast /c /Fo:"{4}" "{5}" && ' +
                'link /nologo /OUT:"{6}" {7}') -f `
        $vcvars, $baseFlags, $objDir, $normalArgs, $avx2Obj, $avx2Path, $exe, $objArgs
    & cmd.exe /c $cmdLine
    if ($LASTEXITCODE -ne 0) { throw "cl.exe exit=$LASTEXITCODE" }
    Remove-Item $objDir -Recurse -Force
} else {
    $gpp = Get-Command g++ -ErrorAction SilentlyContinue
    if (-not $gpp) {
        throw "no compiler found: neither MSVC (vswhere/vcvars64.bat) nor g++ in PATH"
    }
    Write-Host "[build] compiler=g++ path=$($gpp.Source)"
    if (Test-Path $objDir) { Remove-Item $objDir -Recurse -Force }
    New-Item -ItemType Directory -Path $objDir | Out-Null
    $objs = @()
    foreach ($s in $normalSources) {
        $obj = Join-Path $objDir ($s.Replace('.cpp', '.obj'))
        & $gpp.Source -std=c++17 -O3 -Wall -Wextra -c (Join-Path $here $s) -o $obj
        if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE ($s)" }
        $objs += $obj
    }
    $avx2Obj = Join-Path $objDir 'kernels_avx2.obj'
    & $gpp.Source -std=c++17 -O3 -Wall -Wextra -mavx2 -mfma -ffast-math `
        -c (Join-Path $here $avx2Source) -o $avx2Obj
    if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE ($avx2Source)" }
    $objs += $avx2Obj
    & $gpp.Source -std=c++17 -O3 -o $exe @objs
    if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE (link)" }
    Remove-Item $objDir -Recurse -Force
}

Write-Host "[build] exe=$exe"
