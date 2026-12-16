# Build graph_evolve: MSVC via vswhere/vcvars64.bat, else g++ from PATH.
#
# All translation units are compiled in one cl invocation. Headers keep the
# executors inline, so splitting the sources does not cost inlining.

$ErrorActionPreference = 'Stop'

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$exe  = Join-Path $here 'graph_evolve.exe'
$objDir = Join-Path $here 'obj'

$sources = @(
    'main.cpp', 'bench.cpp', 'graph.cpp', 'evolve.cpp', 'tasks.cpp',
    'words.cpp', 'load.cpp', 'query.cpp', 'generate.cpp', 'json.cpp',
    'print.cpp'
)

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
    $cmdLine = 'call "{0}" >nul && cl /nologo /std:c++17 /O2 /W4 /utf-8 /EHsc /Fo:"{1}\\" /Fe:"{2}" {3}' -f `
        $vcvars, $objDir, $exe, $srcArgs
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
    & $gpp.Source -std=c++17 -O3 -march=native -Wall -Wextra -o $exe @srcArgs
    if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE" }
}

Write-Host "[build] exe=$exe"
