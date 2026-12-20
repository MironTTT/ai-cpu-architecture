# Build the BARE prototype. All translation units stay on the baseline ISA
# except hv_avx2.cpp, which is compiled with AVX2 and selected at runtime.

$ErrorActionPreference = 'Stop'

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$exe = Join-Path $here 'bare.exe'
$objDir = Join-Path $here 'obj'

$sources = @('main.cpp', 'bench.cpp', 'hv.cpp', 'memory.cpp', 'fuzzy.cpp', 'model.cpp', 'data.cpp')
$avx2Source = 'hv_avx2.cpp'
$avx512Source = 'hv_avx512.cpp'
$normalSources = $sources

foreach ($s in ($sources + @($avx2Source, $avx512Source))) {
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
        'D:\Visual C++\VC\Auxiliary\Build\vcvars64.bat'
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
    $avx2Obj = Join-Path $objDir 'hv_avx2.obj'
    $avx512Path = Join-Path $here $avx512Source
    $avx512Obj = Join-Path $objDir 'hv_avx512.obj'
    $objArgs = (($sources | ForEach-Object {
        '"' + (Join-Path $objDir ($_.Replace('.cpp', '.obj'))) + '"'
    }) + @('"' + $avx2Obj + '"', '"' + $avx512Obj + '"')) -join ' '
    $baseFlags = '/nologo /std:c++17 /O2 /W4 /utf-8 /EHsc /wd4324'
    $cmdLine = ('call "{0}" >nul && cl {1} /c /Fo:"{2}\\" {3} && ' +
                'cl {1} /arch:AVX2 /fp:fast /c /Fo:"{4}" "{5}" && ' +
                '((cl {1} /arch:AVX512 /fp:fast /c /Fo:"{8}" "{9}") || ' +
                '(cl {1} /DBARE_NO_AVX512 /fp:fast /c /Fo:"{8}" "{9}")) && ' +
                'link /nologo /OUT:"{6}" {7}') -f `
        $vcvars, $baseFlags, $objDir, $normalArgs, $avx2Obj, $avx2Path, $exe, $objArgs, $avx512Obj, $avx512Path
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
    $avx2Obj = Join-Path $objDir 'hv_avx2.obj'
    & $gpp.Source -std=c++17 -O3 -Wall -Wextra -mavx2 -mfma -mbmi2 `
        -c (Join-Path $here $avx2Source) -o $avx2Obj
    if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE ($avx2Source)" }
    $objs += $avx2Obj
    $avx512Obj = Join-Path $objDir 'hv_avx512.obj'
    & $gpp.Source -std=c++17 -O3 -Wall -Wextra -mavx512f -mavx512vl -mavx512vpopcntdq `
        -c (Join-Path $here $avx512Source) -o $avx512Obj
    if ($LASTEXITCODE -ne 0) {
        & $gpp.Source -std=c++17 -O3 -Wall -Wextra -DBARE_NO_AVX512 `
            -c (Join-Path $here $avx512Source) -o $avx512Obj
        if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE ($avx512Source)" }
    }
    $objs += $avx512Obj
    & $gpp.Source -std=c++17 -O3 -pthread -o $exe @objs
    if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE (link)" }
    Remove-Item $objDir -Recurse -Force
}

Write-Host "[build] exe=$exe"
