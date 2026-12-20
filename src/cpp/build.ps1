# Build graph_evolve: MSVC via vswhere/vcvars64.bat, else g++ from PATH.
#
# The hybrid chat mode links the BARE model sources from ../bare.  Only the
# AVX2/FMA kernels (graph int8 and BARE hypervectors) and the AVX-512 VPOPCNT
# kernel are compiled with wider ISA flags; the runtime dispatchers keep their
# scalar fallbacks.

$ErrorActionPreference = 'Stop'

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$bareDir = Join-Path (Split-Path -Parent $here) 'bare'
$exe  = Join-Path $here 'graph_evolve.exe'
$objDir = Join-Path $here 'obj'

$baseSources = @(
    'main.cpp', 'bench.cpp', 'graph.cpp', 'evolve.cpp', 'tasks.cpp',
    'words.cpp', 'load.cpp', 'query.cpp', 'generate.cpp', 'chat.cpp',
    'json.cpp', 'print.cpp', 'kernels.cpp'
)
$bareSources = @('hv.cpp', 'memory.cpp', 'fuzzy.cpp', 'model.cpp', 'data.cpp')

$units = @()
foreach ($s in $baseSources) { $units += @{ Src = Join-Path $here $s; Obj = ($s -replace '\.cpp$', '.obj'); Kind = 'base' } }
foreach ($s in $bareSources) { $units += @{ Src = Join-Path $bareDir $s; Obj = ($s -replace '\.cpp$', '.obj'); Kind = 'base' } }
$units += @{ Src = Join-Path $here 'kernels_avx2.cpp'; Obj = 'kernels_avx2.obj'; Kind = 'avx2' }
$units += @{ Src = Join-Path $bareDir 'hv_avx2.cpp'; Obj = 'hv_avx2.obj'; Kind = 'avx2' }
$units += @{ Src = Join-Path $bareDir 'hv_avx512.cpp'; Obj = 'hv_avx512.obj'; Kind = 'avx512' }

foreach ($u in $units) {
    if (-not (Test-Path $u.Src)) { throw "missing source: $($u.Src)" }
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
    $baseFlags = '/nologo /std:c++17 /O2 /W4 /utf-8 /EHsc /wd4324'
    $baseCmds = @()
    $avx2Cmds = @()
    foreach ($u in $units) {
        if ($u.Kind -eq 'avx512') { continue }
        $flags = $baseFlags
        if ($u.Kind -eq 'avx2') { $flags += ' /arch:AVX2 /fp:fast' }
        $cmd = ('cl {0} /c /Fo:"{1}" "{2}"' -f $flags, (Join-Path $objDir $u.Obj), $u.Src)
        if ($u.Kind -eq 'avx2') { $avx2Cmds += $cmd } else { $baseCmds += $cmd }
    }
    $cmdLine = ('call "{0}" >nul && ' -f $vcvars) + ($baseCmds -join ' && ') + ' && ' + ($avx2Cmds -join ' && ')
    & cmd.exe /c $cmdLine
    if ($LASTEXITCODE -ne 0) { throw "cl.exe exit=$LASTEXITCODE" }

    $avx512 = $units | Where-Object { $_.Kind -eq 'avx512' }
    $avx512Obj = Join-Path $objDir $avx512.Obj
    $avx512Cmd = ('call "{0}" >nul && cl {1} /arch:AVX512 /fp:fast /c /Fo:"{2}" "{3}"' -f $vcvars, $baseFlags, $avx512Obj, $avx512.Src)
    & cmd.exe /c $avx512Cmd
    if ($LASTEXITCODE -ne 0) {
        $avx512Fallback = ('call "{0}" >nul && cl {1} /DBARE_NO_AVX512 /fp:fast /c /Fo:"{2}" "{3}"' -f $vcvars, $baseFlags, $avx512Obj, $avx512.Src)
        & cmd.exe /c $avx512Fallback
        if ($LASTEXITCODE -ne 0) { throw "cl.exe exit=$LASTEXITCODE (hv_avx512)" }
    }

    $objArgs = ($units | ForEach-Object { '"' + (Join-Path $objDir $_.Obj) + '"' }) -join ' '
    $linkCmd = ('call "{0}" >nul && link /nologo /OUT:"{1}" {2}' -f $vcvars, $exe, $objArgs)
    & cmd.exe /c $linkCmd
    if ($LASTEXITCODE -ne 0) { throw "link.exe exit=$LASTEXITCODE" }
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
    foreach ($u in $units) {
        $obj = Join-Path $objDir $u.Obj
        $flags = @('-std=c++17', '-O3', '-Wall', '-Wextra')
        if ($u.Kind -eq 'avx2') { $flags += @('-mavx2', '-mfma', '-ffast-math') }
        if ($u.Kind -eq 'avx512') {
            & $gpp.Source @flags '-mavx512f' '-mavx512vl' '-mavx512vpopcntdq' '-c' $u.Src '-o' $obj
            if ($LASTEXITCODE -ne 0) {
                & $gpp.Source @flags '-DBARE_NO_AVX512' '-c' $u.Src '-o' $obj
            }
        } else {
            & $gpp.Source @flags '-c' $u.Src '-o' $obj
        }
        if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE ($($u.Src))" }
        $objs += $obj
    }
    & $gpp.Source '-std=c++17' '-O3' '-pthread' '-o' $exe @objs
    if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE (link)" }
    Remove-Item $objDir -Recurse -Force
}

Write-Host "[build] exe=$exe"
