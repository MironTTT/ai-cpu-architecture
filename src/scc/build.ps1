# Build the SCC prototype: MSVC via vswhere/vcvars64.bat, else g++ from PATH.
# SCC links the BARE hypervector kernels and fuzzy memory used by RETRIEVE_ASSOC.

$ErrorActionPreference = 'Stop'

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent (Split-Path -Parent $here)
$exe = Join-Path $here 'scc.exe'
$objDir = Join-Path $here 'obj'
$bare = Join-Path $root 'src\bare'

$sccSources = @(
    'blackboard.cpp', 'protocol.cpp', 'logic.cpp', 'tools.cpp', 'platform.cpp',
    'verifier.cpp', 'circuits.cpp', 'router.cpp', 'facts.cpp', 'engine.cpp',
    'demos.cpp', 'selftest.cpp', 'report.cpp', 'router_train.cpp', 'main.cpp'
)
$bareSources = @('hv.cpp', 'fuzzy.cpp')
$avx2Source = Join-Path $bare 'hv_avx2.cpp'
$avx512Source = Join-Path $bare 'hv_avx512.cpp'

foreach ($source in ($sccSources + @('scc_ast_tool.py'))) {
    if (-not (Test-Path (Join-Path $here $source))) { throw "missing file: $source" }
}
foreach ($source in $bareSources) {
    if (-not (Test-Path (Join-Path $bare $source))) { throw "missing BARE source: $source" }
}
foreach ($source in @($avx2Source, $avx512Source)) {
    if (-not (Test-Path $source)) { throw "missing BARE source: $source" }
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
        'C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat',
        'D:\Visual C++\VC\Auxiliary\Build\vcvars64.bat'
    )
    foreach ($path in $known) { if (Test-Path $path) { return $path } }
    return $null
}

if (Test-Path $objDir) { Remove-Item $objDir -Recurse -Force }
New-Item -ItemType Directory -Path $objDir | Out-Null

$vcvars = Find-Vcvars
if ($vcvars) {
    Write-Host "[build] compiler=msvc vcvars=$vcvars"
    $flags = '/nologo /std:c++17 /O2 /W4 /utf-8 /EHsc /wd4324'
    $lines = @("call `"$vcvars`" >nul")
    $objects = @()
    foreach ($source in $sccSources) {
        $obj = Join-Path $objDir ($source -replace '\.cpp$', '.obj')
        $objects += $obj
        $lines += ('cl {0} /c /Fo:"{1}" "{2}"' -f $flags, $obj, (Join-Path $here $source))
        $lines += 'if errorlevel 1 exit /b %errorlevel%'
    }
    foreach ($source in $bareSources) {
        $obj = Join-Path $objDir ('bare_' + ($source -replace '\.cpp$', '.obj'))
        $objects += $obj
        $lines += ('cl {0} /c /Fo:"{1}" "{2}"' -f $flags, $obj, (Join-Path $bare $source))
        $lines += 'if errorlevel 1 exit /b %errorlevel%'
    }
    $avx2Obj = Join-Path $objDir 'bare_hv_avx2.obj'
    $avx512Obj = Join-Path $objDir 'bare_hv_avx512.obj'
    $objects += $avx2Obj
    $objects += $avx512Obj
    $lines += ('cl {0} /arch:AVX2 /fp:fast /c /Fo:"{1}" "{2}"' -f $flags, $avx2Obj, $avx2Source)
    $lines += 'if errorlevel 1 exit /b %errorlevel%'
    $lines += ('(cl {0} /arch:AVX512 /fp:fast /c /Fo:"{1}" "{2}" || cl {0} /DBARE_NO_AVX512 /fp:fast /c /Fo:"{1}" "{2}")' -f $flags, $avx512Obj, $avx512Source)
    $lines += 'if errorlevel 1 exit /b %errorlevel%'
    $objectsQuoted = ($objects | ForEach-Object { '"' + $_ + '"' }) -join ' '
    $lines += ('link /nologo /OUT:"{0}" {1}' -f $exe, $objectsQuoted)
    $batch = Join-Path $objDir 'build.bat'
    Set-Content -Path $batch -Value $lines -Encoding ASCII
    & cmd.exe /c $batch
    if ($LASTEXITCODE -ne 0) { throw "scc build failed exit=$LASTEXITCODE" }
} else {
    $gpp = Get-Command g++ -ErrorAction SilentlyContinue
    if (-not $gpp) {
        throw "no compiler found: neither MSVC (vswhere/vcvars64.bat) nor g++ in PATH"
    }
    Write-Host "[build] compiler=g++ path=$($gpp.Source)"
    $objs = @()
    foreach ($source in $sccSources) {
        $obj = Join-Path $objDir ($source -replace '\.cpp$', '.obj')
        & $gpp.Source '-std=c++17' '-O2' '-Wall' '-Wextra' '-c' (Join-Path $here $source) '-o' $obj
        if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE ($source)" }
        $objs += $obj
    }
    foreach ($source in $bareSources) {
        $obj = Join-Path $objDir ('bare_' + ($source -replace '\.cpp$', '.obj'))
        & $gpp.Source '-std=c++17' '-O3' '-Wall' '-Wextra' '-c' (Join-Path $bare $source) '-o' $obj
        if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE ($source)" }
        $objs += $obj
    }
    $avx2Obj = Join-Path $objDir 'bare_hv_avx2.obj'
    & $gpp.Source '-std=c++17' '-O3' '-Wall' '-Wextra' '-mavx2' '-mfma' '-mbmi2' `
        '-c' $avx2Source '-o' $avx2Obj
    if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE (hv_avx2)" }
    $objs += $avx2Obj
    $avx512Obj = Join-Path $objDir 'bare_hv_avx512.obj'
    & $gpp.Source '-std=c++17' '-O3' '-Wall' '-Wextra' '-mavx512f' '-mavx512vl' `
        '-mavx512vpopcntdq' '-c' $avx512Source '-o' $avx512Obj
    if ($LASTEXITCODE -ne 0) {
        & $gpp.Source '-std=c++17' '-O3' '-DBARE_NO_AVX512' '-c' $avx512Source '-o' $avx512Obj
        if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE (hv_avx512)" }
    }
    $objs += $avx512Obj
    $linkArgs = @('-std=c++17', '-O2', '-o', $exe) + $objs
    if ($env:OS -eq 'Windows_NT') { $linkArgs += '-lpsapi' } else { $linkArgs += '-pthread' }
    & $gpp.Source @linkArgs
    if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE (link)" }
}

Remove-Item $objDir -Recurse -Force
Write-Host "[build] exe=$exe"
