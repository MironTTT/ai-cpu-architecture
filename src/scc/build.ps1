# Build the SCC prototype: MSVC via vswhere/vcvars64.bat, else g++ from PATH.

$ErrorActionPreference = 'Stop'

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$exe = Join-Path $here 'scc.exe'
$objDir = Join-Path $here 'obj'
$sources = @(
    'blackboard.cpp', 'protocol.cpp', 'logic.cpp', 'tools.cpp', 'platform.cpp',
    'verifier.cpp', 'circuits.cpp', 'router.cpp', 'engine.cpp', 'demos.cpp',
    'selftest.cpp', 'report.cpp', 'main.cpp'
)

foreach ($source in $sources) {
    if (-not (Test-Path (Join-Path $here $source))) { throw "missing source: $source" }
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
    foreach ($path in $known) { if (Test-Path $path) { return $path } }
    return $null
}

$vcvars = Find-Vcvars
if (Test-Path $objDir) { Remove-Item $objDir -Recurse -Force }
New-Item -ItemType Directory -Path $objDir | Out-Null

if ($vcvars) {
    Write-Host "[build] compiler=msvc vcvars=$vcvars"
    $flags = '/nologo /std:c++17 /O2 /W4 /utf-8 /EHsc /wd4324'
    $lines = @("call `"$vcvars`" >nul")
    $objects = @()
    foreach ($source in $sources) {
        $obj = Join-Path $objDir ($source -replace '\.cpp$', '.obj')
        $objects += $obj
        $lines += ('cl {0} /c /Fo:"{1}" "{2}"' -f $flags, $obj, (Join-Path $here $source))
        $lines += 'if errorlevel 1 exit /b %errorlevel%'
    }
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
    foreach ($source in $sources) {
        $obj = Join-Path $objDir ($source -replace '\.cpp$', '.obj')
        & $gpp.Source '-std=c++17' '-O2' '-Wall' '-Wextra' '-c' (Join-Path $here $source) '-o' $obj
        if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE ($source)" }
        $objs += $obj
    }
    $linkArgs = @('-std=c++17', '-O2', '-o', $exe) + $objs
    if ($env:OS -eq 'Windows_NT') { $linkArgs += '-lpsapi' }
    & $gpp.Source @linkArgs
    if ($LASTEXITCODE -ne 0) { throw "g++ exit=$LASTEXITCODE (link)" }
}

Remove-Item $objDir -Recurse -Force
Write-Host "[build] exe=$exe"
