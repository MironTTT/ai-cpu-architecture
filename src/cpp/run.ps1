# run.ps1 - build graph_evolve if needed, run it, log to results/last_run.log.
#
# Flags: -Rebuild -Graphs -Train -Concepts -Words -Semantic -Structural -Generate;
# extra args go to the exe.

param(
    [switch]$Rebuild,
    [switch]$Graphs,
    [switch]$Train,
    [switch]$Concepts,
    [switch]$Words,
    [switch]$Semantic,
    [switch]$Structural,
    [switch]$Generate,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

# All graph JSONs share one folder: -Graphs after -Words takes only svo*, and
# after -Semantic only the GloVe graphs (different codebook and lexicon).
$WordOnly     = $false
$SemanticOnly = $false

$ErrorActionPreference = 'Stop'

# UTF-8 console so exe and Python output is not mangled.
try {
    [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
    $env:PYTHONIOENCODING = 'utf-8'
} catch { }

$here    = Split-Path -Parent $MyInvocation.MyCommand.Path
$exe     = Join-Path $here 'graph_evolve.exe'
$root    = Split-Path -Parent (Split-Path -Parent $here)
$results = Join-Path $root 'results'
$pyDir   = Join-Path $root 'src\python'

if ($Rebuild -or -not (Test-Path $exe)) {
    & (Join-Path $here 'build.ps1')
    if ($LASTEXITCODE -ne 0) { throw "Build failed" }
}

if (-not (Test-Path $results)) { New-Item -ItemType Directory -Path $results | Out-Null }
$log = Join-Path $results 'last_run.log'

# Find an interpreter with torch; test the real import, find_spec misses broken installs.
function Resolve-Python {
    $py = Join-Path $root '.venv\Scripts\python.exe'
    if (-not (Test-Path $py)) {
        $found = Get-Command python -ErrorAction SilentlyContinue
        if (-not $found) { throw "Python not found. Expected .venv\Scripts\python.exe" }
        $py = $found.Source
        Write-Host "Warning: venv not found, using $py"
    }

    $saved = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $py -c "import torch" 2>&1 | Out-Null
    $hasTorch = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $saved
    if (-not $hasTorch) {
        throw "torch is not installed in $py. Run: & `"$py`" -m pip install torch"
    }
    return $py
}

if ($Train) {
    $py = Resolve-Python

    if ($null -eq $Rest) { $Rest = @() }
    $hasTask = $false
    $hasJson = $false
    foreach ($a in $Rest) {
        if ($a -eq '--task' -or $a -eq '--all' -or $a -eq '--build') { $hasTask = $true }
        if ($a -eq '--json') { $hasJson = $true }
    }

    # Defaults: parity4 + add2. add8 does not converge under pure gradient; maj4
    # needs --ops all: .\run.ps1 -Train --task maj4 --ops all --nodes 6.
    if (-not $hasTask) {
        $Rest = @('--task', 'parity4', '--task', 'add2') + $Rest
    }
    # Keep results/diff_graph_training.json in sync.
    if (-not $hasJson) { $Rest += '--json' }

    Write-Host "Training graph structure"
    Write-Host "  python: $py"
    Write-Host ""

    Push-Location $pyDir
    try {
        & $py -u -m diffgraph @Rest
        $trainCode = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    if ($trainCode -ne 0) {
        # Not a failure: training reports unsolved tasks.
        Write-Host ""
        Write-Host "Training exited with code $trainCode; not all tasks reached 100%."
        Write-Host "Read the table above rather than this line. Common cases:"
        Write-Host "  --refine 0 leaves add2 at 93.75%; that is what refinement contributes;"
        Write-Host "  add8 does not solve with gradient alone; see docs/differentiable_graph.md."
        exit $trainCode
    }

    $Graphs = $true
    $Rest   = @()
    Write-Host ""
}

if ($Concepts) {
    $py = Resolve-Python

    if ($null -eq $Rest) { $Rest = @() }
    $hasTask = $false
    $hasJson = $false
    foreach ($a in $Rest) {
        if ($a -eq '--task' -or $a -eq '--all') { $hasTask = $true }
        if ($a -eq '--json') { $hasJson = $true }
    }
    if (-not $hasTask) { $Rest = @('--all') + $Rest }
    if (-not $hasJson) { $Rest += '--json' }

    Write-Host "Training the concept graph (deduction on concept vectors)"
    Write-Host "  python: $py"
    Write-Host ""

    Push-Location $pyDir
    try {
        & $py -u -m diffgraph.concept_cli @Rest
        $conceptCode = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    if ($conceptCode -ne 0) {
        Write-Host ""
        Write-Host "Concept training exited with code $conceptCode; not all tasks reached 100%."
        Write-Host "Common causes: too few steps or restarts, --no-curriculum on the chain,"
        Write-Host "an unlucky --seed. See the table above."
        exit $conceptCode
    }

    $Graphs = $true
    $Rest   = @()
    Write-Host ""
}

if ($Words) {
    $py = Resolve-Python

    if ($null -eq $Rest) { $Rest = @() }
    $hasTask = $false
    $hasJson = $false
    foreach ($a in $Rest) {
        if ($a -eq '--task' -or $a -eq '--all') { $hasTask = $true }
        if ($a -eq '--json') { $hasJson = $true }
    }
    if (-not $hasTask) { $Rest = @('--all') + $Rest }
    if (-not $hasJson) { $Rest += '--json' }

    Write-Host "Training word graphs (500-word lexicon, question by role)"
    Write-Host "  python: $py"
    Write-Host ""

    Push-Location $pyDir
    try {
        & $py -u -m diffgraph.word_cli @Rest
        $wordCode = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    if ($wordCode -ne 0) {
        Write-Host ""
        Write-Host "Word training exited with code $wordCode; not all tasks reached 100%."
        Write-Host "svo2 and svo12 take longer: there is no partial signal until"
        Write-Host "unbinding is found, so they need 6 spare slots and restarts."
        exit $wordCode
    }

    $Graphs   = $true
    $WordOnly = $true
    $Rest     = @()
    Write-Host ""
}

if ($Semantic) {
    $py = Resolve-Python

    if ($null -eq $Rest) { $Rest = @() }
    $hasTask = $false
    $hasJson = $false
    $hasAblate = $false
    foreach ($a in $Rest) {
        if ($a -eq '--task' -or $a -eq '--all') { $hasTask = $true }
        if ($a -eq '--json') { $hasJson = $true }
        if ($a -eq '--ablate') { $hasAblate = $true }
    }
    if (-not $hasTask) { $Rest = @('--all') + $Rest }
    if (-not $hasJson) { $Rest += '--json' }
    # Ablation on by default: proves analogies rest on meaning (0% on random vectors).
    if (-not $hasAblate) { $Rest += '--ablate'; $Rest += 'both' }

    Write-Host "Training semantic graphs (GloVe, 2000 words, analogies)"
    Write-Host "  python: $py"
    Write-Host ""

    Push-Location $pyDir
    try {
        & $py -u -m diffgraph.sem_cli train @Rest
        $semCode = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    # Non-zero = real failure, not "not 100%": GloVe caps analogies at 90.74% (normal, code 0).
    if ($semCode -ne 0) {
        Write-Host ""
        Write-Host "Semantic training exited with code $semCode."
        Write-Host "Check that GloVe is downloaded: python -m diffgraph.sem_cli build"
        exit $semCode
    }

    $Graphs       = $true
    $SemanticOnly = $true
    $Rest         = @()
    Write-Host ""
}

if ($Structural) {
    $py = Resolve-Python

    Write-Host "Structural graph build: add8 (ripple-carry)"
    Write-Host "  python: $py"
    Write-Host ""

    Push-Location $pyDir
    try {
        & $py -u -m diffgraph --task add8 --build
        $buildCode = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    if ($buildCode -ne 0) { exit $buildCode }

    $Graphs = $true
    $Rest   = @()
    Write-Host ""
}

if ($Graphs) {
    $graphDir = Join-Path $results 'graphs'
    $semNames = @('facts1.json', 'facts2.json', 'chain.json', 'analogy.json')
    $files = @(Get-ChildItem -Path $graphDir -Filter *.json -ErrorAction SilentlyContinue |
               Where-Object { $_.Name -notlike '*.unsolved.json' } |
               Where-Object { $_.Name -notlike 'graphgpt*.json' } |
               Where-Object { -not $WordOnly -or $_.Name -like 'svo*' } |
               Where-Object { -not $SemanticOnly -or $semNames -contains $_.Name } |
               Where-Object { $SemanticOnly -or $WordOnly -or $semNames -notcontains $_.Name } |
               Sort-Object Name)
    if ($files.Count -eq 0) {
        throw "No graphs in $graphDir. First run: python -m diffgraph --all (from src/python)"
    }
    $Rest = @()
    foreach ($f in $files) { $Rest += '--load'; $Rest += $f.FullName }
    $Rest += '--json'
}

if ($Generate) {
    if ($null -eq $Rest) { $Rest = @() }
    # Stage 10: the deep state-space graph (512-wide state, 6 layers).
    $Rest = @('--generate', (Join-Path $results 'graphs\graphgpt-deep.json')) + $Rest
}

$output = & $exe @Rest 2>&1
$code   = $LASTEXITCODE

$output | ForEach-Object { Write-Host $_ }
$output | Out-File -FilePath $log -Encoding utf8

Write-Host ""
Write-Host "Log: $log"
exit $code
