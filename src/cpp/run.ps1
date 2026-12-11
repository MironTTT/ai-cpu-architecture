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

# UTF-8 console, or Cyrillic output from the exe/Python is mangled.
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
    if ($LASTEXITCODE -ne 0) { throw "Сборка не удалась" }
}

if (-not (Test-Path $results)) { New-Item -ItemType Directory -Path $results | Out-Null }
$log = Join-Path $results 'last_run.log'

# Find an interpreter with torch; test the real import, find_spec misses broken installs.
function Resolve-Python {
    $py = Join-Path $root '.venv\Scripts\python.exe'
    if (-not (Test-Path $py)) {
        $found = Get-Command python -ErrorAction SilentlyContinue
        if (-not $found) { throw "Не найден Python. Ожидался .venv\Scripts\python.exe" }
        $py = $found.Source
        Write-Host "Внимание: venv не найден, использую $py"
    }

    $saved = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $py -c "import torch" 2>&1 | Out-Null
    $hasTorch = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $saved
    if (-not $hasTorch) {
        throw "В интерпретаторе $py нет torch. Установи: & `"$py`" -m pip install torch"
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

    Write-Host "Обучение структуры графа"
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
        Write-Host "Обучение завершилось с кодом $trainCode — не все задачи решены на 100%."
        Write-Host "Смотрите на итог выше, а не на эту строку. Типичные случаи:"
        Write-Host "  --refine 0 оставляет add2 на 93.75% — это и есть вклад добивки;"
        Write-Host "  add8 чистым градиентом не решается вообще — см. docs/differentiable_graph.md."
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

    Write-Host "Обучение концепт-графа (дедукция на векторах концептов)"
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
        Write-Host "Концепт-обучение вернуло $conceptCode — не все задачи решены на 100%."
        Write-Host "Типичные причины: мало шагов/рестартов, --no-curriculum на цепочке,"
        Write-Host "неудачный --seed. Смотрите таблицу выше."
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

    Write-Host "Обучение словарных графов (лексикон 500 слов, вопрос по роли)"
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
        Write-Host "Словарное обучение вернуло $wordCode — не все задачи решены на 100%."
        Write-Host "svo2 и svo12 ищутся дольше: частичного сигнала нет, пока не найдено"
        Write-Host "развязывание, поэтому нужен запас в 6 слотов и рестарты."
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

    Write-Host "Обучение семантических графов (GloVe, 2000 слов, аналогии)"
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
        Write-Host "Семантическое обучение вернуло $semCode."
        Write-Host "Проверьте, что скачан GloVe: python -m diffgraph.sem_cli build"
        exit $semCode
    }

    $Graphs       = $true
    $SemanticOnly = $true
    $Rest         = @()
    Write-Host ""
}

if ($Structural) {
    $py = Resolve-Python

    Write-Host "Структурная сборка графа: add8 (ripple-carry)"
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
        throw "В $graphDir нет графов. Сначала: python -m diffgraph --all (из src/python)"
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
Write-Host "Лог: $log"
exit $code
