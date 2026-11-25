# run.ps1 — собрать (если нужно) и запустить graph_evolve, сохранив лог.
#
# Примеры:
#     .\run.ps1
#     .\run.ps1 --json
#     .\run.ps1 --evolve --from-random --gens 50
#     .\run.ps1 -Rebuild            # принудительно пересобрать
#     .\run.ps1 -Graphs             # исполнить графы, обученные в Python
#     .\run.ps1 -Train              # обучить графы в Python и сразу проверить
#     .\run.ps1 -Concepts           # обучить концепт-графы (логика) и проверить
#     .\run.ps1 -Words              # обучить словарные графы (500 слов) и проверить
#     .\run.ps1 -Semantic           # обучить семантические графы (GloVe, 2000 слов)
#     .\run.ps1 -Structural         # собрать структурный add8 и проверить его
#
# Лог пишется в results/last_run.log и одновременно печатается в консоль.

param(
    [switch]$Rebuild,
    [switch]$Graphs,
    [switch]$Train,
    [switch]$Concepts,
    [switch]$Words,
    [switch]$Semantic,
    [switch]$Structural,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

# Словарные графы лежат в той же папке, что и остальные, поэтому -Graphs после
# -Words должен брать только их: иначе один прогон смешал бы лексикон и логику.
# То же для -Semantic: у этих графов другой кодбук (GloVe), другой лексикон
# (2000 слов) и 8 ролей вместо 6 — в общую сводку их мешать нельзя.
$WordOnly     = $false
$SemanticOnly = $false

$ErrorActionPreference = 'Stop'

# Кириллица в консоли: без этого вывод exe и Python может поехать.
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

# Найти интерпретатор с torch. Проверяем именно импорт: find_spec не поймает
# битую установку.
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

# -Train: обучить структуру графа в Python (PyTorch), затем сразу проверить.
if ($Train) {
    $py = Resolve-Python

    if ($null -eq $Rest) { $Rest = @() }
    $hasTask = $false
    $hasJson = $false
    foreach ($a in $Rest) {
        if ($a -eq '--task' -or $a -eq '--all' -or $a -eq '--build') { $hasTask = $true }
        if ($a -eq '--json') { $hasJson = $true }
    }

    # По умолчанию — быстрый набор в жёстком базисе. add8 в него НЕ входит:
    # чистый градиент на нём не сходится, а один рестарт идёт минуты. maj4 в
    # него тоже не входит: она решается только вероятностным базисом, а --ops
    # один на весь запуск, поэтому её учат отдельной командой:
    #     .\run.ps1 -Train --task maj4 --ops all --nodes 6
    # Нужен add8 — собирайте структурно: .\run.ps1 -Structural
    if (-not $hasTask) {
        $Rest = @('--task', 'parity4', '--task', 'add2') + $Rest
    }
    # Сводку пишем всегда: иначе results/diff_graph_training.json отстаёт от кода.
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
        # Это не поломка скрипта: обучение вернуло «не все задачи решены».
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

# -Concepts: обучить концепт-графы (дедукция на векторах) и сразу проверить их.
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
        # Код 1 — это «не все задачи решены», а не поломка скрипта.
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

# -Words: обучить словарные графы (лексикон 500 слов, вопрос по роли) и проверить.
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
        # Код 1 — «не все задачи решены», а не поломка скрипта.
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

# -Semantic: обучить семантические графы (GloVe, 2000 слов) и проверить их.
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
    # Контрольный опыт входит в умолчание: именно он показывает, что аналогии
    # держатся на смысле (на случайных векторах 0%). Без него сводка теряет
    # главное число этапа, а стоит он ~3 минуты вместо 45 секунд.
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
    # Код возврата у sem_cli — это код поломки, а не «не все 100%»: аналогии
    # упираются в потолок геометрии GloVe (90.74%), и это штатный результат,
    # при котором sem_cli возвращает 0.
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

# -Structural: собрать структурный граф (add8, ripple-carry) и проверить его.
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

# -Graphs: исполнить все графы, которые обучил Python (results/graphs/*.json).
if ($Graphs) {
    $graphDir = Join-Path $results 'graphs'
    $semNames = @('facts1.json', 'facts2.json', 'chain.json', 'analogy.json')
    $files = @(Get-ChildItem -Path $graphDir -Filter *.json -ErrorAction SilentlyContinue |
               Where-Object { $_.Name -notlike '*.unsolved.json' } |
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

# Аргументы передаются как есть: .\run.ps1 --digits 9 --examples 500
$output = & $exe @Rest 2>&1
$code   = $LASTEXITCODE

$output | ForEach-Object { Write-Host $_ }
$output | Out-File -FilePath $log -Encoding utf8

Write-Host ""
Write-Host "Лог: $log"
exit $code
