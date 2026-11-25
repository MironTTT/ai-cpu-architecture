"""CLI этапа 7: семантическое концепт-пространство — обучение и экспорт в C++.

Примеры
-------
::

    python -m diffgraph.sem_cli build                     # собрать кодбук и показать соседей
    python -m diffgraph.sem_cli neighbours --word dog      # кто рядом с «собакой»
    python -m diffgraph.sem_cli train --task facts1        # один факт, три вопроса
    python -m diffgraph.sem_cli train --all --json         # все четыре задачи + сводка
    python -m diffgraph.sem_cli train --all --ablate       # контрольный опыт
    python -m diffgraph.sem_cli demo --graph results/graphs/analogy.json

Что важно понять из вывода
--------------------------
* Точность **100%** на ``facts1``/``facts2``/``chain`` — это про алгебру: ответ
  восстанавливается развязыванием, и он остаётся 100% даже на случайных
  векторах. Значит, сам по себе этот результат о смысле ничего не говорит.
* Точность на ``analogy`` — это про смысл: она падает до нуля, если те же
  векторы приписать другим словам (``--ablate shuf``) или взять случайные
  (``--ablate rand``). Вот это и есть проверка «граф опирается на семантику».
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .csexport import CONCEPT_OPS  # noqa: F401  (документирует базис)
from .semantic import (
    DEFAULT_DIM,
    DEFAULT_VOCAB,
    SPACE_DIR,
    get_semantic_space,
    space_path,
)
from .semtask import TASKS, get_semantic_task
from .wsexport import analyze_word
from .wstrain import WordTrainConfig, train_word

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"

#: Конфигурация под каждую задачу.
#:
#: ``tau_start=3.0`` и ``hard_start=0.6`` — отличие от этапа 6. Причина
#: измеренная: на ``analogy`` и ``chain`` поиск структуры с параметрами этапа 6
#: (``tau_start=2.0``, ``hard_start=0.35``) застревал на неполном решении
#: (57% вместо 91%), потому что температура падала раньше, чем граф успевал
#: попробовать второй узел. Более долгая «мягкая» фаза стоит нескольких секунд
#: и снимает проблему. Параметры этапа 6 при этом не меняются — там они
#: подобраны под 45 000 строк.
CFG: dict[str, dict] = {
    "facts1": dict(n_nodes=3, steps=600, restarts=3, ops="soft", stop_nodes=2),
    "facts2": dict(n_nodes=5, steps=800, restarts=3, ops="soft", stop_nodes=4),
    "chain": dict(n_nodes=3, steps=600, restarts=3, ops="soft", stop_nodes=2),
    "analogy": dict(n_nodes=3, steps=600, restarts=3, ops="affine", stop_nodes=2),
}
COMMON = dict(tau_start=3.0, hard_start=0.6, lr=0.05, batch=128)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m diffgraph.sem_cli",
        description="Семантическое концепт-пространство: GloVe -> VSA -> C++.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("cmd", choices=("build", "neighbours", "train", "demo"),
                   help="build — кодбук; neighbours — соседи слова; "
                        "train — обучить и выгрузить; demo — примеры")
    p.add_argument("--dim", type=int, default=DEFAULT_DIM, help="размерность GloVe")
    p.add_argument("--width", type=int, default=512, help="ширина VSA-вектора")
    p.add_argument("--quantize", choices=("dense", "bipolar"), default="dense",
                   help="dense — нормированные, bipolar — знак (±1)")
    p.add_argument("--words", type=int, default=DEFAULT_VOCAB, help="слов в лексиконе")
    p.add_argument("--task", action="append", default=None,
                   help=f"какая задача: {', '.join(TASKS)}")
    p.add_argument("--all", action="store_true", help="все задачи")
    p.add_argument("--ablate", choices=("shuf", "rand", "both"), default=None,
                   help="контрольный опыт: векторы перемешаны (shuf) или случайны (rand)")
    p.add_argument("--steps", type=int, default=None, help="шагов на рестарт")
    p.add_argument("--restarts", type=int, default=None, help="рестартов")
    p.add_argument("--nodes", type=int, default=None, help="узлов в графе")
    p.add_argument("--refine", type=int, default=0, help="шагов дискретной добивки")
    p.add_argument("--seed", type=int, default=0, help="зерно ГПСЧ")
    p.add_argument("--word", default="dog", help="слово для neighbours")
    p.add_argument("--k", type=int, default=8, help="сколько соседей показать")
    p.add_argument("--graph", default=None, help="путь к JSON графа для demo")
    p.add_argument("--rows", type=int, default=8, help="сколько примеров в demo")
    p.add_argument("--out-dir", default=None, help="куда писать графы")
    p.add_argument("--json", action="store_true", help="писать сводку в results/")
    p.add_argument("--no-write", action="store_true", help="не писать файлы")
    p.add_argument("--quiet", action="store_true", help="не печатать ход обучения")
    return p.parse_args(argv)


def kind_of(args: argparse.Namespace, variant: str = "none") -> str:
    base = f"glove{args.dim}-{args.quantize}"
    return base if variant == "none" else f"{base}-{variant}"


# ---------------------------------------------------------------------------
#  build
# ---------------------------------------------------------------------------
def print_space(space) -> dict:
    print(f"  Кодбук: {space.kind}, ширина {space.width}")
    print(f"    слов: {space.n_words}  (первые 500 — слова этапа 6, их индексы "
          f"совпадают, иначе поехали бы все таблицы)")
    print(f"    ролей: {space.n_roles}  ->  {', '.join(space.role_names())}")
    print(f"    размерность GloVe: {space.dim}, выброшено главных компонент: "
          f"{space.drop_pcs}")
    print(f"    масштаб строк: слово {np.linalg.norm(space.words()[0]):.2f} "
          f"(=√{space.width}), роль {np.linalg.norm(space.role('subj')):.2f}, "
          f"нейтральный {np.linalg.norm(space.neutral()):.2f}")
    r = space.retention
    print(f"    сохранение геометрии: corr(cos)={r.get('corr', 0):.4f}, "
          f"NN@1={100 * r.get('nn', 0):.1f}%, "
          f"средний косинус пары {r.get('mean_cos', 0):+.4f}")
    print()
    return {"kind": space.kind, "dim": space.dim, "width": space.width,
            "n_words": space.n_words, "quantize": space.quantize,
            "drop_pcs": space.drop_pcs, "retention": dict(r)}


def cmd_build(args) -> int:
    print("=" * 70)
    print("  SEMANTIC CONCEPT SPACE — сборка кодбука (этап 7)")
    print("=" * 70)
    print()
    space = get_semantic_space(kind_of(args), args.width)
    info = print_space(space)
    probes = ("dog", "cat", "wolf", "king", "queen", "throne", "paris", "france",
              "table", "wood", "meat", "eat", "hospital", "doctor")
    print(f"  Ближайшие слова (косинус по кодбуку, не по GloVe):")
    for w in probes:
        try:
            nb = space.neighbours(w, 5)
        except ValueError:
            continue
        print(f"    {w:10s} -> " + ", ".join(f"{x}:{c:.3f}" for x, c in nb))
    print()
    if args.quantize == "dense":
        b = get_semantic_space(kind_of(args).replace("dense", "bipolar"), args.width)
        rb, rd = b.retention, space.retention
        print(f"  Сравнение квантований (ширина {space.width}):")
        print(f"    dense    corr {rd.get('corr', 0):.4f}  NN@1 {100 * rd.get('nn', 0):.1f}%")
        print(f"    bipolar  corr {rb.get('corr', 0):.4f}  NN@1 {100 * rb.get('nn', 0):.1f}%")
        print("    (bipolar возвращает точную ±1-алгебру, но теряет часть геометрии —")
        print("     это измерено, а не заявлено)")
        print()
    print(f"  Файл кодбука: {space_path(kind_of(args), args.width)}")
    print()
    return 0


# ---------------------------------------------------------------------------
#  neighbours
# ---------------------------------------------------------------------------
def cmd_neighbours(args) -> int:
    space = get_semantic_space(kind_of(args), args.width)
    for w in [x.strip() for x in args.word.split(",") if x.strip()]:
        try:
            nb = space.neighbours(w, args.k)
        except ValueError as e:
            print(f"  {w}: {e}")
            continue
        print(f"  {w} -> " + ", ".join(f"{x}:{c:.3f}" for x, c in nb))
    return 0


# ---------------------------------------------------------------------------
#  train
# ---------------------------------------------------------------------------
def print_task_header(task, ds) -> None:
    sx, sy = ds.checksums()
    n_clause = task.n_clauses
    print(f"  Задача {task.name}:")
    print(f"    каналов: {ds.n_channels} ({', '.join(task.channels)})")
    print(f"    строк: {ds.n_rows}  (суперпозиция: {n_clause} утверждени"
          f"{'е' if n_clause == 1 else 'я'} в строке)")
    print(f"    значения: [{ds.x.min():.1f}, {ds.x.max():.1f}]")
    print(f"    контрольные суммы: x = {sx:.4f}, y = {sy:.4f}  "
          f"(те же числа печатает C++)")
    if ds.exclude is not None:
        print(f"    из ответов исключаются входы аналогии — {ds.exclude.shape[1]} "
              f"слова на строку (иначе ответом был бы сам A)")
    print()


def print_result(res, analysis: dict) -> None:
    g = res.graph
    print(f"  Структура (найдена градиентом, не написана руками):")
    for line in g.text().splitlines():
        print(f"    {line}")
    print()
    print(f"    узлов: {g.n_nodes}, параметров: 0 (узлы выбирают операцию, весов нет)")
    print(f"    сошлось за {res.seconds:.1f} c, рестартов: {res.config.restarts}, "
          f"базис: {res.config.ops}")
    print()
    print(f"    точность: {analysis['accuracy'] * 100:6.2f}%  "
          f"({analysis['correct']}/{analysis['rows']})")
    print(f"    косинус правильного слова: {analysis['mean_cos']:.4f}")
    print(f"    отрыв от второго слова:    мин {analysis['min_margin']:+.4f}, "
          f"медиана {analysis['median_margin']:+.4f}")
    if analysis["accuracy"] < 1.0:
        print("    (не 100% — это нормально для аналогий: там потолок задаёт")
        print("     геометрия GloVe, а не алгебра; см. docs/semantic_space.md)")
    print()


def print_demo(task, ds, graph, rows: int = 8) -> None:
    lex = task.lexicon
    pred, cos = graph.predict(ds.x, exclude=ds.exclude)
    idx = np.arange(min(rows, ds.n_rows))
    print(f"  Примеры (ответ ищется среди {task.n_words} слов):")
    print(f"    {'запрос':34s} {'ожидание':12s} {'ответ':12s} {'cos':>6s} {'отрыв':>7s}")
    for i in idx:
        y = int(ds.y[i])
        p = int(pred[i])
        margin = cos[i, y] - np.delete(cos[i], y).max()
        mark = " " if p == y else "!"
        print(f"    {task.row_text(int(i)):34s} {lex.word(y):12s} "
              f"{lex.word(p):12s} {cos[i, y]:6.3f} {margin:+7.3f} {mark}")
    print()


def export_graph(task, ds, res, cfg: WordTrainConfig, analysis: dict,
                 kind: str) -> Path:
    """Записать граф так, чтобы C++ мог его исполнить, не зная про Python."""
    space = task.lexicon
    vec_path, meta_path = space.save(space_path(kind, task.width))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    g = res.graph
    dataset: dict = {
        "schema": "semantic-v1",
        "task": task.name,
        "kind": kind,
        "lexicon": kind,
        "width": task.width,
        "n_words": task.n_words,
        "n_roles": space.n_roles,
        "n_clauses": task.n_clauses,
        "vectors": str(vec_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "vectors_checksum": round(float(meta["checksum_x"]), 4),
        "vectors_checksum_abs": round(float(meta["checksum_abs"]), 4),
        "sum_x": round(ds.checksums()[0], 4),
        "sum_y": round(ds.checksums()[1], 4),
        "exclude_channels": [0, 1, 2] if task.name == "analogy" else [],
    }
    if task.name.startswith("facts"):
        dataset["facts"] = [list(map(int, f)) for f in task.facts]
    elif task.name == "chain":
        dataset["chains"] = [list(map(int, c)) for c in task.chains]
    elif task.name == "analogy":
        dataset["tuples"] = [list(map(int, t)) for t in task.tuples]

    g.dataset = dataset
    g.meta = {
        "seed": cfg.seed,
        "steps": cfg.steps,
        "restarts": cfg.restarts,
        "ops": cfg.ops,
        "tau_start": cfg.tau_start,
        "hard_start": cfg.hard_start,
        "nodes": g.n_nodes,
        "depth": g.depth,
        "accuracy": analysis["accuracy"],
        "mean_cos": analysis["mean_cos"],
        "min_margin": analysis["min_margin"],
        "seconds": round(res.seconds, 2),
        "refined": res.refined,
    }
    return g.save(GRAPHS_DIR / f"{task.name}.json")


def run_task(args, name: str, kind: str, out_dir: Path | None) -> dict:
    task = get_semantic_task(name, kind, args.width)
    ds = task.rows("full")
    print_task_header(task, ds)
    conf = dict(CFG[name])
    conf.update(COMMON)
    steps = args.steps or conf.pop("steps")
    restarts = args.restarts or conf.pop("restarts")
    n_nodes = args.nodes or conf.pop("n_nodes")
    ops = conf.pop("ops")
    stop_nodes = conf.pop("stop_nodes")
    cfg = WordTrainConfig(
        steps=steps,
        restarts=restarts,
        n_nodes=n_nodes,
        ops=ops,
        stop_nodes=stop_nodes,
        refine_steps=args.refine,
        seed=args.seed,
        verbose=not args.quiet,
        **conf,
    )
    res = train_word(task, cfg, ds, task.rows("train"))
    analysis = analyze_word(res.graph, ds)
    print_result(res, analysis)
    if name == "analogy" and ds.exclude is not None:
        no_ex = res.graph.evaluate(ds.x, ds.y, None)
        print(f"    без исключения входов: {no_ex.accuracy * 100:6.2f}% — то есть")
        print("    без этой оговорки задача измеряла бы «похоже ли A на саму себя»")
        print()
    if args.cmd == "train" and name in ("facts1", "analogy"):
        print_demo(task, ds, res.graph, args.rows)

    export = None
    if out_dir is not None:
        export = str(export_graph(task, ds, res, cfg, analysis, kind))
        print(f"    граф записан: {export}")
        print()

    return {
        "task": name,
        "kind": kind,
        "width": task.width,
        "channels": list(task.channels),
        "rows": analysis["rows"],
        "nodes": res.graph.n_nodes,
        "depth": res.graph.depth,
        "structure": res.graph.text(),
        "accuracy": analysis["accuracy"],
        "correct": analysis["correct"],
        "mean_cos": analysis["mean_cos"],
        "min_margin": analysis["min_margin"],
        "median_margin": analysis["median_margin"],
        "checksums": {"x": ds.checksums()[0], "y": ds.checksums()[1]},
        "ops": cfg.ops,
        "seconds": round(res.seconds, 2),
        "solved": analysis["accuracy"] >= 1.0,
        "export": export,
    }


def cmd_train(args) -> int:
    print("=" * 70)
    print("  SEMANTIC CONCEPT SPACE — обучение (этап 7)")
    print("=" * 70)
    print()
    kind = kind_of(args)
    space = get_semantic_space(kind, args.width)
    print_space(space)
    names = list(args.task or [])
    if args.all or not names:
        names = list(TASKS)
    out_dir = None if args.no_write else Path(args.out_dir or GRAPHS_DIR)

    started = time.perf_counter()
    results: dict[str, dict] = {}
    for name in names:
        results[name] = run_task(args, name, kind, out_dir)

    # Контрольный опыт: то же обучение, но векторы «испорчены».
    ablations: dict[str, dict] = {}
    if args.ablate:
        variants = ["shuf", "rand"] if args.ablate == "both" else [args.ablate]
        for var in variants:
            vkind = kind_of(args, var)
            for name in names:
                print(f"  --- абляция {var}: {name} ---")
                r = run_task(args, name, vkind, None)
                ablations[f"{var}/{name}"] = {
                    "task": name, "variant": var, "accuracy": r["accuracy"],
                    "mean_cos": r["mean_cos"], "nodes": r["nodes"],
                    "structure": r["structure"],
                }

    total = time.perf_counter() - started
    solved = [n for n, r in results.items() if r["solved"]]
    print("=" * 70)
    print(f"  ИТОГ: {len(results)} задач за {total:.1f} c; "
          f"100% на {len(solved)} из {len(results)}")
    print("=" * 70)
    print()
    print(f"  {'задача':9s} {'узлов':>6s} {'строк':>7s} {'точность':>9s} "
          f"{'cos':>7s} {'отрыв':>8s} {'c':>6s}")
    for name, r in results.items():
        print(f"  {name:9s} {r['nodes']:6d} {r['rows']:7d} "
              f"{r['accuracy'] * 100:8.2f}% {r['mean_cos']:7.4f} "
              f"{r['min_margin']:+8.4f} {r['seconds']:6.1f}")
    print()
    if ablations:
        print("  Контрольный опыт (тот же граф, другие векторы):")
        print(f"    {'вариант/задача':24s} {'точность':>9s} {'cos':>7s}")
        for key, r in ablations.items():
            print(f"    {key:24s} {r['accuracy'] * 100:8.2f}% {r['mean_cos']:7.4f}")
        print()
        for name in names:
            base = results[name]["accuracy"]
            rows = []
            for var in ("shuf", "rand"):
                r = ablations.get(f"{var}/{name}")
                if r is not None:
                    rows.append((var, r, base - r["accuracy"]))
            if not rows:
                continue
            # Вывод «опирался на смысл» печатается только если точность роняют
            # ОБА варианта. Иначе это не семантика, а несошедшееся обучение: у
            # chain перестановка векторов роняет 100% -> 3.68% при cos 0.06, то
            # есть граф вообще не нашёл структуру, а не «потерял смысл».
            if all(abs(drop) > 0.02 for _, _, drop in rows):
                drops = ", ".join(f"{var} −{drop * 100:.1f} п.п." for var, _, drop in rows)
                print(f"    {name}: {drops} — значит, граф опирался на смысл")
            elif any(abs(drop) > 0.02 for _, _, drop in rows):
                parts = "; ".join(
                    f"{var} {r['accuracy'] * 100:.1f}% (cos {r['mean_cos']:+.3f})"
                    for var, r, _ in rows
                )
                print(f"    {name}: неоднозначно — {parts}")
                print("      один из вариантов не сошёлся, судить по нему нельзя")
            else:
                parts = ", ".join(
                    f"{var} {r['accuracy'] * 100:.1f}%" for var, r, _ in rows
                )
                print(f"    {name}: точность не меняется ({parts}) —")
                print("      задача решается алгеброй, без смысла")
        print()

    if args.json and not args.no_write:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / "semantic_space.json"
        # Сводка накопительная: если в этот раз обучена только часть задач или
        # абляции не гонялись, старые результаты сохраняются. Иначе один запуск
        # `train --task facts1 --json` молча стёр бы три других графа и главное
        # число этапа — 0% на случайных векторах, — а в документации осталась
        # бы ссылка на пустоту. Числа из другого кодбука не подмешиваются.
        old: dict = {}
        if path.exists():
            try:
                old = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                old = {}
        if old.get("kind") != kind:
            old = {}
        merged = dict(old.get("tasks") or {})
        merged.update(results)
        results = {name: merged[name] for name in TASKS if name in merged}
        # Абляции сливаем по ключу «вариант/задача»: прогон одной задачи не
        # должен стирать контрольный опыт по остальным.
        merged_abl = dict(old.get("ablations") or {})
        merged_abl.update(ablations)
        ablations = merged_abl
        payload = {
            "engine": "torch-semantic",
            "kind": kind,
            "space": {
                "dim": space.dim, "width": space.width, "n_words": space.n_words,
                "quantize": space.quantize, "drop_pcs": space.drop_pcs,
                "retention": dict(space.retention),
                "vectors": str(space_path(kind, space.width).relative_to(PROJECT_ROOT))
                .replace("\\", "/"),
            },
            "tasks": results,
            "ablations": ablations,
            "seconds": round(total, 2),
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"  сводка записана: {path}")
        print()
    return 0


# ---------------------------------------------------------------------------
#  demo
# ---------------------------------------------------------------------------
def cmd_demo(args) -> int:
    from .wsexport import HardWordGraph
    from .semtask import task_from_dataset

    # --graph главнее --task: он позволяет показать любой файл, в том числе
    # чужой. --task — это короткая форма для «покажи аналогии».
    if args.graph:
        path = Path(args.graph)
    elif args.task:
        path = GRAPHS_DIR / f"{args.task[0]}.json"
    else:
        path = GRAPHS_DIR / "facts1.json"
    if not path.exists():
        print(f"  нет такого графа: {path}")
        print("  сначала обучите: python -m diffgraph.sem_cli train --all")
        return 1
    g = HardWordGraph.load(path)
    task = task_from_dataset(g.dataset, g.kind, g.width, g.channels)
    ds = task.rows("full")
    print("=" * 70)
    print(f"  DEMO: {path.name}")
    print("=" * 70)
    print()
    for line in g.text().splitlines():
        print(f"    {line}")
    print()
    pred, _ = g.predict(ds.x, exclude=ds.exclude)
    acc = float((pred == ds.y).mean())
    print(f"  Точность на всех строках: {acc * 100:.2f}% ({ds.n_rows} строк)")
    print()
    print_demo(task, ds, g, args.rows)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cmd == "build":
        return cmd_build(args)
    if args.cmd == "neighbours":
        return cmd_neighbours(args)
    if args.cmd == "train":
        return cmd_train(args)
    if args.cmd == "demo":
        return cmd_demo(args)
    raise SystemExit(f"неизвестная команда: {args.cmd}")


if __name__ == "__main__":
    sys.exit(main())
