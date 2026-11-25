"""CLI: обучение топологии и экспорт графа для C++-движка.

Примеры
-------
::

    python -m diffgraph --task parity4
    python -m diffgraph --task add2 --restarts 16
    python -m diffgraph --task maj4 --ops all --nodes 6     # вероятностный базис
    python -m diffgraph --task add8 --build                 # структурно, без обучения
    python -m diffgraph --all --restarts 24                 # включая долгий add8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .export import HardGraph
from .model import ALL_OPS, HARD_OPS
from .tasks import TASKS, Task, get_task
from .train import TrainConfig, TrainResult, train

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"

#: Сколько узлов давать по умолчанию. add8 требует цепочки из восьми
#: полных сумматоров, на восьми узлах её физически не собрать.
DEFAULT_NODES = {"add8": 64}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m diffgraph",
        description="Обучение топологии графа (Gumbel-Softmax) и экспорт для C++.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--task", action="append", default=None,
                   help=f"какая задача: {', '.join(sorted(TASKS))} (можно несколько раз)")
    p.add_argument("--all", action="store_true", help="все задачи (включая долгий add8)")
    p.add_argument("--nodes", type=int, default=None,
                   help="узлов в графе (по умолчанию 8, для add8 — 64)")
    p.add_argument("--ops", choices=("hard", "all"), default="hard",
                   help="базис операций: hard — только вентили, all — плюс вероятностные узлы")
    p.add_argument("--steps", type=int, default=3000, help="шагов обучения на рестарт")
    p.add_argument("--restarts", type=int, default=8, help="число рестартов")
    p.add_argument("--lr", type=float, default=0.15, help="скорость обучения")
    p.add_argument("--tau-start", type=float, default=2.0, help="начальная температура")
    p.add_argument("--tau-end", type=float, default=0.1, help="конечная температура")
    p.add_argument("--range-weight", type=float, default=0.05,
                   help="вес штрафа за значения вне [0,1]")
    p.add_argument("--batch", type=int, default=8,
                   help="размер мини-батча (0 = полный батч)")
    p.add_argument("--soft-out", action=argparse.BooleanOptionalAction, default=True,
                   help="мягкий выход: даёт градиент «холодным» узлам (--no-soft-out чтобы выключить)")
    p.add_argument("--refine", type=int, default=120,
                   help="шагов дискретной добивки после градиента (0 = выключить)")
    p.add_argument("--refine-rows", type=int, default=None,
                   help="строк таблицы для поиска в добивке (по умолчанию все; для add8 — 4096)")
    p.add_argument("--hard-start", type=float, default=0.3,
                   help="доля шагов до включения straight-through (0..1)")
    p.add_argument("--seed", type=int, default=0, help="начальное зерно")
    p.add_argument("--out-dir", type=Path, default=GRAPHS_DIR, help="куда сохранять графы")
    p.add_argument("--json", action="store_true", help="записать сводку в results/")
    p.add_argument("--build", action="store_true",
                   help="не обучать, а собрать структурный граф (для add8 — ripple-carry)")
    p.add_argument("--quiet", action="store_true", help="без лога рестартов")
    return p.parse_args(argv)


def print_truth_table(task: Task, graph: HardGraph, max_print: int = 16) -> bool:
    """Проверить ВСЮ таблицу, но напечатать только начало.

    Для add8 таблица — 65 536 строк, печатать её целиком бессмысленно. Поэтому
    проверка идёт векторизованно по всем строкам, а на экран попадает образец.
    """
    x, y = task.table()
    if graph.is_soft:
        got_all = (graph.simulate_all_float(x) >= 0.5).astype(np.int32)
    else:
        got_all = graph.simulate_all(x)
    ok = bool(np.all(got_all == y))

    show = min(max_print, len(x))
    width = max(12, task.n_inputs * 2)
    print(f"      {'входы':<{width}}  ожид  получ")
    for r in range(show):
        bits = "".join(str(int(v)) for v in x[r])
        want = "".join(str(int(v)) for v in y[r])
        got = "".join(str(int(v)) for v in got_all[r])
        match = want == got
        print(f"      {bits:<{width}}  {want:<4}  {got:<5}  {'ok' if match else 'FAIL'}")
    if show < len(x):
        print(f"      ... ещё {len(x) - show} строк проверено, "
              f"все {'верны' if ok else 'НЕ верны'}")
    return ok


def report(task: Task, result: TrainResult, out_dir: Path) -> dict:
    best = result.best
    graph = best.graph
    soft_nodes = sum(1 for op in graph.ops if op not in HARD_OPS)

    print(f"\n  Найденная структура ({graph.n_nodes} узлов, {graph.edge_count()} рёбер):")
    for line in graph.describe().splitlines():
        print(f"      {line}")

    print("\n  Таблица истинности:")
    table_ok = print_truth_table(task, graph)

    acc = best.acc_examples * 100.0
    print(f"\n  Точность на всех {task.n_examples} входах: {acc:.2f}%")
    semantic = "float" if graph.is_soft else "целочисленной"
    print(f"  Совпадение с {semantic} семантикой C++: {'да' if best.bit_exact else 'НЕТ'}")
    print(f"  Таблица истинности проверена заново: {'да' if table_ok else 'НЕТ'}")
    print(f"  Исполнение в C++: {graph.execution}  "
          f"(вероятностных узлов: {soft_nodes})")

    # Нерешённый граф не должен затирать решённый: иначе эксперимент
    # «--refine 0» молча испортит results/graphs/<task>.json, и следующий
    # запуск C++ честно покажет FAIL там, где всё работало.
    solved = best.acc_examples >= 1.0 and best.bit_exact and table_ok
    name = f"{task.name}.json" if solved else f"{task.name}.unsolved.json"
    path = out_dir / name
    graph.save(path)
    print(f"  Экспорт: {path}")
    if not solved:
        print(f"  ВНИМАНИЕ: задача не решена — сохранено под именем {name},")
        print(f"            прежний {task.name}.json не тронут.")

    summary = result.summary()
    summary["export"] = str(path)
    summary["truth_table_ok"] = table_ok
    return summary


def build_structural(names: list[str], out_dir: Path) -> int:
    """Собрать структурный граф и проверить его на всей таблице.

    Обучение здесь не участвует: структура задана явно. Нужно это для задач,
    на которых обучение не сходится, но C++-движок всё равно должен быть
    проверен на полном переборе.
    """
    from .structural import STRUCTURAL

    print("=" * 70)
    print("  СТРУКТУРНЫЙ ГРАФ — собрана вручную, обучение не участвует")
    print("=" * 70)

    rc = 0
    for name in names:
        if name not in STRUCTURAL:
            print(f"\n  Для задачи {name} структурной сборки нет "
                  f"(есть: {', '.join(sorted(STRUCTURAL))})")
            rc = 2
            continue

        task = get_task(name)
        graph = STRUCTURAL[name]()

        print(f"\n{'=' * 70}")
        print(f"  Задача: {task.name} — {task.description}")
        print(f"  входов {task.n_inputs}, выходов {task.n_outputs}, "
              f"примеров {task.n_examples}")
        print(f"{'=' * 70}")

        print(f"\n  Структура ({graph.n_nodes} узлов, {graph.edge_count()} рёбер):")
        for line in graph.describe().splitlines():
            print(f"      {line}")

        print("\n  Таблица истинности:")
        table_ok = print_truth_table(task, graph)

        x, y = task.table()
        got = graph.simulate_all(x)
        acc = float(np.mean(np.all(got == y, axis=1)))
        print(f"\n  Точность на всех {task.n_examples} входах: {acc * 100:.2f}%")
        print(f"  Таблица истинности проверена заново: {'да' if table_ok else 'НЕТ'}")
        print(f"  Исполнение в C++: {graph.execution}")

        if acc >= 1.0 and table_ok:
            path = out_dir / f"{task.name}.json"
            graph.save(path)
            print(f"  Экспорт: {path}")
        else:
            rc = 1
            print("  НЕ сохранено: структура не проходит полный перебор.")
    return rc


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Консоль Windows по умолчанию не в UTF-8 — иначе русский текст в логе
    # превращается в кракозябры при перенаправлении вывода в файл.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    torch.set_num_threads(1)  # тензоры крошечные, потоки только мешают
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.all:
        names = sorted(TASKS)
    elif args.task:
        names = args.task
    else:
        names = ["parity4"]
    tasks = [get_task(n) for n in names]

    if args.build:
        return build_structural(names, args.out_dir)

    ops = HARD_OPS if args.ops == "hard" else ALL_OPS

    def make_cfg(task: Task) -> TrainConfig:
        nodes = args.nodes if args.nodes is not None else DEFAULT_NODES.get(task.name, 8)
        refine_rows = args.refine_rows
        if refine_rows is None and task.n_examples > 8192:
            refine_rows = 4096
        return TrainConfig(
            n_nodes=nodes,
            steps=args.steps,
            restarts=args.restarts,
            lr=args.lr,
            tau_start=args.tau_start,
            tau_end=args.tau_end,
            range_weight=args.range_weight,
            hard_start=args.hard_start,
            batch=args.batch,
            soft_out=args.soft_out,
            refine_steps=args.refine,
            refine_rows=refine_rows,
            ops=ops,
            verbose=not args.quiet,
        )

    print("=" * 70)
    print("  ДИФФЕРЕНЦИРУЕМЫЙ ГРАФ — обучение топологии (Gumbel-Softmax)")
    print("=" * 70)
    print(f"  torch {torch.__version__}, потоков: {torch.get_num_threads()}")
    print(f"  базис: {args.ops} ({len(ops)} операций), шагов: {args.steps}, "
          f"рестартов: {args.restarts}")

    summaries: dict[str, dict] = {}
    t_all = time.perf_counter()

    for task in tasks:
        cfg = make_cfg(task)
        print(f"\n{'=' * 70}")
        print(f"  Задача: {task.name} — {task.description}")
        print(f"  входов {task.n_inputs}, выходов {task.n_outputs}, примеров {task.n_examples}")
        print(f"  узлов {cfg.n_nodes}")
        print(f"{'=' * 70}")

        t0 = time.perf_counter()
        result = train(task, cfg, seed0=args.seed)
        elapsed = time.perf_counter() - t0
        print(f"  обучение заняло {elapsed:.2f} c, рестартов использовано: {len(result.history)}")
        summaries[task.name] = report(task, result, args.out_dir)

    total = time.perf_counter() - t_all
    print(f"\n{'=' * 70}")
    print(f"  Готово за {total:.2f} c")
    print(f"{'=' * 70}")

    if args.json:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = RESULTS_DIR / "diff_graph_training.json"

        # Сводка накопительная. Разные задачи требуют разного базиса (--ops один
        # на запуск), поэтому их обучают отдельными командами; если бы каждый
        # запуск затирал файл целиком, в нём оставалась бы только последняя
        # задача. Задачи, которых в этом запуске не было, сохраняются как есть.
        tasks_out = dict(summaries)
        if out.exists():
            try:
                prev = json.loads(out.read_text(encoding="utf-8"))
                for name, entry in (prev.get("tasks") or {}).items():
                    tasks_out.setdefault(name, entry)
            except (OSError, json.JSONDecodeError):
                pass   # битый файл не должен ронять обучение

        payload = {
            "engine": "torch-diffgraph",
            "torch_version": torch.__version__,
            "config": {
                "n_nodes": args.nodes,
                "ops": args.ops,
                "steps": args.steps,
                "restarts": args.restarts,
                "lr": args.lr,
                "hard_start": args.hard_start,
            },
            "tasks": tasks_out,
            "seconds": round(total, 3),
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"  Сводка: {out}")

    # Код возврата — сигнал для скриптов: все задачи должны быть решены.
    all_ok = all(s["accuracy_examples"] >= 1.0 and s["bit_exact"] for s in summaries.values())
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
