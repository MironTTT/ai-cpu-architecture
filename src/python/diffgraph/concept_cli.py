"""CLI: обучение концепт-графа и экспорт для C++-движка.

Примеры
-------
::

    python -m diffgraph.concept_cli --task logic1
    python -m diffgraph.concept_cli --all --json
    python -m diffgraph.concept_cli --task logic2 --no-curriculum   # абляция
    python -m diffgraph.concept_cli --demo                          # Сократ
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .concept import CONCEPT_TASKS, DISTRACTOR_CONF, ConceptTask, get_concept_task
from .cstrain import ConceptTrainConfig, train_concept

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"

#: Сколько узлов давать по умолчанию. Логика решается компактно: одна связка
#: на шаг вывода плюс запас на приманки.
DEFAULT_NODES = {"logic1": 6, "logic2": 8}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m diffgraph.concept_cli",
        description="Обучение концепт-графа (векторы концептов) и экспорт для C++.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--task", action="append", default=None,
                   help=f"какая задача: {', '.join(sorted(CONCEPT_TASKS))}")
    p.add_argument("--all", action="store_true", help="обе задачи")
    p.add_argument("--nodes", type=int, default=None,
                   help="узлов в графе (по умолчанию 6 для logic1, 8 для logic2)")
    p.add_argument("--width", type=int, default=None,
                   help="ширина вектора концепта, степень двойки (по умолчанию 16)")
    p.add_argument("--ops", choices=("soft", "bind"), default="soft",
                   help="базис: soft — BIND/BLEND/NEG/GATE/COPY; bind — только BIND/NEG")
    p.add_argument("--steps", type=int, default=1000, help="шагов обучения на рестарт")
    p.add_argument("--restarts", type=int, default=6, help="число рестартов")
    p.add_argument("--lr", type=float, default=0.08, help="скорость обучения")
    p.add_argument("--batch", type=int, default=128,
                   help="строк каждого класса в батче (половина положительных)")
    p.add_argument("--refine", type=int, default=60,
                   help="шагов дискретной добивки (0 = выключить)")
    p.add_argument("--no-curriculum", action="store_true",
                   help="не использовать учебную программу для цепочек")
    p.add_argument("--seed", type=int, default=0, help="начальное зерно")
    p.add_argument("--out-dir", type=Path, default=GRAPHS_DIR, help="куда сохранять графы")
    p.add_argument("--json", action="store_true", help="записать сводку в results/")
    p.add_argument("--demo", action="store_true",
                   help="показать вывод по-русски на обученных графах")
    p.add_argument("--quiet", action="store_true", help="без лога шагов")
    return p.parse_args(argv)


def make_task(name: str, width: int | None) -> ConceptTask:
    task = get_concept_task(name)
    if width is not None and width != task.width:
        if width < 4 or width & (width - 1):
            raise SystemExit(f"ширина должна быть степенью двойки >= 4, получено {width}")
        task = replace(task, width=width, n_concepts=width - 1)
    return task


def print_table(result, max_rows: int = 8) -> None:
    """Напечатать образец строк: посылка, правило, запрос, ожидание, ответ."""
    ds = result.task.rows("full")
    pred = result.graph.confidence(ds.x)
    idx = np.concatenate((
        np.nonzero(ds.y >= 0.5)[0][: max_rows // 2],
        np.nonzero(ds.y < 0.5)[0][: max_rows // 2],
    ))
    print(f"      {'вид':<10} {'глубина':>7}  {'ожид':>5}  {'получ':>6}  {'реш':>3}")
    for i in idx:
        want = ds.y[i]
        got = pred[i]
        ok = (got >= 0.5) == (want >= 0.5)
        kind = ("mp", "mt", "neg_query", "neg_rule")[int(ds.kind[i])]
        print(
            f"      {kind:<10} {int(ds.depth[i]):>7}  {want:5.2f}  {got:6.3f}  "
            f"{'ok' if ok else 'FAIL':>3}"
        )
    n_fail = int(((pred >= 0.5) != (ds.y >= 0.5)).sum())
    print(f"      ... всего строк {ds.n_rows}, ошибок решений: {n_fail}")


def report(task: ConceptTask, result, out_dir: Path) -> dict:
    graph = result.graph
    score = result.score

    print(f"\n  Найденная структура ({graph.n_nodes} узлов, "
          f"{graph.n_nodes + graph.n_channels} слотов, ширина {graph.width}):")
    for line in graph.text().splitlines():
        print(f"      {line}")

    print("\n  Примеры (вся таблица проверена целиком):")
    print_table(result)

    ds_full = task.rows("full")
    sum_x, sum_y = ds_full.checksums()
    print(f"\n  Таблица: {ds_full.n_rows} строк, {ds_full.n_channels} каналов × "
          f"{ds_full.width}. Контрольные суммы (C++ печатает те же): "
          f"x = {sum_x:.4f}, y = {sum_y:.4f}")

    print(f"\n  Точность решений на всех {score.n} строках: "
          f"{score.accuracy * 100:.4f}%  ({score.correct}/{score.n})")
    print(f"  Средняя ошибка уверенности: {score.mae:.8f}   "
          f"максимальная: {score.max_err:.8f}")
    print(f"  После чистого градиента: {result.acc_gradient * 100:.2f}%  "
          f"(уверенность {result.mae_gradient:.6f}); "
          f"добивка: {'да' if result.refined else 'нет'}")

    solved = score.correct == score.n and score.mae < 1e-4
    name = f"{task.name}.json" if solved else f"{task.name}.unsolved.json"
    path = out_dir / name
    graph.meta.update({
        "accuracy": round(score.accuracy, 6),
        "mae": round(score.mae, 8),
        "nodes": graph.n_nodes,
        "ops": result.config.ops,
        "curriculum": result.config.curriculum,
        "refined": result.refined,
        "seconds": round(result.seconds, 2),
        "seed": result.config.seed,
    })
    graph.save(path)
    print(f"  Экспорт: {path}")
    if not solved:
        print(f"  ВНИМАНИЕ: задача не решена — сохранено как {name},")
        print(f"            прежний {task.name}.json не тронут.")

    summary = result.summary()
    summary["export"] = str(path)
    return summary


# ---------------------------------------------------------------------------
#  Демо: тот самый Сократ
# ---------------------------------------------------------------------------
#: Небольшой словарь. Индексы — это индексы строк Адамара; смысл нужен только
#: человеку, граф видит векторы. ``0`` — нейтральный концепт.
LEXICON: dict[int, str] = {
    0: "·",
    1: "человек",
    2: "смертный",
    3: "грек",
    4: "философ",
    5: "собака",
    6: "животное",
    7: "млекопитающее",
    8: "дышит",
    9: "разумный",
    10: "гражданин",
    11: "афинянин",
    12: "учитель",
    13: "ученик",
    14: "мудрый",
    15: "живой",
}


def _channels_one(task: ConceptTask, cb, fact: int, rule: tuple[int, int],
                  query: int, wf: float, wr: float,
                  neg_fact: bool = False, neg_query: bool = False) -> np.ndarray:
    d = 1 + ((fact * 7 + rule[1] * 3) % task.n_concepts)
    return np.stack((
        cb.channel(fact, wf, -1.0 if neg_fact else 1.0),
        cb.channel(cb.bind(*rule), wr),
        cb.channel(query, 1.0, -1.0 if neg_query else 1.0),
        cb.channel(0),
        cb.channel(d, DISTRACTOR_CONF),
    ))


def _channels_two(task: ConceptTask, cb, fact: int, r1: tuple[int, int],
                  r2: tuple[int, int], query: int, wf: float, w1: float,
                  w2: float, neg: bool = False) -> np.ndarray:
    d = 1 + ((fact * 5 + r1[1] * 3 + r2[1]) % task.n_concepts)
    return np.stack((
        cb.channel(fact, wf, -1.0 if neg else 1.0),
        cb.channel(cb.bind(*r1), w1),
        cb.channel(cb.bind(*r2), w2),
        cb.channel(query, 1.0, -1.0 if neg else 1.0),
        cb.channel(0),
        cb.channel(d, DISTRACTOR_CONF),
    ))


def run_demo(out_dir: Path) -> int:
    from .csexport import HardConceptGraph

    cb = get_concept_task("logic1").codebook()
    one = out_dir / "logic1.json"
    two = out_dir / "logic2.json"
    if not one.exists():
        print(f"Нет обученного графа {one}. Сначала: "
              f"python -m diffgraph.concept_cli --task logic1")
        return 2

    t1 = get_concept_task("logic1")
    g1 = HardConceptGraph.load(one)
    rows, labels, notes, wants = [], [], [], []

    def add(name: str, x: np.ndarray, label: str, positive: bool) -> None:
        labels.append(name)
        rows.append(x)
        notes.append(label)
        wants.append(positive)

    # 1. Modus Ponens: все люди смертны; Сократ — человек.
    add("MP", _channels_one(t1, cb, 1, (1, 2), 2, 1.0, 1.0),
        "Сократ смертен (1.00)", True)
    # 2. тот же вывод, но уверенности неполные
    add("MP 0.9×0.9", _channels_one(t1, cb, 1, (1, 2), 2, 0.9, 0.9),
        "Сократ смертен (0.81)", True)
    # 3. Modus Tollens: Сократ не смертен -> Сократ не человек
    add("MT", _channels_one(t1, cb, 2, (1, 2), 1, 0.8, 1.0,
                            neg_fact=True, neg_query=True),
        "Сократ не человек (0.80)", True)
    # 4. отрицательный: из «человек» не следует «грек»
    add("не следует", _channels_one(t1, cb, 1, (1, 2), 3, 1.0, 1.0),
        "Сократ грек (0.00)", False)

    x = np.stack(rows)
    y = g1.confidence(x)
    print("\n" + "=" * 70)
    print("  ДЕМО: концепт-пространство, обученный граф logic1")
    print("=" * 70)
    for name, got, note, want in zip(labels, y, notes, wants):
        ok = (got >= 0.5) == want
        print(f"  {name:<12} уверенность {got:5.3f}   ожидалось: {note:<24} "
              f"{'ok' if ok else 'FAIL'}")

    if two.exists():
        t2 = get_concept_task("logic2")
        g2 = HardConceptGraph.load(two)
        print("\n" + "=" * 70)
        print("  ДЕМО: цепочка из двух правил (logic2)")
        print("=" * 70)
        # Все греки люди; все люди смертны; Сократ — грек.
        chain = _channels_two(t2, cb, 3, (3, 1), (1, 2), 2, 0.9, 0.9, 0.9)
        got = g2.confidence(chain[None])[0]
        print(f"  грек -> человек -> смертный: уверенность {got:5.3f}  "
              f"(ожидалось 0.729)")
        wrong = _channels_two(t2, cb, 3, (3, 1), (1, 5), 2, 1.0, 1.0, 1.0)
        got = g2.confidence(wrong[None])[0]
        print(f"  грек -> человек -> собака:   уверенность {got:5.3f}  "
              f"(ожидалось 0.000)")

    print("\n  Словарь концептов:", ", ".join(
        f"{i}={w}" for i, w in LEXICON.items() if w != "·"))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.demo:
        return run_demo(args.out_dir)

    names = sorted(CONCEPT_TASKS) if args.all else (args.task or ["logic1"])
    tasks = [make_task(n, args.width) for n in names]

    print("=" * 70)
    print("  КОНЦЕПТ-ГРАФ — структура из векторов, а не из битов")
    print("=" * 70)
    print(f"  torch {torch.__version__}, потоков: {torch.get_num_threads()}")
    print(f"  базис: {args.ops}, ширина: {tasks[0].width}, "
          f"шагов: {args.steps}, рестартов: {args.restarts}")
    print(f"  учебная программа: "
          f"{'нет' if args.no_curriculum else 'да'}")

    summaries: dict[str, dict] = {}
    t_all = time.perf_counter()

    for task in tasks:
        cfg = ConceptTrainConfig(
            n_nodes=args.nodes if args.nodes is not None
            else DEFAULT_NODES.get(task.name, 8),
            steps=args.steps,
            restarts=args.restarts,
            lr=args.lr,
            batch_per_class=args.batch,
            ops=args.ops,
            curriculum=not args.no_curriculum,
            refine_steps=args.refine,
            seed=args.seed,
            verbose=not args.quiet,
        )
        train_ds = task.rows("train")
        full_ds = task.rows("full")
        print(f"\n{'=' * 70}")
        print(f"  Задача: {task.name} — {task.description}")
        print(f"  каналов {task.n_channels} × ширина {task.width} = "
              f"{task.n_inputs} входов, выход 1 (уверенность)")
        print(f"  строк: обучение {train_ds.n_rows}, контроль {full_ds.n_rows}")
        print(f"  узлов {cfg.n_nodes}, операций {args.ops}")
        print(f"{'=' * 70}")

        t0 = time.perf_counter()
        result = train_concept(task, cfg, full=full_ds, train=train_ds)
        print(f"  обучение заняло {time.perf_counter() - t0:.2f} c")
        summaries[task.name] = report(task, result, args.out_dir)

    total = time.perf_counter() - t_all
    print(f"\n{'=' * 70}")
    print(f"  Готово за {total:.2f} c")
    print(f"{'=' * 70}")

    if args.json:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = RESULTS_DIR / "concept_space.json"
        payload = {
            "engine": "torch-concept",
            "torch_version": torch.__version__,
            "config": {
                "width": tasks[0].width,
                "ops": args.ops,
                "n_nodes": args.nodes,
                "steps": args.steps,
                "restarts": args.restarts,
                "lr": args.lr,
                "curriculum": not args.no_curriculum,
                "refine": args.refine,
            },
            "tasks": dict(summaries),
            "seconds": round(total, 3),
        }
        if out.exists():
            try:
                prev = json.loads(out.read_text(encoding="utf-8"))
                for name, entry in (prev.get("tasks") or {}).items():
                    payload["tasks"].setdefault(name, entry)
            except (OSError, json.JSONDecodeError):
                pass
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        print(f"  Сводка: {out}")

    all_ok = all(s["solved"] for s in summaries.values())
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
