"""CLI: обучение графа на 500 реальных словах и экспорт для C++-движка.

Примеры
-------
::

    python -m diffgraph.word_cli --task svo1
    python -m diffgraph.word_cli --all --json
    python -m diffgraph.word_cli --task svo2 --kind hadamard   # точный Адамар
    python -m diffgraph.word_cli --task svo12 --loss cos       # абляция потери
    python -m diffgraph.word_cli --task svo1 --demo            # примеры фраз

Что печатается
--------------
1. Свойства кодбука: насколько векторы ортогональны на 512 измерениях.
2. Таблица: сколько строк, какая доля оставлена на незнакомые слова, сверка.
3. Структура, найденная градиентом, — глазами.
4. Точность: общая, по знакомым и незнакомым словам, по ролям, отрывы.
5. Теоретический потолок косинуса ``1/√k`` — чтобы видеть, что 0.577 не ошибка.
6. JSON: граф для C++ и сводка ``results/word_space.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .lexicon import N_NOUNS, N_VERBS, N_WORDS, ROLES, WORDS, get_lexicon
from .word import WORD_TASKS, WordTask, get_word_task
from .wsexport import analyze_word
from .wstrain import WordTrainConfig, train_word

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"

#: Сколько узлов давать по умолчанию. Одна связка на вопрос — этого мало:
#: графу нужен запас, чтобы «положить» промежуточный узел и выбрать его.
DEFAULT_NODES = {"svo1": 3, "svo2": 6, "svo12": 6}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m diffgraph.word_cli",
        description="Граф на 500 реальных словах: обучение и экспорт для C++.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--task", action="append", default=None,
                   help=f"какая задача: {', '.join(sorted(WORD_TASKS))}")
    p.add_argument("--all", action="store_true", help="все задачи")
    p.add_argument("--kind", choices=("hash", "hadamard"), default="hash",
                   help="кодбук: hash — почти ортогональные ±1; hadamard — точный")
    p.add_argument("--width", type=int, default=None, help="ширина вектора (512)")
    p.add_argument("--nodes", type=int, default=None,
                   help="узлов в графе (по умолчанию 3 / 6 / 6)")
    p.add_argument("--ops", choices=("soft", "bind"), default="soft",
                   help="базис: soft — BIND/BLEND/NEG/GATE/COPY; bind — BIND/NEG")
    p.add_argument("--loss", choices=("ce", "cos"), default="ce",
                   help="потеря: ce — по лексикону, cos — 1-cos (абляция)")
    p.add_argument("--steps", type=int, default=700, help="шагов на рестарт")
    p.add_argument("--restarts", type=int, default=3, help="рестартов")
    p.add_argument("--lr", type=float, default=0.05, help="скорость обучения")
    p.add_argument("--batch", type=int, default=128, help="строк в батче")
    p.add_argument("--refine", type=int, default=0,
                   help="шагов дискретной добивки (0 = выключить)")
    p.add_argument("--seed", type=int, default=0, help="зерно ГПСЧ")
    p.add_argument("--out-dir", default=None, help="куда писать графы")
    p.add_argument("--json", action="store_true", help="писать сводку в results/")
    p.add_argument("--no-write", action="store_true", help="не писать файлы")
    p.add_argument("--demo", action="store_true", help="показать примеры фраз")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
#  Печать
# ---------------------------------------------------------------------------
def print_lexicon(kind: str, width: int) -> dict:
    lex = get_lexicon(kind, width)
    st = lex.gram_stats()
    print(f"  Кодбук: {kind}, ширина {width}")
    print(f"    слов: {N_WORDS}  ({N_NOUNS} существительных + {N_VERBS} глаголов)")
    print(f"    ролей: {len(ROLES)}  ->  {', '.join(f'{k}={v}' for k, v in ROLES.items())}")
    print(f"    индексы: 0 — нейтраль: ALL(const), 1..{N_WORDS} — слова, "
          f"{N_WORDS + 1}..{N_WORDS + len(ROLES)} — роли")
    print(f"    |cos| вне диагонали: макс {st['max_abs_cos']:.4f}, "
          f"среднеквадратично {st['rms_cos']:.4f}")
    print(f"    у случайных ±1 ожидается {st['theory_rms']:.4f}; "
          f"у Адамара — ровно 0")
    if kind == "hash":
        print(f"    (то есть 500 слов — почти ортогональны: {st['rms_cos']:.3f} "
              f"вместо 0 — это и есть VSA-свойство)")
    print()
    return {
        "kind": kind, "width": width, "words": N_WORDS,
        "nouns": N_NOUNS, "verbs": N_VERBS, "roles": len(ROLES),
        **st,
    }


def print_task_header(task: WordTask, ds, lex_info: dict) -> None:
    tr = task.rows("train")
    un = task.rows("unseen")
    sx, sy = ds.checksums()
    print(f"  Задача {task.name}:")
    print(f"    каналов: {ds.n_channels} ({', '.join(task.channels)}), "
          f"глубина вывода: {task.depth}")
    print(f"    строк: {ds.n_rows}  "
          f"(троек: {task.n_triples}, простых: {min(task.n_simple, task.n_triples)}, "
          f"составных: {task.n_triples - min(task.n_simple, task.n_triples)})")
    print(f"    обучение: {tr.n_rows} строк ({100 * tr.n_rows / ds.n_rows:.1f}%), "
          f"незнакомые слова: {un.n_rows} ({100 * un.n_rows / ds.n_rows:.1f}%)")
    print(f"    диапазон значений: [{ds.x.min():.0f}, {ds.x.max():.0f}]  "
          f"(сумма до ±{3 * task.n_clauses} — это нормально для суперпозиции)")
    print(f"    контрольные суммы: x = {sx:.4f}, y = {sy:.4f}")
    print(f"    (те же числа печатает C++ — так видно, что таблица одна)")
    print()


def print_result(res, analysis: dict) -> None:
    g = res.graph
    print(f"  Структура (найдена градиентом, не написана руками):")
    for line in g.text().splitlines():
        print(f"    {line}")
    print()
    print(f"    узлов: {g.n_nodes}, связей: {2 * g.n_nodes}, параметров: 0 "
          f"(узлы выбирают операцию, весов нет)")
    print(f"    сошлось за {res.seconds:.1f} c, рестартов: {res.config.restarts}, "
          f"потеря: {res.config.loss}, базис: {res.config.ops}")
    print()
    print(f"    точность:            {analysis['accuracy'] * 100:6.2f}%  "
          f"({analysis['correct']}/{analysis['rows']})")
    if analysis["accuracy_seen"] is not None:
        print(f"      знакомые слова:    {analysis['accuracy_seen'] * 100:6.2f}%  "
              f"({analysis['rows_seen']} строк)")
    if analysis["accuracy_unseen"] is not None:
        print(f"      незнакомые слова:  {analysis['accuracy_unseen'] * 100:6.2f}%  "
              f"({analysis['rows_unseen']} строк)  <- перенос на новые слова")
    roles = analysis["by_role"]
    print("      по ролям:          " + ",  ".join(
        f"{k} {v * 100:.2f}%" for k, v in roles.items() if v is not None))
    depths = analysis["by_depth"]
    if depths["простая"] is not None and depths["составная"] is not None:
        print(f"      простая/составная: {depths['простая'] * 100:.2f}% / "
              f"{depths['составная'] * 100:.2f}%")
    print()
    print(f"    косинус правильного слова: {analysis['mean_cos']:.4f}   "
          f"теория 1/√k = {analysis['cos_theory']:.4f}")
    print(f"    отрыв от второго слова:    мин {analysis['min_margin']:+.4f}, "
          f"медиана {analysis['median_margin']:+.4f}")
    print(f"    все отрывы положительны — ошибки нет ни на одной строке"
          if analysis["min_margin"] > 0 else
          f"    ВНИМАНИЕ: есть строки с отрицательным отрывом")
    print()
    verdict = "граф решает задачу полностью (100%)" if analysis["accuracy"] >= 1.0 \
        else "граф НЕ решает задачу полностью"
    print(f"    ВЕРДИКТ: {verdict}")
    print()


def print_demo(res, ds, rows: int = 8) -> None:
    """Показать несколько фраз: что спросили и что ответил граф."""
    g = res.graph
    n = ds.n_rows
    # Возьмём и простые, и составные, и незнакомые слова — если они есть.
    picks: list[int] = []
    for mask in (ds.simple & ds.seen, ~ds.simple & ds.seen, ~ds.seen):
        idx = np.nonzero(mask)[0]
        if len(idx):
            picks.extend(int(i) for i in idx[: max(1, rows // 3)])
    picks = picks[:rows]
    pred, cos = g.predict(ds.x[picks])
    print(f"  Примеры (ответ ищется среди {N_WORDS} слов):")
    print(f"    {'фраза':44s} {'вопрос':12s} {'ожидание':10s} {'ответ':10s} "
          f"{'cos':>6s} {'отрыв':>7s}")
    for k, i in enumerate(picks):
        y = int(ds.y[i])
        rl = ["кто", "что делает", "что"][int(ds.role[i])]
        p = int(pred[k])
        good = " " if p == y else "!"
        print(f"    {ds.triple_text(i):44s} {rl:12s} {ds.task.lexicon.word(y):10s} "
              f"{ds.task.lexicon.word(p):10s} {cos[k, y]:6.3f} "
              f"{cos[k, y] - np.delete(cos[k], y).max():+7.3f} {good}")
    print()


def run_task(task: WordTask, cfg: WordTrainConfig, out_dir: Path | None,
             demo: bool = False) -> dict:
    ds = task.rows("full")
    train = task.rows("train")
    print_task_header(task, ds, {})

    res = train_word(task, cfg, ds, train)
    analysis = analyze_word(res.graph, ds)
    print_result(res, analysis)

    if demo:
        print_demo(res, ds)

    export = None
    if out_dir is not None:
        graph = res.graph
        graph.dataset = {
            "schema": "word-v1",
            "task": task.name,
            "width": task.width,
            "lexicon": task.kind,
            "n_words": N_WORDS,
            "n_nouns": N_NOUNS,
            "n_verbs": N_VERBS,
            "n_clauses": task.n_clauses,
            "n_triples": task.n_triples,
            "n_simple": min(task.n_simple, task.n_triples),
            "stride_a": 682_803,
            "stride_b": 1_165_207,
            "held_out_every": 10,
            "sum_x": round(ds.checksums()[0], 4),
            "sum_y": round(ds.checksums()[1], 4),
            # Имена слов — не для проверки, а чтобы C++ мог напечатать фразу
            # «dog eat meat» вместо индексов. На исполнение они не влияют.
            "words": list(WORDS),
        }
        graph.meta = {
            "seed": cfg.seed,
            "steps": res.config.steps,
            "restarts": cfg.restarts,
            "ops": cfg.ops,
            "loss": cfg.loss,
            "nodes": graph.n_nodes,
            "depth": graph.depth,
            "accuracy": analysis["accuracy"],
            "accuracy_unseen": analysis["accuracy_unseen"],
            "mean_cos": analysis["mean_cos"],
            "min_margin": analysis["min_margin"],
            "seconds": round(res.seconds, 2),
            "refined": res.refined,
        }
        path = graph.save(out_dir / f"{task.name}.json")
        export = str(path)
        print(f"    граф записан: {path}")

    return {
        "task": task.name,
        "kind": task.kind,
        "width": task.width,
        "channels": list(task.channels),
        "depth": task.depth,
        "nodes": res.graph.n_nodes,
        "structure": res.graph.text(),
        "rows": analysis["rows"],
        "train_rows": analysis["rows_seen"],
        "unseen_rows": analysis["rows_unseen"],
        "checksums": {"x": ds.checksums()[0], "y": ds.checksums()[1]},
        "accuracy": analysis["accuracy"],
        "correct": analysis["correct"],
        "accuracy_seen": analysis["accuracy_seen"],
        "accuracy_unseen": analysis["accuracy_unseen"],
        "by_role": analysis["by_role"],
        "by_depth": analysis["by_depth"],
        "mean_cos": analysis["mean_cos"],
        "cos_theory": analysis["cos_theory"],
        "min_margin": analysis["min_margin"],
        "median_margin": analysis["median_margin"],
        "ops": cfg.ops,
        "loss": cfg.loss,
        "seconds": round(res.seconds, 2),
        "solved": analysis["accuracy"] >= 1.0,
        "export": export,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    names = list(args.task or [])
    if args.all or not names:
        names = sorted(WORD_TASKS)
    tasks = [get_word_task(n) for n in names]

    width = args.width or tasks[0].width
    tasks = [WordTask(
        name=t.name, channels=t.channels, n_clauses=t.n_clauses,
        n_triples=t.n_triples, n_simple=t.n_simple, kind=args.kind, width=width,
    ) for t in tasks]

    out_dir = None if args.no_write else Path(args.out_dir or GRAPHS_DIR)

    print("=" * 70)
    print("  WORD2CONCEPT — граф на реальных словах (этап 6)")
    print("=" * 70)
    print()

    started = time.perf_counter()
    lex_info = print_lexicon(args.kind, width)

    results: dict[str, dict] = {}
    for task in tasks:
        cfg = WordTrainConfig(
            n_nodes=args.nodes or DEFAULT_NODES.get(task.name, 6),
            steps=args.steps,
            restarts=args.restarts,
            lr=args.lr,
            batch=args.batch,
            ops=args.ops,
            loss=args.loss,
            refine_steps=args.refine,
            seed=args.seed,
            verbose=True,
        )
        results[task.name] = run_task(task, cfg, out_dir, demo=args.demo)

    total = time.perf_counter() - started
    solved = all(r["solved"] for r in results.values())

    print("=" * 70)
    print(f"  ИТОГ: {len(results)} задач за {total:.2f} c, "
          f"{'все решены на 100%' if solved else 'НЕ все решены'}")
    print("=" * 70)
    print()
    print(f"  {'задача':8s} {'узлов':>6s} {'строк':>7s} {'точность':>9s} "
          f"{'незнакомые':>11s} {'cos':>7s} {'теория':>7s} {'c':>6s}")
    for name, r in results.items():
        unseen = r["accuracy_unseen"]
        print(f"  {name:8s} {r['nodes']:6d} {r['rows']:7d} "
              f"{r['accuracy'] * 100:8.2f}% "
              f"{('—' if unseen is None else f'{unseen * 100:.2f}%'):>11s} "
              f"{r['mean_cos']:7.4f} {r['cos_theory']:7.4f} {r['seconds']:6.1f}")
    print()

    if args.json and not args.no_write:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "engine": "torch-word",
            "torch_version": torch.__version__,
            "config": {
                "kind": args.kind,
                "width": width,
                "ops": args.ops,
                "loss": args.loss,
                "steps": args.steps,
                "restarts": args.restarts,
                "lr": args.lr,
                "batch": args.batch,
                "refine": args.refine,
            },
            "lexicon": lex_info,
            "tasks": results,
            "seconds": round(total, 3),
        }
        path = RESULTS_DIR / "word_space.json"
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"  сводка записана: {path}")
        print()

    return 0 if solved else 1


if __name__ == "__main__":
    sys.exit(main())
