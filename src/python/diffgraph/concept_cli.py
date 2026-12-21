"""CLI: train a concept graph and export it for the C++ engine.

Usage: ``--task logic1``, ``--all --json``, ``--task logic2 --no-curriculum``
(ablation), ``--demo`` (Socrates example).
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

#: Default node budget: one bind per inference step plus slack for decoys.
DEFAULT_NODES = {"logic1": 6, "logic2": 8}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m diffgraph.concept_cli",
        description="Train a concept graph on concept vectors and export it for C++.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--task", action="append", default=None,
                   help=f"which task: {', '.join(sorted(CONCEPT_TASKS))}")
    p.add_argument("--all", action="store_true", help="both tasks")
    p.add_argument("--nodes", type=int, default=None,
                   help="graph nodes (default 6 for logic1, 8 for logic2)")
    p.add_argument("--width", type=int, default=None,
                   help="concept vector width, a power of two (default 16)")
    p.add_argument("--ops", choices=("soft", "bind"), default="soft",
                   help="basis: soft = BIND/BLEND/NEG/GATE/COPY; bind = BIND/NEG only")
    p.add_argument("--steps", type=int, default=1000, help="training steps per restart")
    p.add_argument("--restarts", type=int, default=6, help="number of restarts")
    p.add_argument("--lr", type=float, default=0.08, help="learning rate")
    p.add_argument("--batch", type=int, default=128,
                   help="rows per class in a batch (half positive)")
    p.add_argument("--refine", type=int, default=60,
                   help="discrete refinement steps (0 = off)")
    p.add_argument("--no-curriculum", action="store_true",
                   help="do not use the curriculum for chains")
    p.add_argument("--seed", type=int, default=0, help="random seed")
    p.add_argument("--out-dir", type=Path, default=GRAPHS_DIR, help="output directory for graphs")
    p.add_argument("--json", action="store_true", help="write the summary to results/")
    p.add_argument("--demo", action="store_true",
                   help="run the Socrates demo on trained graphs")
    p.add_argument("--quiet", action="store_true", help="suppress the step log")
    return p.parse_args(argv)


def make_task(name: str, width: int | None) -> ConceptTask:
    task = get_concept_task(name)
    if width is not None and width != task.width:
        if width < 4 or width & (width - 1):
            raise SystemExit(f"width must be a power of two >= 4, got {width}")
        task = replace(task, width=width, n_concepts=width - 1)
    return task


def print_table(result, max_rows: int = 8) -> None:
    """Print sample rows: fact, rule, query, expected, predicted."""
    ds = result.task.rows("full")
    pred = result.graph.confidence(ds.x)
    idx = np.concatenate((
        np.nonzero(ds.y >= 0.5)[0][: max_rows // 2],
        np.nonzero(ds.y < 0.5)[0][: max_rows // 2],
    ))
    print(f"      {'kind':<10} {'depth':>7}  {'want':>5}  {'got':>6}  {'ok':>3}")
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
    print(f"      ... total rows {ds.n_rows}, decision errors: {n_fail}")


def report(task: ConceptTask, result, out_dir: Path) -> dict:
    graph = result.graph
    score = result.score

    print(f"\n  Found structure ({graph.n_nodes} nodes, "
          f"{graph.n_nodes + graph.n_channels} slots, width {graph.width}):")
    for line in graph.text().splitlines():
        print(f"      {line}")

    print("\n  Examples (the full table was checked):")
    print_table(result)

    ds_full = task.rows("full")
    sum_x, sum_y = ds_full.checksums()
    print(f"\n  Table: {ds_full.n_rows} rows, {ds_full.n_channels} channels x "
          f"{ds_full.width}. Checksums (C++ prints the same): "
          f"x = {sum_x:.4f}, y = {sum_y:.4f}")

    print(f"\n  Decision accuracy on all {score.n} rows: "
          f"{score.accuracy * 100:.4f}%  ({score.correct}/{score.n})")
    print(f"  Mean confidence error: {score.mae:.8f}   "
          f"max: {score.max_err:.8f}")
    print(f"  After gradient only: {result.acc_gradient * 100:.2f}%  "
          f"(confidence {result.mae_gradient:.6f}); "
          f"refinement: {'yes' if result.refined else 'no'}")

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
    print(f"  Export: {path}")
    if not solved:
        print(f"  WARNING: task not solved; saved as {name},")
        print(f"            previous {task.name}.json left untouched.")

    summary = result.summary()
    summary["export"] = str(path)
    return summary


# Demo: the Socrates example
#: Human-readable glossary for the demo only: keys are Hadamard row indices
#: (0 = neutral). The graph itself only ever sees vectors.
LEXICON: dict[int, str] = {
    0: "·",
    1: "man",
    2: "mortal",
    3: "greek",
    4: "philosopher",
    5: "dog",
    6: "animal",
    7: "mammal",
    8: "breathes",
    9: "rational",
    10: "citizen",
    11: "athenian",
    12: "teacher",
    13: "student",
    14: "wise",
    15: "alive",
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
        print(f"No trained graph {one}. First run: "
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

    # 1. Modus Ponens: all men are mortal; Socrates is a man.
    add("MP", _channels_one(t1, cb, 1, (1, 2), 2, 1.0, 1.0),
        "Socrates is mortal (1.00)", True)
    # 2. Same inference with partial confidences.
    add("MP 0.9×0.9", _channels_one(t1, cb, 1, (1, 2), 2, 0.9, 0.9),
        "Socrates is mortal (0.81)", True)
    # 3. Modus Tollens: Socrates is not mortal -> he is not a man.
    add("MT", _channels_one(t1, cb, 2, (1, 2), 1, 0.8, 1.0,
                            neg_fact=True, neg_query=True),
        "Socrates is not a man (0.80)", True)
    # 4. Negative: "man" does not imply "Greek".
    add("does not follow", _channels_one(t1, cb, 1, (1, 2), 3, 1.0, 1.0),
        "Socrates is Greek (0.00)", False)

    x = np.stack(rows)
    y = g1.confidence(x)
    print("\n" + "=" * 70)
    print("  DEMO: concept space, trained logic1 graph")
    print("=" * 70)
    for name, got, note, want in zip(labels, y, notes, wants):
        ok = (got >= 0.5) == want
        print(f"  {name:<14} confidence {got:5.3f}   expected: {note:<28} "
              f"{'ok' if ok else 'FAIL'}")

    if two.exists():
        t2 = get_concept_task("logic2")
        g2 = HardConceptGraph.load(two)
        print("\n" + "=" * 70)
        print("  DEMO: two-rule chain (logic2)")
        print("=" * 70)
        # All Greeks are men; all men are mortal; Socrates is a Greek.
        chain = _channels_two(t2, cb, 3, (3, 1), (1, 2), 2, 0.9, 0.9, 0.9)
        got = g2.confidence(chain[None])[0]
        print(f"  greek -> man -> mortal: confidence {got:5.3f}  "
              f"(expected 0.729)")
        wrong = _channels_two(t2, cb, 3, (3, 1), (1, 5), 2, 1.0, 1.0, 1.0)
        got = g2.confidence(wrong[None])[0]
        print(f"  greek -> man -> dog:    confidence {got:5.3f}  "
              f"(expected 0.000)")

    print("\n  Concept lexicon:", ", ".join(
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
    print("  CONCEPT GRAPH: structure from vectors, not bits")
    print("=" * 70)
    print(f"  torch {torch.__version__}, threads: {torch.get_num_threads()}")
    print(f"  basis: {args.ops}, width: {tasks[0].width}, "
          f"steps: {args.steps}, restarts: {args.restarts}")
    print(f"  curriculum: "
          f"{'no' if args.no_curriculum else 'yes'}")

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
        print(f"  Task: {task.name}: {task.description}")
        print(f"  channels {task.n_channels} x width {task.width} = "
              f"{task.n_inputs} inputs, 1 output (confidence)")
        print(f"  rows: train {train_ds.n_rows}, full {full_ds.n_rows}")
        print(f"  nodes {cfg.n_nodes}, operations {args.ops}")
        print(f"{'=' * 70}")

        t0 = time.perf_counter()
        result = train_concept(task, cfg, full=full_ds, train=train_ds)
        print(f"  training took {time.perf_counter() - t0:.2f} s")
        summaries[task.name] = report(task, result, args.out_dir)

    total = time.perf_counter() - t_all
    print(f"\n{'=' * 70}")
    print(f"  Finished in {total:.2f} s")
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
        print(f"  Summary: {out}")

    all_ok = all(s["solved"] for s in summaries.values())
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
