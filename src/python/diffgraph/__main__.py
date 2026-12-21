"""CLI: train a topology and export the graph for the C++ engine.

``python -m diffgraph --task parity4``; ``--task add8 --build`` assembles the
ripple-carry reference without training.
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

#: Default node budget. add8 needs a chain of eight full adders, which cannot be
#: built on eight nodes.
DEFAULT_NODES = {"add8": 64}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m diffgraph",
        description="Graph topology training (Gumbel-Softmax) and export for C++.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--task", action="append", default=None,
                   help=f"which task: {', '.join(sorted(TASKS))} (can be repeated)")
    p.add_argument("--all", action="store_true", help="all tasks (including the slow add8)")
    p.add_argument("--nodes", type=int, default=None,
                   help="graph nodes (default 8; 64 for add8)")
    p.add_argument("--ops", choices=("hard", "all"), default="hard",
                   help="operation basis: hard for gates only, all adds probabilistic nodes")
    p.add_argument("--steps", type=int, default=3000, help="training steps per restart")
    p.add_argument("--restarts", type=int, default=8, help="number of restarts")
    p.add_argument("--lr", type=float, default=0.15, help="learning rate")
    p.add_argument("--tau-start", type=float, default=2.0, help="initial temperature")
    p.add_argument("--tau-end", type=float, default=0.1, help="final temperature")
    p.add_argument("--range-weight", type=float, default=0.05,
                   help="penalty weight for values outside [0,1]")
    p.add_argument("--batch", type=int, default=8,
                   help="mini-batch size (0 = full batch)")
    p.add_argument("--soft-out", action=argparse.BooleanOptionalAction, default=True,
                   help="soft output: gives a gradient to cold nodes (use --no-soft-out to disable)")
    p.add_argument("--refine", type=int, default=120,
                   help="discrete refinement steps after the gradient (0 = off)")
    p.add_argument("--refine-rows", type=int, default=None,
                   help="table rows scanned during refinement (default all; 4096 for add8)")
    p.add_argument("--hard-start", type=float, default=0.3,
                   help="fraction of steps before straight-through is enabled (0..1)")
    p.add_argument("--seed", type=int, default=0, help="random seed")
    p.add_argument("--out-dir", type=Path, default=GRAPHS_DIR, help="output directory for graphs")
    p.add_argument("--json", action="store_true", help="write the summary to results/")
    p.add_argument("--build", action="store_true",
                   help="do not train; build the structural graph (ripple-carry for add8)")
    p.add_argument("--quiet", action="store_true", help="suppress the restart log")
    return p.parse_args(argv)


def print_truth_table(task: Task, graph: HardGraph, max_print: int = 16) -> bool:
    """Check the WHOLE table but print only its head.

    add8 has 65536 rows, so printing all of them is pointless: verification runs
    vectorized over every row and only a sample reaches the screen.
    """
    x, y = task.table()
    if graph.is_soft:
        got_all = (graph.simulate_all_float(x) >= 0.5).astype(np.int32)
    else:
        got_all = graph.simulate_all(x)
    ok = bool(np.all(got_all == y))

    show = min(max_print, len(x))
    width = max(12, task.n_inputs * 2)
    print(f"      {'inputs':<{width}}  want  got")
    for r in range(show):
        bits = "".join(str(int(v)) for v in x[r])
        want = "".join(str(int(v)) for v in y[r])
        got = "".join(str(int(v)) for v in got_all[r])
        match = want == got
        print(f"      {bits:<{width}}  {want:<4}  {got:<5}  {'ok' if match else 'FAIL'}")
    if show < len(x):
        print(f"      ... {len(x) - show} more rows checked, "
              f"all {'valid' if ok else 'NOT valid'}")
    return ok


def report(task: Task, result: TrainResult, out_dir: Path) -> dict:
    best = result.best
    graph = best.graph
    soft_nodes = sum(1 for op in graph.ops if op not in HARD_OPS)

    print(f"\n  Found structure ({graph.n_nodes} nodes, {graph.edge_count()} edges):")
    for line in graph.describe().splitlines():
        print(f"      {line}")

    print("\n  Truth table:")
    table_ok = print_truth_table(task, graph)

    acc = best.acc_examples * 100.0
    print(f"\n  Accuracy on all {task.n_examples} inputs: {acc:.2f}%")
    semantic = "float" if graph.is_soft else "integer"
    print(f"  Matches {semantic} C++ semantics: {'yes' if best.bit_exact else 'NO'}")
    print(f"  Truth table rechecked independently: {'yes' if table_ok else 'NO'}")
    print(f"  C++ execution: {graph.execution}  "
          f"(probabilistic nodes: {soft_nodes})")

    # An unsolved graph must not overwrite a solved one: otherwise `--refine 0`
    # silently corrupts results/graphs/<task>.json and the next C++ run honestly
    # reports FAIL where everything used to work.
    solved = best.acc_examples >= 1.0 and best.bit_exact and table_ok
    name = f"{task.name}.json" if solved else f"{task.name}.unsolved.json"
    path = out_dir / name
    graph.save(path)
    print(f"  Export: {path}")
    if not solved:
        print(f"  WARNING: task not solved; saved as {name},")
        print(f"            previous {task.name}.json left untouched.")

    summary = result.summary()
    summary["export"] = str(path)
    summary["truth_table_ok"] = table_ok
    return summary


def build_structural(names: list[str], out_dir: Path) -> int:
    """Build a structural graph and verify it on the whole table.

    No training involved: the structure is given explicitly. Needed for tasks where
    training does not converge but the C++ engine still has to be checked over the
    full table.
    """
    from .structural import STRUCTURAL

    print("=" * 70)
    print("  STRUCTURAL GRAPH: built by hand, no training")
    print("=" * 70)

    rc = 0
    for name in names:
        if name not in STRUCTURAL:
            print(f"\n  No structural builder for task {name} "
                  f"(available: {', '.join(sorted(STRUCTURAL))})")
            rc = 2
            continue

        task = get_task(name)
        graph = STRUCTURAL[name]()

        print(f"\n{'=' * 70}")
        print(f"  Task: {task.name}: {task.description}")
        print(f"  inputs {task.n_inputs}, outputs {task.n_outputs}, "
              f"examples {task.n_examples}")
        print(f"{'=' * 70}")

        print(f"\n  Structure ({graph.n_nodes} nodes, {graph.edge_count()} edges):")
        for line in graph.describe().splitlines():
            print(f"      {line}")

        print("\n  Truth table:")
        table_ok = print_truth_table(task, graph)

        x, y = task.table()
        got = graph.simulate_all(x)
        acc = float(np.mean(np.all(got == y, axis=1)))
        print(f"\n  Accuracy on all {task.n_examples} inputs: {acc * 100:.2f}%")
        print(f"  Truth table rechecked independently: {'yes' if table_ok else 'NO'}")
        print(f"  C++ execution: {graph.execution}")

        if acc >= 1.0 and table_ok:
            path = out_dir / f"{task.name}.json"
            graph.save(path)
            print(f"  Export: {path}")
        else:
            rc = 1
            print("  NOT saved: the structure does not pass full enumeration.")
    return rc


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # The Windows console is not UTF-8 by default; without this the Russian log
    # text turns into mojibake once output is redirected to a file.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    torch.set_num_threads(1)  # tensors are tiny; threads only get in the way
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
    print("  DIFFERENTIABLE GRAPH: topology training (Gumbel-Softmax)")
    print("=" * 70)
    print(f"  torch {torch.__version__}, threads: {torch.get_num_threads()}")
    print(f"  basis: {args.ops} ({len(ops)} operations), steps: {args.steps}, "
          f"restarts: {args.restarts}")

    summaries: dict[str, dict] = {}
    t_all = time.perf_counter()

    for task in tasks:
        cfg = make_cfg(task)
        print(f"\n{'=' * 70}")
        print(f"  Task: {task.name}: {task.description}")
        print(f"  inputs {task.n_inputs}, outputs {task.n_outputs}, examples {task.n_examples}")
        print(f"  nodes {cfg.n_nodes}")
        print(f"{'=' * 70}")

        t0 = time.perf_counter()
        result = train(task, cfg, seed0=args.seed)
        elapsed = time.perf_counter() - t0
        print(f"  training took {elapsed:.2f} s, restarts used: {len(result.history)}")
        summaries[task.name] = report(task, result, args.out_dir)

    total = time.perf_counter() - t_all
    print(f"\n{'=' * 70}")
    print(f"  Finished in {total:.2f} s")
    print(f"{'=' * 70}")

    if args.json:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = RESULTS_DIR / "diff_graph_training.json"

        # The summary is cumulative. Different tasks need different bases (``--ops``
        # is per run), so they are trained by separate commands; rewriting the file
        # each run would keep only the last task. Tasks absent here are preserved.
        tasks_out = dict(summaries)
        if out.exists():
            try:
                prev = json.loads(out.read_text(encoding="utf-8"))
                for name, entry in (prev.get("tasks") or {}).items():
                    tasks_out.setdefault(name, entry)
            except (OSError, json.JSONDecodeError):
                pass   # a corrupt file must not abort the training run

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
        print(f"  Summary: {out}")

    # Exit code is the signal for scripts: every task must be solved.
    all_ok = all(s["accuracy_examples"] >= 1.0 and s["bit_exact"] for s in summaries.values())
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
