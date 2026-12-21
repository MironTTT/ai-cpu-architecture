"""Stage 7 CLI: build the semantic codebook, train graphs, export to C++.

Examples::

    python -m diffgraph.sem_cli build                    # codebook + neighbours
    python -m diffgraph.sem_cli neighbours --word dog
    python -m diffgraph.sem_cli train --task facts1      # one fact, three questions
    python -m diffgraph.sem_cli train --all --ablate     # control run
    python -m diffgraph.sem_cli demo --graph results/graphs/analogy.json

100% on facts1/facts2/chain is algebra (unbinding), not meaning: it holds on
random vectors too. Only analogy needs semantics and collapses under --ablate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .csexport import CONCEPT_OPS  # noqa: F401  (documents the operator basis)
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

#: Per-task training config.
#:
#: ``tau_start=3.0``/``hard_start=0.6`` differ from stage 6 (2.0/0.35): with the
#: stage 6 values structure search stalled at 57% instead of 91%, because
#: temperature dropped before a second node could be tried.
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
        description="Semantic concept space: GloVe -> VSA -> C++.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("cmd", choices=("build", "neighbours", "train", "demo"),
                   help="build: codebook; neighbours: nearest words; "
                        "train: train and export; demo: examples")
    p.add_argument("--dim", type=int, default=DEFAULT_DIM, help="GloVe dimension")
    p.add_argument("--width", type=int, default=512, help="VSA vector width")
    p.add_argument("--quantize", choices=("dense", "bipolar"), default="dense",
                   help="dense: normalized, bipolar: sign (±1)")
    p.add_argument("--words", type=int, default=DEFAULT_VOCAB, help="lexicon words")
    p.add_argument("--task", action="append", default=None,
                   help=f"which task: {', '.join(TASKS)}")
    p.add_argument("--all", action="store_true", help="all tasks")
    p.add_argument("--ablate", choices=("shuf", "rand", "both"), default=None,
                   help="control experiment: vectors shuffled (shuf) or random (rand)")
    p.add_argument("--steps", type=int, default=None, help="steps per restart")
    p.add_argument("--restarts", type=int, default=None, help="restarts")
    p.add_argument("--nodes", type=int, default=None, help="graph nodes")
    p.add_argument("--refine", type=int, default=0, help="discrete refinement steps")
    p.add_argument("--seed", type=int, default=0, help="random seed")
    p.add_argument("--word", default="dog", help="word for neighbours")
    p.add_argument("--k", type=int, default=8, help="number of neighbours to show")
    p.add_argument("--graph", default=None, help="path to the graph JSON for demo")
    p.add_argument("--rows", type=int, default=8, help="number of examples in demo")
    p.add_argument("--out-dir", default=None, help="output directory for graphs")
    p.add_argument("--json", action="store_true", help="write the summary to results/")
    p.add_argument("--no-write", action="store_true", help="do not write files")
    p.add_argument("--quiet", action="store_true", help="suppress the training log")
    return p.parse_args(argv)


def kind_of(args: argparse.Namespace, variant: str = "none") -> str:
    base = f"glove{args.dim}-{args.quantize}"
    return base if variant == "none" else f"{base}-{variant}"


def print_space(space) -> dict:
    print(f"  Codebook: {space.kind}, width {space.width}")
    print(f"    words: {space.n_words}  (the first 500 are stage 6 words; their indices "
          f"match, otherwise all tables would shift)")
    print(f"    roles: {space.n_roles}  ->  {', '.join(space.role_names())}")
    print(f"    GloVe dimension: {space.dim}, leading components removed: "
          f"{space.drop_pcs}")
    print(f"    row scale: word {np.linalg.norm(space.words()[0]):.2f} "
          f"(=sqrt({space.width})), role {np.linalg.norm(space.role('subj')):.2f}, "
          f"neutral {np.linalg.norm(space.neutral()):.2f}")
    r = space.retention
    print(f"    geometry retention: corr(cos)={r.get('corr', 0):.4f}, "
          f"NN@1={100 * r.get('nn', 0):.1f}%, "
          f"mean pairwise cosine {r.get('mean_cos', 0):+.4f}")
    print()
    return {"kind": space.kind, "dim": space.dim, "width": space.width,
            "n_words": space.n_words, "quantize": space.quantize,
            "drop_pcs": space.drop_pcs, "retention": dict(r)}


def cmd_build(args) -> int:
    print("=" * 70)
    print("  SEMANTIC CONCEPT SPACE: codebook build (stage 7)")
    print("=" * 70)
    print()
    space = get_semantic_space(kind_of(args), args.width)
    info = print_space(space)
    probes = ("dog", "cat", "wolf", "king", "queen", "throne", "paris", "france",
              "table", "wood", "meat", "eat", "hospital", "doctor")
    print(f"  Nearest words (cosine in the codebook, not in GloVe):")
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
        print(f"  Quantization comparison (width {space.width}):")
        print(f"    dense    corr {rd.get('corr', 0):.4f}  NN@1 {100 * rd.get('nn', 0):.1f}%")
        print(f"    bipolar  corr {rb.get('corr', 0):.4f}  NN@1 {100 * rb.get('nn', 0):.1f}%")
        print("    (bipolar restores exact ±1 algebra but loses some geometry,")
        print("     which is measured, not assumed)")
        print()
    print(f"  Codebook file: {space_path(kind_of(args), args.width)}")
    print()
    return 0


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


def print_task_header(task, ds) -> None:
    sx, sy = ds.checksums()
    n_clause = task.n_clauses
    print(f"  Task {task.name}:")
    print(f"    channels: {ds.n_channels} ({', '.join(task.channels)})")
    print(f"    rows: {ds.n_rows}  (superposition: {n_clause} assertion"
          f"{'' if n_clause == 1 else 's'} per row)")
    print(f"    values: [{ds.x.min():.1f}, {ds.x.max():.1f}]")
    print(f"    checksums: x = {sx:.4f}, y = {sy:.4f}  "
          f"(C++ prints the same numbers)")
    if ds.exclude is not None:
        print(f"    analogy inputs are excluded from answers: {ds.exclude.shape[1]} "
              f"words per row (otherwise A itself would be the answer)")
    print()


def print_result(res, analysis: dict) -> None:
    g = res.graph
    print(f"  Structure (found by gradient, not hand-written):")
    for line in g.text().splitlines():
        print(f"    {line}")
    print()
    print(f"    nodes: {g.n_nodes}, parameters: 0 (nodes choose an operation; there are no weights)")
    print(f"    converged in {res.seconds:.1f} s, restarts: {res.config.restarts}, "
          f"basis: {res.config.ops}")
    print()
    print(f"    accuracy: {analysis['accuracy'] * 100:6.2f}%  "
          f"({analysis['correct']}/{analysis['rows']})")
    print(f"    cosine of the correct word: {analysis['mean_cos']:.4f}")
    print(f"    margin to the second word: min {analysis['min_margin']:+.4f}, "
          f"median {analysis['median_margin']:+.4f}")
    if analysis["accuracy"] < 1.0:
        print("    (not 100% is normal for analogies: the ceiling is set")
        print("     by GloVe geometry, not algebra; see docs/semantic_space.md)")
    print()


def print_demo(task, ds, graph, rows: int = 8) -> None:
    lex = task.lexicon
    pred, cos = graph.predict(ds.x, exclude=ds.exclude)
    idx = np.arange(min(rows, ds.n_rows))
    print(f"  Examples (answer searched among {task.n_words} words):")
    print(f"    {'query':34s} {'expected':12s} {'answer':12s} {'cos':>6s} {'margin':>7s}")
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
    """Write the graph so C++ can execute it without knowing about Python."""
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
        print(f"    without excluding inputs: {no_ex.accuracy * 100:6.2f}%")
        print("    (without that rule the task would measure whether A is similar to itself)")
        print()
    if args.cmd == "train" and name in ("facts1", "analogy"):
        print_demo(task, ds, res.graph, args.rows)

    export = None
    if out_dir is not None:
        export = str(export_graph(task, ds, res, cfg, analysis, kind))
        print(f"    graph written: {export}")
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
    print("  SEMANTIC CONCEPT SPACE: training (stage 7)")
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

    # Control run: same training, corrupted vectors.
    ablations: dict[str, dict] = {}
    if args.ablate:
        variants = ["shuf", "rand"] if args.ablate == "both" else [args.ablate]
        for var in variants:
            vkind = kind_of(args, var)
            for name in names:
                print(f"  --- ablation {var}: {name} ---")
                r = run_task(args, name, vkind, None)
                ablations[f"{var}/{name}"] = {
                    "task": name, "variant": var, "accuracy": r["accuracy"],
                    "mean_cos": r["mean_cos"], "nodes": r["nodes"],
                    "structure": r["structure"],
                }

    total = time.perf_counter() - started
    solved = [n for n, r in results.items() if r["solved"]]
    print("=" * 70)
    print(f"  TOTAL: {len(results)} tasks in {total:.1f} s; "
          f"100% on {len(solved)} of {len(results)}")
    print("=" * 70)
    print()
    print(f"  {'task':9s} {'nodes':>6s} {'rows':>7s} {'accuracy':>9s} "
          f"{'cos':>7s} {'margin':>8s} {'s':>6s}")
    for name, r in results.items():
        print(f"  {name:9s} {r['nodes']:6d} {r['rows']:7d} "
              f"{r['accuracy'] * 100:8.2f}% {r['mean_cos']:7.4f} "
              f"{r['min_margin']:+8.4f} {r['seconds']:6.1f}")
    print()
    if ablations:
        print("  Control experiments (same graph, different vectors):")
        print(f"    {'variant/task':24s} {'accuracy':>9s} {'cos':>7s}")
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
            # The verdict needs both variants to hurt: a single collapse means
            # the fit failed (chain under shuf: 100% -> 3.68% at cos 0.06).
            if all(abs(drop) > 0.02 for _, _, drop in rows):
                drops = ", ".join(f"{var} -{drop * 100:.1f} pts" for var, _, drop in rows)
                print(f"    {name}: {drops}; the graph relied on meaning")
            elif any(abs(drop) > 0.02 for _, _, drop in rows):
                parts = "; ".join(
                    f"{var} {r['accuracy'] * 100:.1f}% (cos {r['mean_cos']:+.3f})"
                    for var, r, _ in rows
                )
                print(f"    {name}: ambiguous: {parts}")
                print("      one variant failed to converge and cannot be used to judge")
            else:
                parts = ", ".join(
                    f"{var} {r['accuracy'] * 100:.1f}%" for var, r, _ in rows
                )
                print(f"    {name}: accuracy does not change ({parts});")
                print("      the task is solved by algebra, without meaning")
        print()

    if args.json and not args.no_write:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / "semantic_space.json"
        # Cumulative: a single-task run must not erase the other graphs or the
        # headline number; foreign codebooks are never merged in.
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
        # Ablations merge by "variant/task" so a single-task run keeps the
        # control run of the others.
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
        print(f"  summary written: {path}")
        print()
    return 0


def cmd_demo(args) -> int:
    from .wsexport import HardWordGraph
    from .semtask import task_from_dataset

    # --graph wins over --task: it can show any file, including a foreign one.
    if args.graph:
        path = Path(args.graph)
    elif args.task:
        path = GRAPHS_DIR / f"{args.task[0]}.json"
    else:
        path = GRAPHS_DIR / "facts1.json"
    if not path.exists():
        print(f"  no such graph: {path}")
        print("  train it first: python -m diffgraph.sem_cli train --all")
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
    print(f"  Accuracy on all rows: {acc * 100:.2f}% ({ds.n_rows} rows)")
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
    raise SystemExit(f"unknown command: {args.cmd}")


if __name__ == "__main__":
    sys.exit(main())
