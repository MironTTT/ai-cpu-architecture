"""CLI: train the word graph on 500 words and export it for the C++ engine.

Prints codebook orthogonality, table checksums, the learned structure, accuracy
(overall / by role / seen vs unseen) and the theoretical cosine ceiling 1/sqrt(k).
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

#: Default node budget: a bind per question plus room for intermediates.
DEFAULT_NODES = {"svo1": 3, "svo2": 6, "svo12": 6}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m diffgraph.word_cli",
        description="Graph on 500 real words: training and export for C++.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--task", action="append", default=None,
                   help=f"which task: {', '.join(sorted(WORD_TASKS))}")
    p.add_argument("--all", action="store_true", help="all tasks")
    p.add_argument("--kind", choices=("hash", "hadamard"), default="hash",
                   help="codebook: hash for near-orthogonal ±1; hadamard for exact")
    p.add_argument("--width", type=int, default=None, help="vector width (512)")
    p.add_argument("--nodes", type=int, default=None,
                   help="graph nodes (default 3 / 6 / 6)")
    p.add_argument("--ops", choices=("soft", "bind"), default="soft",
                   help="basis: soft = BIND/BLEND/NEG/GATE/COPY; bind = BIND/NEG only")
    p.add_argument("--loss", choices=("ce", "cos"), default="ce",
                   help="loss: ce over the lexicon, cos for 1-cos (ablation)")
    p.add_argument("--steps", type=int, default=700, help="steps per restart")
    p.add_argument("--restarts", type=int, default=3, help="restarts")
    p.add_argument("--lr", type=float, default=0.05, help="learning rate")
    p.add_argument("--batch", type=int, default=128, help="rows per batch")
    p.add_argument("--refine", type=int, default=0,
                   help="discrete refinement steps (0 = off)")
    p.add_argument("--seed", type=int, default=0, help="random seed")
    p.add_argument("--out-dir", default=None, help="output directory for graphs")
    p.add_argument("--json", action="store_true", help="write the summary to results/")
    p.add_argument("--no-write", action="store_true", help="do not write files")
    p.add_argument("--demo", action="store_true", help="show example phrases")
    return p.parse_args(argv)


# Printing
def print_lexicon(kind: str, width: int) -> dict:
    lex = get_lexicon(kind, width)
    st = lex.gram_stats()
    print(f"  Codebook: {kind}, width {width}")
    print(f"    words: {N_WORDS}  ({N_NOUNS} nouns + {N_VERBS} verbs)")
    print(f"    roles: {len(ROLES)}  ->  {', '.join(f'{k}={v}' for k, v in ROLES.items())}")
    print(f"    indices: 0 = neutral ALL(const), 1..{N_WORDS} = words, "
          f"{N_WORDS + 1}..{N_WORDS + len(ROLES)} = roles")
    print(f"    |cos| off-diagonal: max {st['max_abs_cos']:.4f}, "
          f"rms {st['rms_cos']:.4f}")
    print(f"    random ±1 gives {st['theory_rms']:.4f}; "
          f"Hadamard gives exactly 0")
    if kind == "hash":
        print(f"    (500 words are near-orthogonal: {st['rms_cos']:.3f} "
              f"instead of 0, which is the VSA property)")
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
    print(f"  Task {task.name}:")
    print(f"    channels: {ds.n_channels} ({', '.join(task.channels)}), "
          f"output depth: {task.depth}")
    print(f"    rows: {ds.n_rows}  "
          f"(triples: {task.n_triples}, simple: {min(task.n_simple, task.n_triples)}, "
          f"composite: {task.n_triples - min(task.n_simple, task.n_triples)})")
    print(f"    train: {tr.n_rows} rows ({100 * tr.n_rows / ds.n_rows:.1f}%), "
          f"unseen words: {un.n_rows} ({100 * un.n_rows / ds.n_rows:.1f}%)")
    print(f"    value range: [{ds.x.min():.0f}, {ds.x.max():.0f}]  "
          f"(sums up to ±{3 * task.n_clauses} are normal for superposition)")
    print(f"    checksums: x = {sx:.4f}, y = {sy:.4f}")
    print(f"    (C++ prints the same numbers, so the table is identical)")
    print()


def print_result(res, analysis: dict) -> None:
    g = res.graph
    print(f"  Structure (found by gradient, not hand-written):")
    for line in g.text().splitlines():
        print(f"    {line}")
    print()
    print(f"    nodes: {g.n_nodes}, edges: {2 * g.n_nodes}, parameters: 0 "
          f"(nodes choose an operation; there are no weights)")
    print(f"    converged in {res.seconds:.1f} s, restarts: {res.config.restarts}, "
          f"loss: {res.config.loss}, basis: {res.config.ops}")
    print()
    print(f"    accuracy:            {analysis['accuracy'] * 100:6.2f}%  "
          f"({analysis['correct']}/{analysis['rows']})")
    if analysis["accuracy_seen"] is not None:
        print(f"      seen words:        {analysis['accuracy_seen'] * 100:6.2f}%  "
              f"({analysis['rows_seen']} rows)")
    if analysis["accuracy_unseen"] is not None:
        print(f"      unseen words:      {analysis['accuracy_unseen'] * 100:6.2f}%  "
              f"({analysis['rows_unseen']} rows)  <- transfer to new words")
    roles = analysis["by_role"]
    print("      by role:           " + ",  ".join(
        f"{k} {v * 100:.2f}%" for k, v in roles.items() if v is not None))
    depths = analysis["by_depth"]
    if depths["simple"] is not None and depths["composite"] is not None:
        print(f"      simple/composite: {depths['simple'] * 100:.2f}% / "
              f"{depths['composite'] * 100:.2f}%")
    print()
    print(f"    cosine of the correct word: {analysis['mean_cos']:.4f}   "
          f"theory 1/sqrt(k) = {analysis['cos_theory']:.4f}")
    print(f"    margin to the second word: min {analysis['min_margin']:+.4f}, "
          f"median {analysis['median_margin']:+.4f}")
    print(f"    all margins are positive; there are no errors on any row"
          if analysis["min_margin"] > 0 else
          f"    WARNING: some rows have a negative margin")
    print()
    verdict = "the graph solves the task completely (100%)" if analysis["accuracy"] >= 1.0 \
        else "the graph does NOT solve the task completely"
    print(f"    VERDICT: {verdict}")
    print()


def print_demo(res, ds, rows: int = 8) -> None:
    """Show sample phrases: question and graph answer."""
    g = res.graph
    n = ds.n_rows
    # Mix simple, compound and unseen-word rows when present.
    picks: list[int] = []
    for mask in (ds.simple & ds.seen, ~ds.simple & ds.seen, ~ds.seen):
        idx = np.nonzero(mask)[0]
        if len(idx):
            picks.extend(int(i) for i in idx[: max(1, rows // 3)])
    picks = picks[:rows]
    pred, cos = g.predict(ds.x[picks])
    print(f"  Examples (answer searched among {N_WORDS} words):")
    print(f"    {'phrase':44s} {'question':12s} {'expected':10s} {'answer':10s} "
          f"{'cos':>6s} {'margin':>7s}")
    for k, i in enumerate(picks):
        y = int(ds.y[i])
        rl = ["who", "does what", "what"][int(ds.role[i])]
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
            # Word names are for readable C++ output only; execution never uses them.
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
        print(f"    graph written: {path}")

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
    print("  WORD2CONCEPT: graph on real words (stage 6)")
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
    print(f"  TOTAL: {len(results)} tasks in {total:.2f} s, "
          f"{'all solved at 100%' if solved else 'NOT all solved'}")
    print("=" * 70)
    print()
    print(f"  {'task':8s} {'nodes':>6s} {'rows':>7s} {'accuracy':>9s} "
          f"{'unseen':>11s} {'cos':>7s} {'theory':>7s} {'s':>6s}")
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
        print(f"  summary written: {path}")
        print()

    return 0 if solved else 1


if __name__ == "__main__":
    sys.exit(main())
