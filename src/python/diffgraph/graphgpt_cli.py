"""Command line entry point for Graph-GPT training and C++ generation."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import torch

from .graphgpt import (DATA_DIR, DEFAULT_ORDER, DEFAULT_VOCAB, GRAPH_PATH,
                       OUT_DIR, PROJECT_ROOT, WIDTH, export, train)

CPP_EXE = PROJECT_ROOT / "src" / "cpp" / "graph_evolve.exe"


def cmd_train(args: argparse.Namespace) -> int:
    result = train(corpus_path=Path(args.corpus).resolve(), width=args.width,
                   order=args.order, max_words=args.max_words, epochs=args.epochs,
                   batch=args.batch, lr=args.lr, seed=args.seed, verbose=not args.quiet)
    if not args.no_checkpoint:
        path = Path(args.out_dir) / "model.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(result.model.state_dict(), path)
        print(f"checkpoint:  {path}")
    graph = export(result, out_dir=args.out_dir, graph_path=args.graph,
                   corpus_path=args.corpus)
    print(f"graph:      {args.graph}")
    print(f"codebook:   {graph['dataset']['vectors']}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    if not CPP_EXE.exists():
        print(f"missing engine: {CPP_EXE}", file=sys.stderr)
        return 1
    cmd = [str(CPP_EXE), "--generate", str(args.graph), "--prompt", args.prompt,
           "--tokens", str(args.tokens), "--temperature", str(args.temperature),
           "--top-k", str(args.top_k), "--repeat-penalty", str(args.repeat_penalty),
           "--seed", str(args.seed)]
    if args.sentences:
        cmd += ["--sentences", str(args.sentences)]
    if args.out:
        cmd += ["--out", str(args.out)]
    return subprocess.call(cmd, cwd=str(PROJECT_ROOT))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m diffgraph.graphgpt_cli",
                                description="Graph-GPT: train transition matrices, run C++ generator.")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train and export the graph")
    t.add_argument("--corpus", type=Path, default=DATA_DIR / "corpus.txt")
    t.add_argument("--out-dir", type=Path, default=OUT_DIR)
    t.add_argument("--graph", type=Path, default=GRAPH_PATH)
    t.add_argument("--width", type=int, default=WIDTH)
    t.add_argument("--order", type=int, default=DEFAULT_ORDER)
    t.add_argument("--max-words", type=int, default=DEFAULT_VOCAB)
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--no-checkpoint", action="store_true")
    t.add_argument("--quiet", action="store_true")
    t.set_defaults(func=cmd_train)

    d = sub.add_parser("demo", help="run graph_evolve.exe --generate")
    d.add_argument("--graph", type=Path, default=GRAPH_PATH)
    d.add_argument("--prompt", default="once upon a time")
    d.add_argument("--tokens", type=int, default=140)
    d.add_argument("--sentences", type=int, default=8)
    d.add_argument("--temperature", type=float, default=0.9)
    d.add_argument("--top-k", type=int, default=8)
    d.add_argument("--repeat-penalty", type=float, default=1.15)
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--out", type=Path, default=None)
    d.set_defaults(func=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
