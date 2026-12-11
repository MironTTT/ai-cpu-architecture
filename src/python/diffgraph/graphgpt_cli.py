"""Command line entry point for Graph-GPT training, evaluation and generation.

``train`` builds either the order-2 transition (stage 9) or the deep state-space
model (stage 10); ``eval`` scores a checkpoint on the held-out stories, including
the gender-agreement metric; ``check`` compares the exported graph in C++ with the
PyTorch reference token by token; ``demo`` calls the C++ generator.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from . import statelm
from .graphgpt import (DATA_DIR, DEFAULT_ORDER, DEFAULT_VOCAB, GRAPH_PATH,
                       OUT_DIR, PROJECT_ROOT, UNK, WIDTH, TransitionLM,
                       Vocabulary, build_examples, evaluate, export,
                       load_corpus, train)

CPP_EXE = PROJECT_ROOT / "src" / "cpp" / "graph_evolve.exe"
DEEP_CHECKPOINT = statelm.DEEP_DIR / "model.pt"
TRANS_CHECKPOINT = OUT_DIR / "model.pt"


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _vocab_of_graph(graph_path: Path) -> tuple[Vocabulary, dict]:
    """Words come from the codebook JSON the graph points at."""
    graph = _read_json(graph_path)
    vectors = Path(graph["dataset"]["vectors"])
    if not vectors.is_absolute():
        vectors = PROJECT_ROOT / vectors
    words = _read_json(vectors.with_suffix(".json"))["words"]
    return Vocabulary(words=words, index={w: i for i, w in enumerate(words)}), graph


def _split_stories(corpus: Path, val_frac: float = 0.05) -> tuple[list, list]:
    stories = load_corpus(corpus)
    n_val = max(1, int(len(stories) * val_frac))
    return stories[:-n_val], stories[-n_val:]


def _load_trans_model(graph_path: Path, checkpoint: Path,
                      vocab: Vocabulary, graph: dict) -> TransitionLM:
    model = TransitionLM(len(vocab), width=int(graph["width"]),
                         order=int(graph.get("order", DEFAULT_ORDER)))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()
    return model


def cmd_train(args: argparse.Namespace) -> int:
    corpus = Path(args.corpus)
    if args.arch == "deep":
        cfg = statelm.DeepConfig(width=args.width, layers=args.layers,
                                 window=args.window, warmup=args.warmup)
        warm = None
        if args.resume:
            vocab = Vocabulary.build(load_corpus(corpus), max_words=args.max_words,
                                     min_count=3)
            warm = statelm.load_checkpoint(Path(args.resume), vocab)
            cfg.width, cfg.layers = warm.width, warm.layers
            print(f"resumed:     {args.resume}")
        result = statelm.train(corpus, cfg, max_words=args.max_words,
                               epochs=args.epochs, batch=args.batch, lr=args.lr,
                               seed=args.seed,
                               checkpoint=None if args.no_checkpoint
                               else Path(args.out_dir) / "model.pt",
                               model=warm, verbose=not args.quiet)
        out_dir, graph_path = Path(args.out_dir), Path(args.graph)
        if not args.no_checkpoint:
            statelm.save_checkpoint(result, out_dir / "model.pt")
            print(f"checkpoint:  {out_dir / 'model.pt'}")
        graph = statelm.export(result, out_dir=out_dir, graph_path=graph_path,
                              corpus_path=args.corpus)
        print(f"graph:      {graph_path}")
        print(f"matrices:   {len(graph['matrices'])} of {args.width}x{args.width}")
        return 0

    result = train(corpus_path=corpus.resolve(), width=args.width, order=args.order,
                   max_words=args.max_words, epochs=args.epochs, batch=args.batch,
                   lr=args.lr, seed=args.seed, verbose=not args.quiet)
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


def cmd_eval(args: argparse.Namespace) -> int:
    graph_path = Path(args.graph)
    vocab, graph = _vocab_of_graph(graph_path)
    _, val_stories = _split_stories(Path(args.corpus))
    if args.arch == "deep":
        model = statelm.load_checkpoint(Path(args.checkpoint), vocab)
        top1, ppl = statelm.evaluate(model, val_stories, vocab)
        logits = statelm.iter_story_logits(model, val_stories, vocab, arch="deep")
        shape = f"{model.layers} layers x {model.width}"
    else:
        model = _load_trans_model(graph_path, Path(args.checkpoint), vocab, graph)
        ctx, target = build_examples(val_stories, vocab, model.order)
        top1, ppl = evaluate(model, ctx, target)
        logits = statelm.iter_story_logits(model, val_stories, vocab, arch="trans")
        shape = f"order {model.order}"
    rep = statelm.gender_report(val_stories, logits, vocab)

    payload = {
        "arch": args.arch,
        "graph": str(graph_path),
        "checkpoint": str(args.checkpoint),
        "model": shape,
        "val_stories": len(val_stories),
        "val_top1": round(top1, 5),
        "val_ppl": round(ppl, 3),
        "gender": {
            "positions": rep.n,
            "pair_accuracy": round(rep.pair, 5),
            "emitted_pronoun": round(rep.emitted, 5),
            "emitted_right": round(rep.emitted_right, 5),
            "after_name_positions": rep.n_name,
            "after_name_pair": round(rep.pair_name, 5),
        },
    }
    if args.demo_json:
        text = _read_json(Path(args.demo_json)).get("text", "")
        payload["demo"] = statelm.demo_gender_check(text)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model:        {args.arch}, {shape}, {n_params:,} params".replace(",", " "))
    print(f"  val top-1:    {top1 * 100:.2f}%")
    print(f"  val ppl:      {ppl:.2f}")
    print(f"  gender rows:  {rep.n}")
    print(f"  gender pair:  {rep.pair * 100:.2f}%   (after a name: "
          f"{rep.pair_name * 100:.2f}%, n={rep.n_name})")
    print(f"  pronoun out:  {rep.emitted * 100:.2f}% argmax, "
          f"right {rep.emitted_right * 100:.2f}%")
    if args.demo_json and "demo" in payload:
        d = payload["demo"]
        print(f"  demo text:    {d['pronouns']} pronouns, "
              f"{d['agree_rate'] * 100:.1f}% agree")
        if d["flips"]:
            print(f"  flips:        {', '.join(d['flips'])}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
        print(f"  JSON:         {args.out}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """PyTorch greedy ids vs the same graph executed by the C++ engine."""
    if not CPP_EXE.exists():
        print(f"missing engine: {CPP_EXE}", file=sys.stderr)
        return 1
    graph_path = Path(args.graph)
    vocab, graph = _vocab_of_graph(graph_path)
    model = statelm.load_checkpoint(Path(args.checkpoint), vocab)
    seed = [vocab.index.get(t, UNK) for t in args.prompt.split()]
    if UNK in seed:
        print("prompt has words outside the vocabulary", file=sys.stderr)
        return 1
    want = statelm.greedy_ids(model, seed, args.tokens)

    out = Path(tempfile.gettempdir()) / "graphgpt-check.json"
    cmd = [str(CPP_EXE), "--generate", str(graph_path.resolve()),
           "--prompt", args.prompt,
           "--tokens", str(args.tokens), "--temperature", "0.05", "--top-k", "1",
           "--repeat-penalty", "1.0", "--seed", "0", "--out", str(out)]
    code = subprocess.call(cmd, cwd=str(PROJECT_ROOT))
    if code != 0:
        return code
    got = _read_json(out)["ids"]
    n = min(len(want), len(got))
    for i in range(n):
        if want[i] != got[i]:
            print(f"MISMATCH at token {i}: python {vocab.words[want[i]]!r} "
                  f"({want[i]}) vs C++ {vocab.words[got[i]]!r} ({got[i]})")
            return 1
    ok = len(want) == len(got)
    print(f"\n  parity: {n}/{n} tokens identical "
          f"({'OK' if ok else 'lengths differ'})")
    return 0 if ok else 1


def cmd_demo(args: argparse.Namespace) -> int:
    if not CPP_EXE.exists():
        print(f"missing engine: {CPP_EXE}", file=sys.stderr)
        return 1
    cmd = [str(CPP_EXE), "--generate", str(Path(args.graph).resolve()),
           "--prompt", args.prompt,
           "--tokens", str(args.tokens), "--temperature", str(args.temperature),
           "--top-k", str(args.top_k), "--repeat-penalty", str(args.repeat_penalty),
           "--seed", str(args.seed)]
    if args.sentences:
        cmd += ["--sentences", str(args.sentences)]
        # "generate N sentences" means do not stop on a model-predicted ending.
        cmd += ["--ignore-eos"]
    if args.out:
        cmd += ["--out", str(Path(args.out).resolve())]
    return subprocess.call(cmd, cwd=str(PROJECT_ROOT))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m diffgraph.graphgpt_cli",
                                description="Graph-GPT: train, evaluate, run the C++ generator.")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train and export the graph")
    t.add_argument("--arch", choices=("deep", "trans"), default="deep")
    t.add_argument("--corpus", type=Path, default=DATA_DIR / "corpus.txt")
    t.add_argument("--out-dir", type=Path, default=OUT_DIR)
    t.add_argument("--graph", type=Path, default=GRAPH_PATH)
    t.add_argument("--width", type=int, default=WIDTH)
    t.add_argument("--layers", type=int, default=statelm.DEFAULT_LAYERS)
    t.add_argument("--window", type=int, default=statelm.DEFAULT_WINDOW)
    t.add_argument("--warmup", type=int, default=statelm.DEFAULT_WARMUP)
    t.add_argument("--order", type=int, default=DEFAULT_ORDER)
    t.add_argument("--max-words", type=int, default=DEFAULT_VOCAB)
    t.add_argument("--epochs", type=int, default=statelm.DEFAULT_EPOCHS)
    t.add_argument("--batch", type=int, default=statelm.DEFAULT_BATCH)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--resume", type=Path, default=None,
                   help="continue from a deep checkpoint with a fresh schedule")
    t.add_argument("--no-checkpoint", action="store_true")
    t.add_argument("--quiet", action="store_true")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("eval", help="score a checkpoint: top-1, ppl, gender agreement")
    e.add_argument("--arch", choices=("deep", "trans"), default="deep")
    e.add_argument("--graph", type=Path, default=statelm.DEEP_GRAPH)
    e.add_argument("--corpus", type=Path, default=DATA_DIR / "corpus.txt")
    e.add_argument("--checkpoint", type=Path, default=None)
    e.add_argument("--demo-json", type=Path, default=None)
    e.add_argument("--out", type=Path, default=None)
    e.set_defaults(func=cmd_eval)

    c = sub.add_parser("check", help="Python vs C++ token-by-token parity")
    c.add_argument("--graph", type=Path, default=statelm.DEEP_GRAPH)
    c.add_argument("--checkpoint", type=Path, default=None)
    c.add_argument("--prompt", default="once upon a time")
    c.add_argument("--tokens", type=int, default=24)
    c.set_defaults(func=cmd_check)

    d = sub.add_parser("demo", help="run graph_evolve.exe --generate")
    d.add_argument("--graph", type=Path, default=statelm.DEEP_GRAPH)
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
    if getattr(args, "checkpoint", None) is None:
        if args.cmd in ("eval", "check"):
            deep = getattr(args, "arch", "deep") == "deep"
            args.checkpoint = DEEP_CHECKPOINT if deep else TRANS_CHECKPOINT
    if args.cmd == "train" and args.arch == "deep" and args.graph == GRAPH_PATH:
        # Keep the stage-9 graph intact: the deep model writes its own file.
        args.graph = statelm.DEEP_GRAPH
        if args.out_dir == OUT_DIR:
            args.out_dir = statelm.DEEP_DIR
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
