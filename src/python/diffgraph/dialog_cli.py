"""Command line entry point for the Graph-GPT chat model.

``prepare`` builds pairs and vocab from BlendedSkillTalk; ``train`` fits the
stage-10 recurrence and exports the int8 engine files; ``eval`` reloads a
checkpoint and scores it; ``demo`` drives the C++ ``--chat`` mode with fixed
prompts and compares the replies with the expected synthetic answers.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import torch

from . import dialoggpt as dg
from .dialog_data import read_jsonl
from .graphgpt import PROJECT_ROOT, detokenize, tokenize
from .statelm import DeepConfig, load_checkpoint

CPP_EXE = PROJECT_ROOT / "src" / "cpp" / "graph_evolve.exe"
CHAT_DIR = dg.CHAT_DIR


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _echo_utf8(text: str) -> None:
    """Forward the engine output without the console code page rejecting it."""
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is not None:
        buffer.write(text.encode("utf-8"))
        buffer.flush()
    else:
        sys.stdout.write(text)


def cmd_prepare(args: argparse.Namespace) -> int:
    from .dialog_data import prepare

    stats = prepare(max_dialogues=args.dialogues, out_dir=Path(args.data_dir))
    for key, value in stats.__dict__.items():
        print(f"[prepare] {key}={value}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    vocab = dg.load_vocab(Path(args.vocab))
    train_rows = read_jsonl(Path(args.train_jsonl))
    val_rows = read_jsonl(Path(args.val_jsonl))
    cfg = DeepConfig(width=args.width, layers=args.layers)
    result = dg.train(train_rows, val_rows, vocab, cfg=cfg, epochs=args.epochs,
                      batch=args.batch, lr=args.lr, seed=args.seed,
                      device=args.device, out_dir=Path(args.out_dir),
                      verbose=not args.quiet)
    out_dir, graph_path = Path(args.out_dir), Path(args.graph)
    graph = dg.export(result, out_dir=out_dir, graph_path=graph_path)
    print(f"[export] graph={graph_path} vocab={out_dir / 'vocab.json'} "
          f"matrices={len(graph['matrices'])}")
    dg.save_checkpoint(result.model, result.cfg, out_dir / "model.pt")

    samples = []
    for prompt, expected in dg.DEMO_PROMPTS:
        tokens = dg.greedy_reply(result.model, vocab, prompt, device="cpu")
        reply = detokenize(tokens)
        ok = reply == expected
        samples.append({"user": prompt, "bot": reply, "expected": expected,
                        "exact": ok})
        if not args.quiet:
            print(f"[demo] user={prompt!r} bot={reply!r} exact={ok}")
    (out_dir / "demo-python.json").write_text(
        json.dumps(samples, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    vocab = dg.load_vocab(Path(args.vocab))
    model = load_checkpoint(Path(args.checkpoint), vocab)
    val_rows = read_jsonl(Path(args.val_jsonl))
    examples = dg.examples_from_rows(val_rows, vocab)
    batches = dg.make_batches(examples, args.batch)
    top1, ppl, n_tokens = dg.evaluate_batches(model, batches, torch.device("cpu"))
    print(f"[eval] pairs={len(examples)} target_tokens={n_tokens} "
          f"val_top1={top1 * 100:.2f}% val_ppl={ppl:.2f}")

    samples = []
    for prompt, expected in dg.DEMO_PROMPTS:
        tokens = dg.greedy_reply(model, vocab, prompt, device="cpu")
        reply = detokenize(tokens)
        samples.append({"user": prompt, "bot": reply, "expected": expected,
                        "exact": reply == expected})
        print(f"[demo] user={prompt!r} bot={reply!r} exact={reply == expected}")
    if args.out:
        payload = {"pairs": len(examples), "target_tokens": n_tokens,
                   "val_top1": round(top1, 5), "val_ppl": round(ppl, 3),
                   "demo": samples}
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2)
                                  + "\n", encoding="utf-8")
        print(f"[eval] json={args.out}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    if not CPP_EXE.exists():
        print(f"missing engine: {CPP_EXE}", file=sys.stderr)
        return 1
    if not (CHAT_DIR / "meta.json").exists():
        print(f"missing chat export: {CHAT_DIR}", file=sys.stderr)
        return 1
    prompts = [p for p, _ in dg.DEMO_PROMPTS]
    stdin_text = "\n".join(prompts) + "\n"
    cmd = [str(CPP_EXE), "--chat", "--chat-dir", str(CHAT_DIR),
           "--tokens", str(args.tokens), "--temperature", str(args.temperature),
           "--top-k", str(args.top_k), "--repeat-penalty", str(args.repeat_penalty),
           "--seed", str(args.seed)]
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), input=stdin_text,
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    _echo_utf8(proc.stdout)
    sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        return proc.returncode

    replies = {}
    current = None
    for line in proc.stdout.splitlines():
        if line.startswith("User: "):
            current = line[len("User: "):]
        elif line.startswith("Bot: ") and current is not None:
            replies[current] = line[len("Bot: "):]
            current = None
    rows = []
    exact = 0
    for prompt, expected in dg.DEMO_PROMPTS:
        got = replies.get(prompt, "")
        ok = got == expected
        exact += int(ok)
        rows.append({"user": prompt, "bot": got, "expected": expected,
                     "exact": ok})
    report = {"prompts": len(rows), "exact": exact, "rows": rows,
              "temperature": args.temperature, "top_k": args.top_k,
              "seed": args.seed, "tokens": args.tokens}
    out = Path(args.out) if args.out else CHAT_DIR / "demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    demo_txt = Path(args.text_out) if args.text_out else CHAT_DIR / "demo.txt"
    demo_txt.write_text(proc.stdout, encoding="utf-8")
    print(f"[demo] exact={exact}/{len(rows)} json={out} text={demo_txt}")
    return 0


CHAT_LINE = re.compile(
    r"\[chat\] tokens=(\d+) steps=(\d+) eos=(\d+) unk=(\d+) "
    r"prompt_ms=([\d.]+) gen_ms=([\d.]+) speed=([\d.]+) tok/s")


def cmd_bench(args: argparse.Namespace) -> int:
    if not CPP_EXE.exists():
        print(f"missing engine: {CPP_EXE}", file=sys.stderr)
        return 1
    prompts = [p for p, _ in dg.DEMO_PROMPTS]
    stdin_text = "".join(f"{p}\n" for _ in range(args.repeat) for p in prompts)
    cmd = [str(CPP_EXE), "--chat", "--chat-dir", str(CHAT_DIR),
           "--tokens", str(args.tokens), "--temperature", "0.01",
           "--top-k", "1", "--repeat-penalty", "1.0", "--seed", "42"]
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), input=stdin_text,
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        return proc.returncode
    rows = [tuple(m.groups()) for m in CHAT_LINE.finditer(proc.stdout)]
    if not rows:
        print("no [chat] lines in engine output", file=sys.stderr)
        return 1
    tokens = sum(int(r[0]) for r in rows)
    steps = sum(int(r[1]) for r in rows)
    prompt_ms = sum(float(r[4]) for r in rows)
    gen_ms = sum(float(r[5]) for r in rows)
    speeds = sorted(float(r[6]) for r in rows)
    median = speeds[len(speeds) // 2]
    engine = "int8-avx2"
    for line in proc.stdout.splitlines():
        if line.strip().startswith("engine:"):
            engine = line.split(":", 1)[1].strip()
    payload = {
        "engine": engine,
        "turns": len(rows),
        "tokens": tokens,
        "steps": steps,
        "prompt_ms_total": round(prompt_ms, 3),
        "gen_ms_total": round(gen_ms, 3),
        "tokens_per_second": round(steps * 1000.0 / max(gen_ms, 1e-9), 1),
        "median_tokens_per_second": round(float(median), 1),
        "min_tokens_per_second": round(float(speeds[0]), 1),
        "max_tokens_per_second": round(float(speeds[-1]), 1),
        "us_per_token": round(gen_ms * 1000.0 / max(steps, 1), 2),
        "prompts": prompts,
        "repeat": args.repeat,
        "tokens_per_reply_limit": args.tokens,
        "temperature": 0.01,
        "top_k": 1,
    }
    out = Path(args.out) if args.out else CHAT_DIR / "bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"[bench] engine={engine} turns={len(rows)} steps={steps} "
          f"tps={payload['tokens_per_second']} median_tps={payload['median_tokens_per_second']} "
          f"us_per_token={payload['us_per_token']} json={out}")
    return 0


def token_f1(prediction: str, reference: str) -> float:
    p = Counter(tokenize(prediction))
    r = Counter(tokenize(reference))
    if not p or not r:
        return 0.0
    overlap = sum((p & r).values())
    precision = overlap / sum(p.values())
    recall = overlap / sum(r.values())
    return 0.0 if precision + recall == 0.0 else (
        2.0 * precision * recall / (precision + recall))


def cmd_validate(args: argparse.Namespace) -> int:
    """Generate greedy C++ replies for every held-out user turn."""
    rows = read_jsonl(dg.VAL_JSONL)
    filtered: list[tuple[str, str]] = []
    for row in rows:
        user = " ".join(row["user"].split())
        if not user or user in ("exit", "quit") or not tokenize(user):
            continue
        filtered.append((user, row["bot"]))
    stdin_text = "".join(f"{u}\n" for u, _ in filtered)
    cmd = [str(CPP_EXE), "--chat", "--chat-dir", str(CHAT_DIR),
           "--tokens", str(args.tokens), "--temperature", "0.01",
           "--top-k", "1", "--repeat-penalty", "1.0", "--seed", "42"]
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), input=stdin_text,
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        return proc.returncode
    pairs: list[str] = []
    for line in proc.stdout.splitlines():
        if line.startswith("Bot: "):
            pairs.append(line[len("Bot: "):])
    if len(pairs) != len(filtered):
        print(f"reply count mismatch: got {len(pairs)} for {len(filtered)} inputs",
              file=sys.stderr)
        return 1
    f1s = [token_f1(got, ref) for (_, ref), got in zip(filtered, pairs)]
    exact = sum(1 for (_, ref), got in zip(filtered, pairs)
                if tokenize(got) == tokenize(ref))
    examples = []
    for (user, ref), got, f1 in list(zip(filtered, pairs, f1s))[: args.show]:
        examples.append({"user": user, "reference": ref, "bot": got,
                         "token_f1": round(f1, 4)})
    payload = {
        "pairs": len(filtered),
        "exact_token_match": exact,
        "exact_token_match_rate": round(exact / max(len(filtered), 1), 5),
        "mean_token_f1": round(sum(f1s) / max(len(f1s), 1), 4),
        "tokens_per_reply_limit": args.tokens,
        "examples": examples,
    }
    out = Path(args.out) if args.out else CHAT_DIR / "valgen.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"[validate] pairs={payload['pairs']} "
          f"exact={payload['exact_token_match_rate'] * 100:.2f}% "
          f"token_f1={payload['mean_token_f1']:.3f} json={out}")
    for row in examples[:5]:
        print(f"[validate] user={row['user']!r} ref={row['reference']!r} "
              f"bot={row['bot']!r} f1={row['token_f1']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m diffgraph.dialog_cli",
                                description="Graph-GPT chat: data, training, C++ demo.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("prepare", help="build dialogue pairs and vocab")
    pr.add_argument("--dialogues", type=int, default=4819)
    pr.add_argument("--data-dir", type=Path, default=dg.DATA_DIR)
    pr.set_defaults(func=cmd_prepare)

    t = sub.add_parser("train", help="train the chat model and export the engine files")
    t.add_argument("--train-jsonl", type=Path, default=dg.TRAIN_JSONL)
    t.add_argument("--val-jsonl", type=Path, default=dg.VAL_JSONL)
    t.add_argument("--vocab", type=Path, default=dg.VOCAB_PATH)
    t.add_argument("--out-dir", type=Path, default=CHAT_DIR)
    t.add_argument("--graph", type=Path, default=dg.CHAT_GRAPH)
    t.add_argument("--width", type=int, default=512)
    t.add_argument("--layers", type=int, default=dg.DEFAULT_LAYERS)
    t.add_argument("--epochs", type=int, default=dg.DEFAULT_EPOCHS)
    t.add_argument("--batch", type=int, default=dg.DEFAULT_BATCH)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    t.add_argument("--quiet", action="store_true")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("eval", help="score a checkpoint and print greedy replies")
    e.add_argument("--checkpoint", type=Path, default=CHAT_DIR / "model.pt")
    e.add_argument("--vocab", type=Path, default=dg.VOCAB_PATH)
    e.add_argument("--val-jsonl", type=Path, default=dg.VAL_JSONL)
    e.add_argument("--batch", type=int, default=32)
    e.add_argument("--out", type=Path, default=None)
    e.set_defaults(func=cmd_eval)

    d = sub.add_parser("demo", help="run graph_evolve.exe --chat with fixed prompts")
    d.add_argument("--tokens", type=int, default=40)
    d.add_argument("--temperature", type=float, default=0.0)
    d.add_argument("--top-k", type=int, default=1)
    d.add_argument("--repeat-penalty", type=float, default=1.0)
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--out", type=Path, default=None)
    d.add_argument("--text-out", type=Path, default=None)
    d.set_defaults(func=cmd_demo)

    b = sub.add_parser("bench", help="measure C++ chat token throughput")
    b.add_argument("--repeat", type=int, default=20)
    b.add_argument("--tokens", type=int, default=40)
    b.add_argument("--out", type=Path, default=None)
    b.set_defaults(func=cmd_bench)

    v = sub.add_parser("validate", help="generation metrics on held-out user turns")
    v.add_argument("--tokens", type=int, default=40)
    v.add_argument("--show", type=int, default=10)
    v.add_argument("--out", type=Path, default=None)
    v.set_defaults(func=cmd_validate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
