"""Run the 10-turn held-out demo for Graph-GPT, BARE-only and the hybrid.

Replies are parsed from graph_evolve's chat output.  Quality is the multiset
token F1 against the held-out reference reply (the same metric used by the
Graph-GPT chat stage); speed is the engine-reported decode rate.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "python"))

from diffgraph.graphgpt import tokenize  # noqa: E402

EXE = ROOT / "src" / "cpp" / "graph_evolve.exe"
DEMO = ROOT / "data" / "bare_dialog" / "demo10.jsonl"
OUT = ROOT / "results" / "bare_dialog"
CHAT_RE = re.compile(r"\[chat\] tokens=(\d+) steps=(\d+) eos=(\d+) unk=(\d+) "
                     r"prompt_ms=([0-9.]+) gen_ms=([0-9.]+) speed=([0-9.]+) tok/s"
                     r"(?: bare=(\d+) graph=(\d+) fallback=(\d+))?")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def token_f1(reply: str, reference: str) -> float:
    a = collections.Counter(tokenize(reply))
    b = collections.Counter(tokenize(reference))
    if not a or not b:
        return 0.0
    overlap = sum((a & b).values())
    precision = overlap / sum(a.values())
    recall = overlap / sum(b.values())
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def run_mode(mode: str, args: list[str], rows: list[dict], max_tokens: int,
             out_path: Path) -> dict:
    prompts = "\n".join(r["user"] for r in rows) + "\n"
    cmd = [str(EXE), *args, "--tokens", str(max_tokens)]
    result = subprocess.run(cmd, input=prompts, cwd=ROOT, capture_output=True,
                            text=True, encoding="utf-8")
    if result.returncode != 0:
        raise SystemExit(f"{mode} failed: {result.stderr}")
    out_path.write_text(result.stdout, encoding="utf-8")
    turns = []
    current_user = ""
    for line in result.stdout.splitlines():
        if line.startswith("User: "):
            current_user = line[6:].strip()
        elif line.startswith("Bot: "):
            reply = line[5:].strip()
            turns.append({"user": current_user, "reply": reply})
        else:
            m = CHAT_RE.search(line)
            if m and turns:
                t = turns[-1]
                t["tokens"] = int(m.group(1))
                t["steps"] = int(m.group(2))
                t["eos"] = int(m.group(3))
                t["unk"] = int(m.group(4))
                t["prompt_ms"] = float(m.group(5))
                t["gen_ms"] = float(m.group(6))
                t["speed"] = float(m.group(7))
                if m.group(8) is not None:
                    t["bare_tokens"] = int(m.group(8))
                    t["graph_tokens"] = int(m.group(9))
                    t["fallback_tokens"] = int(m.group(10))
    if len(turns) != len(rows):
        raise SystemExit(f"{mode}: parsed {len(turns)} turns, expected {len(rows)}")
    for t, r in zip(turns, rows):
        t["reference"] = r["bot"]
        t["f1"] = round(token_f1(t["reply"], r["bot"]), 6)
        t["exact"] = int(t["reply"].strip().lower() ==
                         r["bot"].strip().lower())
    total_gen_ms = sum(t["gen_ms"] for t in turns)
    total_steps = sum(t["steps"] for t in turns)
    total_prompt_ms = sum(t["prompt_ms"] for t in turns)
    summary = {
        "mode": mode,
        "turns": turns,
        "turns_count": len(turns),
        "token_f1_macro": round(sum(t["f1"] for t in turns) / len(turns), 6),
        "exact_matches": sum(t["exact"] for t in turns),
        "decode_steps": total_steps,
        "decode_ms": round(total_gen_ms, 4),
        "prompt_ms": round(total_prompt_ms, 4),
        "decode_tokens_per_sec": round(total_steps * 1000.0 / total_gen_ms, 2)
        if total_gen_ms > 0 else 0.0,
        "end_to_end_steps_per_sec": round(
            total_steps * 1000.0 / (total_gen_ms + total_prompt_ms), 2)
        if total_gen_ms + total_prompt_ms > 0 else 0.0,
        "bare_tokens": sum(t.get("bare_tokens", 0) for t in turns),
        "graph_tokens": sum(t.get("graph_tokens", 0) for t in turns),
        "fallback_tokens": sum(t.get("fallback_tokens", 0) for t in turns),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", default=str(DEMO))
    parser.add_argument("--out", default=str(OUT / "demo-hybrid.json"))
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--bare-model", default=str(
        ROOT / "results" / "bare_dialog" / "model-k8-semantic256.bare"))
    parser.add_argument("--fast-model", default=str(
        ROOT / "results" / "bare_dialog" / "model-k8-semantic512-t8b16.bare"))
    args = parser.parse_args()

    rows = read_jsonl(Path(args.demo))
    OUT.mkdir(parents=True, exist_ok=True)
    modes = {
        "graph": ["--chat"],
        "bare": ["--hybrid", "--bare-model", args.bare_model, "--bare-threshold", "0.0",
                 "--bare-top", "16"],
        "hybrid": ["--hybrid", "--bare-model", args.bare_model, "--bare-threshold", "0.2",
                   "--bare-top", "16", "--bare-top-m", "32"],
        "hybrid_fast": ["--hybrid", "--bare-model", args.fast_model,
                        "--bare-threshold", "0.2", "--bare-top", "16",
                        "--bare-top-m", "64", "--bare-sketch-top", "8",
                        "--bare-sketch-scan", "64"],
    }
    report = {}
    for mode, mode_args in modes.items():
        summary = run_mode(mode, mode_args, rows, args.tokens,
                           OUT / f"demo-{mode}.txt")
        report[mode] = summary
        print(f"[demo] mode={mode} f1={summary['token_f1_macro']:.4f} "
              f"exact={summary['exact_matches']} decode_tok_s="
              f"{summary['decode_tokens_per_sec']:.1f} bare={summary['bare_tokens']} "
              f"graph={summary['graph_tokens']}")
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    print(f"[demo] out={args.out}")


if __name__ == "__main__":
    main()
