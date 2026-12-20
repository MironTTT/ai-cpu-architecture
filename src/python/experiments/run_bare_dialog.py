"""Reproduce the dialogue BARE, semantic-codebook and hybrid measurements.

The suite prepares the BlendedSkillTalk task, builds the PMI+SVD codebooks,
trains the primary models, evaluates held-out answer tokens, measures the
fast LSH+sketch configuration, runs the hybrid held-out sweep and the 10-turn
demo.  Use ``--skip-train`` to re-evaluate existing model files without
retraining.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "bare_dialog"
OUT = ROOT / "results" / "bare_dialog"
BARE = ROOT / "src" / "bare" / "bare.exe"
GRAPH = ROOT / "src" / "cpp" / "graph_evolve.exe"
PREPARE = ROOT / "src" / "python" / "bare_dialog_prepare.py"
SEMANTIC = ROOT / "src" / "python" / "bare_semantic.py"
DEMO = ROOT / "src" / "python" / "experiments" / "run_hybrid_demo.py"


def run(args: list[str], quiet: bool = True) -> str:
    print(f"[dialog-suite] cmd={' '.join(str(x) for x in args[:5])}")
    result = subprocess.run([str(x) for x in args], cwd=ROOT, text=True,
                            capture_output=True)
    if not quiet and result.stdout.strip():
        print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip())
    if result.returncode != 0:
        raise SystemExit(f"command failed ({result.returncode}): {args}")
    return result.stdout


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def train(name: str, pairs: str, val: str, window: int, codebook: str,
          embeddings: str = "", extra: list[str] | None = None) -> None:
    args = [
        BARE, "train", "--vocab", DATA / "vocab.txt",
        "--pairs", DATA / pairs, "--val", DATA / val,
        "--model", OUT / f"model-{name}.bare",
        "--json", OUT / f"train-{name}.json",
        "--window", str(window), "--context-mode", "bundle",
        "--context-window", str(window), "--codebook", codebook,
        "--memory", "fuzzy", "--table-mb", "128", "--shards", "64",
        "--seed", "42", "--decode-limit", "0", "--no-train-eval",
    ]
    if embeddings:
        args += ["--embeddings", DATA / embeddings]
    if extra:
        args += extra
    run(args, quiet=False)


def evaluate(name: str, model: str, pairs: str, extra: list[str] | None = None) -> dict:
    path = OUT / f"eval-{name}.json"
    run([BARE, "eval", "--model", OUT / model, "--pairs", DATA / pairs,
         "--json", path, "--decode-limit", "0", *(extra or [])])
    return load(path)["metrics"]


def bench_gen(name: str, model: str, extra: list[str] | None = None) -> dict:
    path = OUT / f"bench-{name}.json"
    run([BARE, "bench-gen", "--model", OUT / model, "--prompt", "hello",
         "--tokens", "500", "--repeats", "3", "--temperature", "0.8",
         "--top-k", "5", "--json", path, *(extra or [])])
    return load(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--skip-semantic", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-hybrid", action="store_true")
    parser.add_argument("--skip-demo", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.skip_prepare:
        run([sys.executable, PREPARE, "--window", "16"])
    if not args.skip_semantic:
        run([sys.executable, SEMANTIC, "--window", "8", "--rank", "512",
             "--dims", "256,512"])

    if not args.skip_train:
        train("k8-word", "train_answer_k8.txt", "val_answer_k8.txt", 8, "word")
        train("k8-semantic256", "train_answer_k8.txt", "val_answer_k8.txt", 8,
              "semantic", "semantic-256.hv")
        train("k8-semantic512", "train_answer_k8.txt", "val_answer_k8.txt", 8,
              "semantic", "semantic-512.hv")
        train("k12-semantic512", "train_answer_k12.txt", "val_answer_k12.txt", 12,
              "semantic", "semantic-512.hv")
        train("k16-semantic512", "train_answer_k16.txt", "val_answer_k16.txt", 16,
              "semantic", "semantic-512.hv")
        train("k8-dialogue-word", "train_dialogue_answer_k8.txt",
              "val_dialogue_answer_k8.txt", 8, "word")
        train("k8-stream-word", "train_stream_k8.txt", "val_stream_k8.txt", 8,
              "word", extra=["--table-mb", "256"])
        train("k8-semantic512-t8b16", "train_answer_k8.txt", "val_answer_k8.txt", 8,
              "semantic", "semantic-512.hv",
              extra=["--lsh-tables", "8", "--lsh-key-bits", "16"])

    metrics: dict = {
        "k8-word": evaluate("k8-word", "model-k8-word.bare", "val_answer_k8.txt"),
        "k8-semantic256": evaluate("k8-semantic256", "model-k8-semantic256.bare",
                                   "val_answer_k8.txt"),
        "k8-semantic512": evaluate("k8-semantic512", "model-k8-semantic512.bare",
                                   "val_answer_k8.txt"),
        "k12-semantic512": evaluate("k12-semantic512", "model-k12-semantic512.bare",
                                    "val_answer_k12.txt"),
        "k16-semantic512": evaluate("k16-semantic512", "model-k16-semantic512.bare",
                                    "val_answer_k16.txt"),
        "k8-dialogue-word": evaluate("k8-dialogue-word",
                                     "model-k8-dialogue-word.bare",
                                     "val_dialogue_answer_k8.txt"),
        "k8-stream-word": evaluate("k8-stream-word", "model-k8-stream-word.bare",
                                   "val_stream_k8.txt"),
        "k8-stream-word-m128": evaluate("k8-stream-word-m128",
                                        "model-k8-stream-word.bare",
                                        "val_stream_k8.txt", ["--top-m", "128"]),
        "k8-semantic256-m64": evaluate("k8-semantic256-m64",
                                       "model-k8-semantic256.bare",
                                       "val_answer_k8.txt", ["--top-m", "64"]),
        "resonance2": evaluate("k8-semantic512-r2", "model-k8-semantic512.bare",
                               "val_answer_k8.txt",
                               ["--top-m", "64", "--resonance", "2",
                                "--resonance-weight", "0.35"]),
        "resonance3": evaluate("k8-semantic512-r3", "model-k8-semantic512.bare",
                               "val_answer_k8.txt",
                               ["--top-m", "64", "--resonance", "3",
                                "--resonance-weight", "0.35"]),
        "fast-sketch8": evaluate("k8-semantic512-t8b16-sketch8",
                                 "model-k8-semantic512-t8b16.bare",
                                 "val_answer_k8.txt",
                                 ["--top-m", "64", "--sketch-top", "8",
                                  "--sketch-scan", "64"]),
    }
    speed = {
        "full-semantic256": bench_gen("full-semantic256", "model-k8-semantic256.bare"),
        "fast-sketch8": bench_gen(
            "fast-sketch8", "model-k8-semantic512-t8b16.bare",
            ["--top-m", "64", "--sketch-top", "8", "--sketch-scan", "64"]),
        "fast-sketch2-16x15": bench_gen(
            "fast-sketch2-16x15", "model-k8-semantic512.bare",
            ["--top-m", "64", "--sketch-top", "2", "--sketch-scan", "64"]),
    }
    summary: dict = {
        "task": load(DATA / "meta.json"),
        "semantic": load(DATA / "semantic-meta.json"),
        "metrics": metrics,
        "speed": speed,
        "reference": {
            "graphgpt_chat_val_top1": 0.2411,
            "graphgpt_chat_perplexity": 81.29,
            "graphgpt_chat_heldout_token_f1": 0.157,
        },
        "targets": {
            "top1": 0.30,
            "top5": 0.50,
            "tokens_per_sec": 100000.0,
            "met": {
                "top1": False,
                "top5": False,
                "tokens_per_sec_fast_config": speed["fast-sketch8"]["tok_per_sec"] >= 100000.0,
            },
            "note": "top-1/top-5 targets refer to held-out answer tokens; the fast "
                    "config meets the speed target, the full config does not.",
        },
    }
    if not args.skip_hybrid and GRAPH.exists():
        hybrid_out = OUT / "hybrid-eval-semantic256.json"
        run([GRAPH, "--hybrid-eval", DATA / "val_eval.txt",
             "--bare-model", OUT / "model-k8-semantic256.bare",
             "--bare-threshold", "0.2", "--bare-top", "16",
             "--bare-top-m", "32", "--hybrid-out", hybrid_out])
        summary["hybrid"] = load(hybrid_out)
        fast_out = OUT / "hybrid-eval-fast.json"
        run([GRAPH, "--hybrid-eval", DATA / "val_eval.txt",
             "--bare-model", OUT / "model-k8-semantic512-t8b16.bare",
             "--bare-threshold", "0.2", "--bare-top", "16",
             "--bare-top-m", "64", "--bare-sketch-top", "8",
             "--bare-sketch-scan", "64", "--hybrid-out", fast_out])
        summary["hybrid_fast"] = load(fast_out)
    if not args.skip_demo:
        run([sys.executable, DEMO])
        summary["demo"] = load(OUT / "demo-hybrid.json")

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)
                                      + "\n", encoding="utf-8")
    print(f"[dialog-suite] summary={OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
