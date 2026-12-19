"""Run the BARE benchmark suite and build results/bare/summary.json.

Build the engine first with src/bare/build.ps1. The runner prepares the 10k
TinyStories pairs, runs the microbenchmarks, trains the online model, evaluates
train and held-out splits, and records generation and codebook measurements.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXE = ROOT / "src" / "bare" / "bare.exe"
PREPARE = ROOT / "src" / "python" / "bare_prepare.py"
OUT = ROOT / "results" / "bare"


def run(args: list[str]) -> None:
    print(f"[bare-run] cmd={' '.join(args[:3])}")
    result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True)
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip())
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def load_json(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--ops-repeats", type=int, default=7)
    parser.add_argument("--memory-repeats", type=int, default=7)
    parser.add_argument("--threads", default="1,2,4,6,12")
    parser.add_argument("--thread-updates", type=int, default=4_000_000)
    parser.add_argument("--thread-repeats", type=int, default=3)
    args = parser.parse_args()

    if not EXE.exists():
        raise SystemExit(f"missing {EXE}; build with src/bare/build.ps1 first")
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.skip_prepare:
        run([sys.executable, str(PREPARE)])

    exe = str(EXE)
    run([exe, "selftest", "--out", "results/bare/selftest.json"])
    run([exe, "selftest", "--scalar", "--out", "results/bare/selftest-scalar.json"])
    run([exe, "ops", "--out", "results/bare/ops.json", "--repeats", str(args.ops_repeats)])
    run([exe, "memory", "--out", "results/bare/memory.json", "--table-mbs", "4,12,64",
         "--shards", "64", "--repeats", str(args.memory_repeats)])
    run([exe, "threads", "--out", "results/bare/threads.json", "--threads", args.threads,
         "--table-mb", "4", "--shards", "64", "--updates", str(args.thread_updates),
         "--repeats", str(args.thread_repeats)])
    run([exe, "train", "--vocab", "data/bare/vocab.txt", "--pairs", "data/bare/train.txt",
         "--val", "data/bare/val.txt", "--model", "results/bare/model.bare",
         "--json", "results/bare/train.json", "--window", "2", "--table-mb", "4",
         "--shards", "64", "--seed", "42", "--decode-limit", "0"])
    run([exe, "eval", "--model", "results/bare/model.bare", "--pairs", "data/bare/train.txt",
         "--json", "results/bare/eval-train.json"])
    run([exe, "eval", "--model", "results/bare/model.bare", "--pairs", "data/bare/val.txt",
         "--json", "results/bare/eval-val.json"])
    run([exe, "codebook", "--model", "results/bare/model.bare",
         "--out", "results/bare/codebook.json", "--queries", "256"])
    run([exe, "generate", "--model", "results/bare/model.bare", "--prompt", "once upon a time",
         "--tokens", "40", "--temperature", "0.8", "--top-k", "5", "--seed", "42",
         "--json", "results/bare/generate.json"])
    run([exe, "generate", "--model", "results/bare/model.bare", "--prompt", "in and",
         "--tokens", "30", "--temperature", "0.0", "--top-k", "1", "--seed", "42",
         "--ignore-eos", "--json", "results/bare/generate-chain.json"])
    run([exe, "bench-gen", "--model", "results/bare/model.bare", "--prompt", "once upon a time",
         "--tokens", "500", "--repeats", "5", "--temperature", "0.8", "--top-k", "5",
         "--json", "results/bare/bench-gen.json"])
    run([exe, "bench-gen", "--model", "results/bare/model.bare", "--prompt", "once upon a time",
         "--tokens", "500", "--repeats", "5", "--temperature", "0.8", "--top-k", "5",
         "--no-verify", "--json", "results/bare/bench-gen-noverify.json"])
    run([exe, "bench-gen", "--model", "results/bare/model.bare", "--prompt", "in and",
         "--tokens", "30", "--repeats", "20", "--temperature", "0.0", "--top-k", "1",
         "--json", "results/bare/bench-gen-chain.json"])

    ops = load_json("ops.json")
    memory = load_json("memory.json")
    threads = load_json("threads.json")
    summary = {
        "selftest": load_json("selftest.json"),
        "selftest_scalar": load_json("selftest-scalar.json"),
        "ops": {
            "scalar": ops["backends"]["scalar"],
            "avx2": ops["backends"].get("avx2"),
        },
        "memory": memory["results"],
        "memory_layout": {
            "bucket_bytes": memory["bucket_bytes"],
            "slots_per_bucket": memory["slots_per_bucket"],
            "shards": memory["shards"],
            "codebook_concepts": memory["codebook_concepts"],
        },
        "threads": threads["modes"],
        "threads_settings": {
            "table_mb": threads["table_mb"],
            "shards": threads["shards"],
            "updates_per_thread": threads["updates_per_thread"],
            "repeats": threads["repeats"],
        },
        "codebook": load_json("codebook.json"),
        "train": load_json("train.json"),
        "eval_train": load_json("eval-train.json"),
        "eval_val": load_json("eval-val.json"),
        "generation": load_json("generate.json"),
        "generation_chain": load_json("generate-chain.json"),
        "bench_gen": load_json("bench-gen.json"),
        "bench_gen_noverify": load_json("bench-gen-noverify.json"),
        "bench_gen_chain": load_json("bench-gen-chain.json"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[bare-run] summary={OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
