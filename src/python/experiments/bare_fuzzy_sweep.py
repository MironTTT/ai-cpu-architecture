"""Measure held-out quality and query cost across LSH geometries.

Each configuration trains the same 8-token bundle model with sparse updates
disabled, evaluates held-out top-1/top-5, and records mean LSH candidate count,
pipeline latency and warmed generation throughput. Results are written to
results/bare_fuzzy/geometry.json.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXE = ROOT / "src" / "bare" / "bare.exe"
DATA = ROOT / "data" / "bare_k8"
OUT = ROOT / "results" / "bare_fuzzy"
RESULT = OUT / "geometry.json"

CONFIGS = [
    (8, 13), (12, 13), (16, 13),
    (12, 14), (16, 14), (8, 15), (12, 15), (16, 15),
]


def run(args: list[str]) -> str:
    proc = subprocess.run(args, cwd=ROOT, text=True, capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(f"failed: {' '.join(args)}\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def measure(tables: int, key_bits: int, temp: Path) -> dict:
    name = f"t{tables}-k{key_bits}"
    model = temp / f"model-{name}.bare"
    train_json = temp / f"train-{name}.json"
    latency_json = temp / f"latency-{name}.json"
    run([
        str(EXE), "train",
        "--vocab", str(DATA / "vocab.txt"),
        "--pairs", str(DATA / "train.txt"),
        "--val", str(DATA / "val.txt"),
        "--model", str(model),
        "--json", str(train_json),
        "--window", "8", "--table-mb", "4", "--shards", "64", "--seed", "42",
        "--decode-limit", "0",
        "--context-mode", "bundle", "--context-window", "8",
        "--weights", "1,1,1,1,1,1,2,4",
        "--codebook", "word", "--char-n", "3", "--memory", "fuzzy",
        "--lsh-tables", str(tables), "--lsh-key-bits", str(key_bits),
        "--neighbors", "1", "--radius", "384",
        "--top-m", "32", "--beta", "0.02", "--prior", "0.01", "--prior-top", "16",
        "--max-dist", "512",
        "--codebook-tables", "32", "--codebook-key-bits", "12",
    ])
    train = json.loads(train_json.read_text(encoding="utf-8"))
    run([
        str(EXE), "fuzzy-latency",
        "--model", str(model), "--pairs", str(DATA / "val.txt"),
        "--queries", "500", "--repeats", "5", "--out", str(latency_json),
    ])
    latency = json.loads(latency_json.read_text(encoding="utf-8"))
    gen = run([
        str(EXE), "bench-gen",
        "--model", str(model), "--prompt", "once upon a time",
        "--tokens", "300", "--repeats", "3",
        "--temperature", "0.8", "--top-k", "5",
    ])
    tok_line = next(line for line in gen.splitlines() if line.startswith("[gen-bench]"))
    tok_per_sec = float(tok_line.split("tok_per_sec=")[1].split()[0])
    return {
        "lsh_tables": tables,
        "lsh_key_bits": key_bits,
        "heldout_top1": train["val_eval"]["top1_rate"],
        "heldout_top5": train["val_eval"]["top5_rate"],
        "heldout_mrr": train["val_eval"]["mrr"],
        "mean_lsh_candidates": latency["mean_lsh_candidates"],
        "lsh_query_ns": latency["lsh_query_ns"],
        "pipeline_ns": latency["pipeline_ns"],
        "warmed_tok_per_sec": tok_per_sec,
        "updates_per_sec": train["updates_per_sec"],
        "fuzzy_cells": train["used_cells"],
        "capacity_cells": train["capacity_cells"],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        temp = Path(tmp)
        for tables, key_bits in CONFIGS:
            row = measure(tables, key_bits, temp)
            rows.append(row)
            print(
                f"[geometry] t={tables} k={key_bits} "
                f"top1={row['heldout_top1']:.4f} top5={row['heldout_top5']:.4f} "
                f"cand={row['mean_lsh_candidates']:.2f} "
                f"pipeline_ns={row['pipeline_ns']:.1f} "
                f"warm_tok_s={row['warmed_tok_per_sec']:.0f}",
                flush=True,
            )
    RESULT.write_text(json.dumps({"configs": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"[geometry] out={RESULT}")


if __name__ == "__main__":
    main()
