"""Run the fuzzy/VSA BARE suite and write results/bare_fuzzy/summary.json.

The suite prepares an 8-token-window TinyStories split, trains the exact bigram
baseline and the fuzzy variants, evaluates held-out top-1/top-5, measures
codebook LSH noise recall, generation throughput and query component latency.
"""

from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXE = ROOT / "src" / "bare" / "bare.exe"
PREPARE = ROOT / "src" / "python" / "bare_prepare.py"
DATA = ROOT / "data" / "bare_k8"
OUT = ROOT / "results" / "bare_fuzzy"


def run(args: list[str]) -> str:
    print(f"[bare-fuzzy] cmd={' '.join(args[:4])}")
    result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True)
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip())
    if result.returncode != 0:
        raise SystemExit(result.returncode)
    return result.stdout


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_pairs(path: Path):
    with path.open(encoding="utf-8") as handle:
        window, count = (int(x) for x in handle.readline().split())
        contexts = []
        targets = []
        for _ in range(count):
            values = [int(x) for x in handle.readline().split()]
            contexts.append(values[:window])
            targets.append(values[window])
    return contexts, targets


def unigram_baseline() -> dict:
    _, train_targets = load_pairs(DATA / "train.txt")
    _, val_targets = load_pairs(DATA / "val.txt")
    counts = collections.Counter(train_targets)
    ranked = [token for token, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    top1 = sum(1 for target in val_targets if target == ranked[0]) / len(val_targets)
    top5 = sum(1 for target in val_targets if target in set(ranked[:5])) / len(val_targets)
    rank = {token: i + 1 for i, token in enumerate(ranked)}
    mrr = sum(1.0 / rank.get(target, len(ranked) + 1) for target in val_targets) / len(val_targets)
    return {"top1": round(top1, 6), "top5": round(top5, 6), "mrr": round(mrr, 6),
            "train_pairs": len(train_targets), "val_pairs": len(val_targets)}


def default_weights(k: int) -> str:
    weights = [1] * k
    if k >= 2:
        weights[-2] = 2
        weights[-1] = 4
    return ",".join(str(w) for w in weights)


def train_config(name: str, *, context_mode: str, context_window: int,
                 codebook: str, lsh_tables: int = 16, lsh_key_bits: int = 15,
                 neighbors: int = 1, memory: str = "fuzzy") -> Path:
    model = OUT / f"model-{name}.bare"
    json_path = OUT / f"train-{name}.json"
    args = [
        str(EXE), "train",
        "--vocab", str(DATA / "vocab.txt"),
        "--pairs", str(DATA / "train.txt"),
        "--val", str(DATA / "val.txt"),
        "--model", str(model),
        "--json", str(json_path),
        "--window", "8",
        "--table-mb", "4",
        "--shards", "64",
        "--seed", "42",
        "--decode-limit", "0",
        "--context-mode", context_mode,
        "--context-window", str(context_window),
        "--weights", default_weights(context_window),
        "--codebook", codebook,
        "--char-n", "3",
        "--memory", memory,
        "--lsh-tables", str(lsh_tables),
        "--lsh-key-bits", str(lsh_key_bits),
        "--neighbors", str(neighbors),
        "--radius", "384",
        "--top-m", "32",
        "--beta", "0.02",
        "--prior", "0.01",
        "--prior-top", "16",
        "--max-dist", "512",
        "--codebook-tables", "32",
        "--codebook-key-bits", "12",
    ]
    run(args)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    if not EXE.exists():
        raise SystemExit(f"missing {EXE}; build with src/bare/build.ps1 first")
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.skip_prepare:
        run([sys.executable, str(PREPARE), "--window", "8", "--out", str(DATA),
             "--pairs", "10000", "--val-pairs", "5000", "--vocab-size", "4096",
             "--min-count", "3", "--seed", "42"])

    configs = {
        "k8-word": dict(context_mode="bundle", context_window=8, codebook="word"),
        "k6-word": dict(context_mode="bundle", context_window=6, codebook="word"),
        "k4-word": dict(context_mode="bundle", context_window=4, codebook="word"),
        "k8-char": dict(context_mode="bundle", context_window=8, codebook="char"),
        "k8-xor": dict(context_mode="xor", context_window=8, codebook="word"),
        "k8-word-t8": dict(context_mode="bundle", context_window=8, codebook="word",
                           lsh_tables=8, lsh_key_bits=13),
        "k8-word-t32": dict(context_mode="bundle", context_window=8, codebook="word",
                            lsh_tables=32, lsh_key_bits=13),
        "k8-word-n1": dict(context_mode="bundle", context_window=8, codebook="word",
                           neighbors=1),
        "k8-word-n8": dict(context_mode="bundle", context_window=8, codebook="word",
                           neighbors=8),
        "bigram-exact": dict(context_mode="exact", context_window=2, codebook="word",
                             memory="exact"),
    }
    if not args.skip_train:
        for name, cfg in configs.items():
            train_config(name, **cfg)

    summary: dict = {
        "task": {
            "data": str(DATA.relative_to(ROOT)),
            "window": 8,
            "vocab_size": 3624,
            "train_pairs": 10000,
            "val_pairs": 5000,
            "note": "TinyStories 90/10 story split, fixed seed 42; contexts are the last K tokens of an 8-token window",
        },
        "unigram": unigram_baseline(),
        "reference": {
            "recurrent_stage9_top1": 0.2944,
            "note": "Graph-GPT stage 9 two-word TinyStories task from docs/graph_gpt.md; different split and window",
        },
        "configs": {},
    }
    for name in configs:
        train = load_json(OUT / f"train-{name}.json")
        holdout = train["val_eval"]
        summary["configs"][name] = {
            "context_mode": train["context_mode"],
            "codebook": train["codebook"],
            "context_window": train["context_window"],
            "context_weights": train["context_weights"],
            "memory": train["memory"],
            "lsh_tables": train["lsh_tables"],
            "neighbors": train["neighbors"],
            "updates_per_sec": train["updates_per_sec"],
            "train_seconds": train["train_seconds"],
            "fuzzy_cells": train["used_cells"],
            "fuzzy_inserted": train["fuzzy_inserted"],
            "fuzzy_reinforced": train["fuzzy_reinforced"],
            "fuzzy_exact_hits": train["fuzzy_exact_hits"],
            "heldout_top1": holdout["top1_rate"],
            "heldout_top5": holdout["top5_rate"],
            "heldout_mrr": holdout["mrr"],
            "heldout_decode_recall": holdout["decode_recall"],
        }

    primary = OUT / "model-k8-word.bare"
    noise = {}
    for label, extra in {"codebook32x12": [], "codebook64x10": ["--tables", "64", "--key-bits", "10"]}.items():
        out = OUT / f"codebook-word-{label}.json"
        run([str(EXE), "codebook", "--model", str(primary), "--queries", "512",
             "--out", str(out), *extra])
        noise[f"word-{label}"] = load_json(out)
    char_model = OUT / "model-k8-char.bare"
    for label, extra in {"codebook32x12": [], "codebook64x10": ["--tables", "64", "--key-bits", "10"]}.items():
        out = OUT / f"codebook-char-{label}.json"
        run([str(EXE), "codebook", "--model", str(char_model), "--queries", "512",
             "--out", str(out), *extra])
        noise[f"char-{label}"] = load_json(out)
    summary["codebook_noise"] = noise

    generation = {}
    for name, prompt, tokens, temperature, top_k, extra in [
        ("generate", "once upon a time", 40, 0.8, 5, []),
        ("generate-chain", "in and", 30, 0.0, 1, ["--ignore-eos"]),
    ]:
        out = OUT / f"{name}.json"
        run([str(EXE), "generate", "--model", str(primary), "--prompt", prompt,
             "--tokens", str(tokens), "--temperature", str(temperature),
             "--top-k", str(top_k), "--seed", "42", "--json", str(out), *extra])
        generation[name] = load_json(out)
    for name, extra in [("bench-gen", []), ("bench-gen-noverify", ["--no-verify"])]:
        out = OUT / f"{name}.json"
        run([str(EXE), "bench-gen", "--model", str(primary),
             "--prompt", "once upon a time", "--tokens", "500", "--repeats", "5",
             "--temperature", "0.8", "--top-k", "5", "--json", str(out), *extra])
        generation[name] = load_json(out)
    summary["generation"] = generation

    variant_speed = {}
    for name in ("k8-word-t8", "k8-word", "k8-word-t32", "k8-char"):
        model = OUT / f"model-{name}.bare"
        out = OUT / f"bench-gen-{name}.json"
        run([str(EXE), "bench-gen", "--model", str(model),
             "--prompt", "once upon a time", "--tokens", "500", "--repeats", "5",
             "--temperature", "0.8", "--top-k", "5", "--json", str(out)])
        variant_speed[name] = load_json(out)
    summary["generation_variants"] = variant_speed

    latency_out = OUT / "latency.json"
    run([str(EXE), "fuzzy-latency", "--model", str(primary),
         "--pairs", str(DATA / "val.txt"), "--queries", "1000", "--repeats", "7",
         "--out", str(latency_out)])
    summary["latency"] = load_json(latency_out)

    legacy_model = ROOT / "results" / "bare" / "model.bare"
    legacy_val = ROOT / "data" / "bare" / "val.txt"
    if legacy_model.exists() and legacy_val.exists():
        out = OUT / "eval-legacy-bigram.json"
        run([str(EXE), "eval", "--model", str(legacy_model), "--pairs", str(legacy_val),
             "--json", str(out), "--decode-limit", "0"])
        summary["legacy_bigram_2token"] = load_json(out)["metrics"]

    independent_script = ROOT / "src" / "python" / "experiments" / "bare_independent_val.py"
    run([sys.executable, str(independent_script)])
    independent_val = DATA / "val_seed123.txt"
    independent = {"unigram": load_json(independent_val.with_suffix(".json"))}
    for label, model in (("fuzzy", primary), ("bigram", OUT / "model-bigram-exact.bare")):
        out = OUT / f"eval-independent-{label}.json"
        run([str(EXE), "eval", "--model", str(model), "--pairs", str(independent_val),
             "--json", str(out), "--decode-limit", "0"])
        independent[label] = load_json(out)["metrics"]
    summary["independent_val"] = independent

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[bare-fuzzy] summary={OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
