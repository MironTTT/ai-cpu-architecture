"""Write an independently sampled validation pair file with the fixed vocabulary.

The story split, vocabulary and training pairs are identical to
bare_prepare.py; only the validation row sample uses a different shuffle seed.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "python"))

from diffgraph.graphgpt import Vocabulary, load_corpus  # noqa: E402
from bare_prepare import build_pairs, write_pairs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--pairs", type=int, default=5000)
    parser.add_argument("--out", default=str(ROOT / "data" / "bare_k8" / "val_seed123.txt"))
    args = parser.parse_args()

    stories = load_corpus()
    rng = random.Random(42)
    rng.shuffle(stories)
    split = int(len(stories) * 0.9)
    train_stories, val_stories = stories[:split], stories[split:]
    vocab = Vocabulary.build(train_stories, max_words=4096, min_count=3)
    rows = build_pairs(val_stories, vocab, args.window)
    sample_rng = random.Random(args.seed)
    sample_rng.shuffle(rows)
    rows = rows[: args.pairs]
    out = Path(args.out)
    write_pairs(out, args.window, rows)

    train_counts = collections.Counter()
    with (out.parent / "train.txt").open(encoding="utf-8") as handle:
        window, count = (int(x) for x in handle.readline().split())
        for _ in range(count):
            values = [int(x) for x in handle.readline().split()]
            train_counts[values[window]] += 1
    ranked = [token for token, _ in sorted(train_counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    top1 = sum(1 for _, target in rows if target == ranked[0]) / len(rows)
    top5 = sum(1 for _, target in rows if target in set(ranked[:5])) / len(rows)
    meta = {"out": str(out), "seed": args.seed, "pairs": len(rows),
            "unigram_top1": round(top1, 6), "unigram_top5": round(top5, 6)}
    (out.with_suffix(".json")).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[independent-val] pairs={len(rows)} unigram_top1={top1:.4f} unigram_top5={top5:.4f} out={out}")


if __name__ == "__main__":
    main()
