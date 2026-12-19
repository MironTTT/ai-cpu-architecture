"""Prepare the 10k-pair TinyStories task for the BARE prototype.

Rows are next-token pairs: a window of preceding token ids maps to the next
token id. The files are plain integers so the C++ engine needs no JSON parser
for training or evaluation.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from diffgraph.graphgpt import UNK, Vocabulary, load_corpus  # noqa: E402


def build_pairs(stories: list[list[str]], vocab: Vocabulary, window: int) -> list[tuple[tuple[int, ...], int]]:
    rows: list[tuple[tuple[int, ...], int]] = []
    for story in stories:
        ids = [1] + vocab.encode(story) + [3]
        for t in range(window, len(ids)):
            target = ids[t]
            if target == UNK:
                continue
            rows.append((tuple(ids[t - window:t]), target))
    return rows


def write_pairs(path: Path, window: int, rows: list[tuple[tuple[int, ...], int]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{window} {len(rows)}\n")
        for ctx, target in rows:
            handle.write(" ".join(map(str, (*ctx, target))) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "data" / "bare"))
    parser.add_argument("--window", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=10000)
    parser.add_argument("--val-pairs", type=int, default=5000)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--min-count", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stories = load_corpus()
    rng = random.Random(args.seed)
    rng.shuffle(stories)
    split = int(len(stories) * 0.9)
    train_stories, val_stories = stories[:split], stories[split:]
    vocab = Vocabulary.build(train_stories, max_words=args.vocab_size, min_count=args.min_count)

    train_rows = build_pairs(train_stories, vocab, args.window)
    val_rows = build_pairs(val_stories, vocab, args.window)
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    train_rows = train_rows[: args.pairs]
    val_rows = val_rows[: args.val_pairs]

    write_pairs(out / "train.txt", args.window, train_rows)
    write_pairs(out / "val.txt", args.window, val_rows)
    with (out / "vocab.txt").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{len(vocab.words)}\n")
        for word in vocab.words:
            handle.write(word + "\n")

    counts: collections.Counter[tuple[int, ...]] = collections.Counter(c for c, _ in train_rows)
    target_counts: dict[tuple[int, ...], collections.Counter[int]] = collections.defaultdict(collections.Counter)
    for ctx, target in train_rows:
        target_counts[ctx][target] += 1
    seen = sum(1 for ctx, _ in val_rows if ctx in target_counts)
    pair_seen = sum(1 for ctx, target in val_rows
                    if ctx in target_counts and target_counts[ctx][target] > 0)
    unigram = collections.Counter(target for _, target in train_rows)
    unigram_top5_list = unigram.most_common(5)
    unigram_top5 = {token for token, _ in unigram_top5_list}
    unigram_top1 = unigram_top5_list[0][0]
    uni1 = sum(1 for _, target in val_rows if target == unigram_top1)
    uni5 = sum(1 for _, target in val_rows if target in unigram_top5)
    top1 = top5 = tie1 = tie5 = 0
    for ctx, target in val_rows:
        if ctx not in target_counts or target_counts[ctx][target] == 0:
            continue
        counter = target_counts[ctx]
        ranked = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
        target_count = counter[target]
        higher = sum(1 for value in counter.values() if value > target_count)
        if ranked[0][0] == target:
            top1 += 1
        if target in {token for token, _ in ranked[:5]}:
            top5 += 1
        if higher == 0:
            tie1 += 1
        if higher < 5:
            tie5 += 1
    meta = {
        "source": "data/graphgpt/corpus.txt",
        "source_note": "English TinyStories; 90/10 split by story after a fixed shuffle",
        "seed": args.seed,
        "window": args.window,
        "vocab_size": len(vocab.words),
        "train_stories": len(train_stories),
        "val_stories": len(val_stories),
        "tokens_train": sum(len(s) for s in train_stories),
        "tokens_val": sum(len(s) for s in val_stories),
        "pairs_requested": args.pairs,
        "pairs_train": len(train_rows),
        "pairs_val": len(val_rows),
        "unique_contexts_train": len(counts),
        "unique_associations_train": sum(len(v) for v in target_counts.values()),
        "val_seen_context_fraction": round(seen / max(1, len(val_rows)), 6),
        "val_pair_recall": round(pair_seen / max(1, len(val_rows)), 6),
        "val_top1_strict_id_order": round(top1 / max(1, len(val_rows)), 6),
        "val_top5_strict_id_order": round(top5 / max(1, len(val_rows)), 6),
        "val_top1_on_seen": round(top1 / max(1, seen), 6),
        "val_top5_on_seen": round(top5 / max(1, seen), 6),
        "val_top1_tie_aware": round(tie1 / max(1, len(val_rows)), 6),
        "val_top5_tie_aware": round(tie5 / max(1, len(val_rows)), 6),
        "val_unigram_top1": round(uni1 / max(1, len(val_rows)), 6),
        "val_unigram_top5": round(uni5 / max(1, len(val_rows)), 6),
        "note": "strict top-k breaks equal counts by lower token id; tie-aware counts every tied target inside k",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[prepare] pairs={len(train_rows)} val={len(val_rows)} vocab={len(vocab.words)} "
          f"unique_ctx={len(counts)} unique_assoc={meta['unique_associations_train']} "
          f"val_seen={meta['val_seen_context_fraction']} "
          f"val_top1_strict={meta['val_top1_strict_id_order']} "
          f"val_top5_tie={meta['val_top5_tie_aware']}")


if __name__ == "__main__":
    main()
