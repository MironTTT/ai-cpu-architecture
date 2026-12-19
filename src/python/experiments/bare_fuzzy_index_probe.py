"""Measure context-retrieval options for fuzzy BARE.

Compares exhaustive nearest-context retrieval against LSH and positional token
posting candidate sets. Reports candidate count, recall of the exhaustive
top-16, and final top-1/top-5 after Hamming ranking.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bare_fuzzy_probe import (BITS, aggregate, build_contexts, char_word_vectors,
                              evaluate_cached, load_pairs, load_vocab,
                              nearest_distances, random_word_vectors)

ROOT = Path(__file__).resolve().parents[3]


def lsh_keys(bits: np.ndarray, positions: np.ndarray) -> np.ndarray:
    # bits: (N, 1024) uint8; positions: (T, keybits) -> (N, T) int keys
    selected = bits[:, positions]
    weights = (1 << np.arange(positions.shape[1], dtype=np.int64))
    return (selected.astype(np.int64) * weights).sum(axis=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "bare_k8"))
    parser.add_argument("--codebook", default="word")
    parser.add_argument("--weights", default="1,1,1,1,1,1,2,4")
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--prior", type=float, default=0.01)
    parser.add_argument("--topn", type=int, default=32)
    parser.add_argument("--keybits", default="8,10,12")
    parser.add_argument("--tables", default="16,32,64")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    data = Path(args.data)
    vocab = load_vocab(data / "vocab.txt")
    train_ctx, train_tgt = load_pairs(data / "train.txt")
    val_ctx, val_tgt = load_pairs(data / "val.txt")
    k = len(args.weights.split(","))
    weights = [float(x) for x in args.weights.split(",")]
    if args.limit:
        val_ctx, val_tgt = val_ctx[:args.limit], val_tgt[:args.limit]
    word_vecs = (random_word_vectors(len(vocab), 42) if args.codebook == "word"
                 else char_word_vectors(vocab, 42, 3))
    unigram = np.bincount(train_tgt, minlength=len(vocab)).astype(np.float64)
    train_bits_all = build_contexts(train_ctx, word_vecs, k, weights, False)
    val_bits = build_contexts(val_ctx, word_vecs, k, weights, False)
    train_bits, train_lists = aggregate(train_bits_all, train_tgt)
    first_row: dict[bytes, int] = {}
    for i in range(train_bits_all.shape[0]):
        first_row.setdefault(train_bits_all[i].tobytes(), i)
    train_tokens = train_ctx[[first_row[train_bits[i].tobytes()]
                              for i in range(train_bits.shape[0])], -k:]
    val_tokens = val_ctx[:, -k:]

    full_idx, full_dist = nearest_distances(val_bits, train_bits, args.topn)
    metrics = evaluate_cached(val_tgt, full_idx, full_dist, train_lists,
                              args.beta, unigram, args.prior)
    print(f"[index-probe] exhaustive top1={metrics['top1']:.4f} top5={metrics['top5']:.4f}")
    exact_top = full_idx[:, :16]
    results = [{"method": "exhaustive", "candidates": int(train_bits.shape[0]),
                **metrics}]

    # Positional token postings.
    for npos in [1, 2, 3, k]:
        positions = list(range(k - npos, k))
        postings: dict[tuple[int, int], list[int]] = {}
        for cid in range(train_bits.shape[0]):
            for pos in positions:
                key = (pos, int(train_tokens[cid, pos]))
                postings.setdefault(key, []).append(cid)
        cand_idx = np.zeros((val_bits.shape[0], args.topn), dtype=np.int64)
        cand_dist = np.zeros((val_bits.shape[0], args.topn), dtype=np.float32)
        cand_sizes = []
        recalls = []
        for i in range(val_bits.shape[0]):
            cand = set()
            for pos in positions:
                cand.update(postings.get((pos, int(val_tokens[i, pos])), ()))
            cand_sizes.append(len(cand))
            if not cand:
                cand = set(range(train_bits.shape[0]))
            ids = np.fromiter(cand, dtype=np.int64)
            # Recompute distance only for candidates.
            d = (train_bits[ids].astype(np.float32) * 2 - 1) @ (val_bits[i].astype(np.float32) * 2 - 1)
            d = (BITS - d) * 0.5
            take = min(args.topn, len(ids))
            sel = np.argpartition(d, take - 1)[:take]
            sel = sel[np.argsort(d[sel])]
            cand_idx[i, :take] = ids[sel]
            cand_dist[i, :take] = d[sel]
            recalls.append(len(set(ids[sel]) & set(exact_top[i])) / len(exact_top[i]))
        m = evaluate_cached(val_tgt, cand_idx, cand_dist, train_lists,
                            args.beta, unigram, args.prior)
        row = {"method": f"postings_last{npos}", "candidates": float(np.mean(cand_sizes)),
               "top16_recall": float(np.mean(recalls)), **m}
        results.append(row)
        print(f"[index-probe] method={row['method']} cand={row['candidates']:.1f} "
              f"recall16={row['top16_recall']:.3f} top1={m['top1']:.4f} "
              f"top5={m['top5']:.4f}")

    # LSH over context keys.
    rng = np.random.default_rng(7)
    for keybits in [int(x) for x in args.keybits.split(",")]:
        for tables in [int(x) for x in args.tables.split(",")]:
            positions = np.stack([rng.choice(BITS, size=keybits, replace=False)
                                  for _ in range(tables)])
            tkeys = lsh_keys(train_bits, positions)  # (U, T)
            vkeys = lsh_keys(val_bits, positions)
            heads = []
            for t in range(tables):
                buckets: dict[int, list[int]] = {}
                for cid, key in enumerate(tkeys[:, t]):
                    buckets.setdefault(int(key), []).append(cid)
                heads.append(buckets)
            cand_idx = np.zeros((val_bits.shape[0], args.topn), dtype=np.int64)
            cand_dist = np.zeros((val_bits.shape[0], args.topn), dtype=np.float32)
            cand_sizes = []
            recalls = []
            for i in range(val_bits.shape[0]):
                cand = set()
                for t in range(tables):
                    cand.update(heads[t].get(int(vkeys[i, t]), ()))
                cand_sizes.append(len(cand))
                if not cand:
                    cand = set(range(train_bits.shape[0]))
                ids = np.fromiter(cand, dtype=np.int64)
                d = (train_bits[ids].astype(np.float32) * 2 - 1) @ (
                    val_bits[i].astype(np.float32) * 2 - 1)
                d = (BITS - d) * 0.5
                take = min(args.topn, len(ids))
                sel = np.argpartition(d, take - 1)[:take]
                sel = sel[np.argsort(d[sel])]
                cand_idx[i, :take] = ids[sel]
                cand_dist[i, :take] = d[sel]
                recalls.append(len(set(ids[sel]) & set(exact_top[i])) / len(exact_top[i]))
            m = evaluate_cached(val_tgt, cand_idx, cand_dist, train_lists,
                                args.beta, unigram, args.prior)
            row = {"method": f"lsh_t{tables}_b{keybits}",
                   "candidates": float(np.mean(cand_sizes)),
                   "top16_recall": float(np.mean(recalls)), **m}
            results.append(row)
            print(f"[index-probe] method={row['method']} cand={row['candidates']:.1f} "
                  f"recall16={row['top16_recall']:.3f} top1={m['top1']:.4f} "
                  f"top5={m['top5']:.4f}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
