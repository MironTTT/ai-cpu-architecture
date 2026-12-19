"""Probe representation choices for fuzzy/VSA BARE on a pair file.

Reads data/bare_k8 style pair files (window tokens + target), builds the
candidate hypervector representations in numpy, and reports held-out top-1 and
top-5 for exhaustive nearest-context retrieval. This is an analysis tool used to
choose the C++ defaults; it is not part of the engine runtime.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BITS = 1024
STRIDE = 389


def load_vocab(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    n = int(lines[0])
    return lines[1:1 + n]


def load_pairs(path: Path):
    with path.open(encoding="utf-8") as handle:
        header = handle.readline().split()
        window, count = int(header[0]), int(header[1])
        rows = np.zeros((count, window + 1), dtype=np.int64)
        for i, line in enumerate(handle):
            rows[i] = [int(x) for x in line.split()]
    return rows[:, :window], rows[:, window]


def random_word_vectors(vocab_size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=(vocab_size, BITS), dtype=np.uint8)


def char_word_vectors(vocab: list[str], seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ngrams: dict[str, np.ndarray] = {}
    out = np.zeros((len(vocab), BITS), dtype=np.uint8)
    for wid, word in enumerate(vocab):
        padded = "<" + word + ">"
        grams = [padded[i:i + n] for i in range(max(1, len(padded) - n + 1))]
        acc = np.zeros(BITS, dtype=np.int32)
        for g in grams:
            vec = ngrams.get(g)
            if vec is None:
                vec = rng.integers(0, 2, size=BITS, dtype=np.uint8)
                ngrams[g] = vec
            acc += vec
        out[wid] = (acc * 2 > len(grams)).astype(np.uint8)
    return out


def rotate_bits(bits: np.ndarray, shift: int) -> np.ndarray:
    if shift == 0:
        return bits
    return np.roll(bits, shift, axis=-1)


def build_contexts(tokens: np.ndarray, word_vecs: np.ndarray, k: int,
                   weights: list[float] | None, xor_mode: bool) -> np.ndarray:
    n = tokens.shape[0]
    if xor_mode:
        acc = np.zeros((n, BITS), dtype=np.uint8)
        for pos in range(k):
            idx = tokens.shape[1] - k + pos
            rotated = rotate_bits(word_vecs[tokens[:, idx]], (pos * STRIDE) % BITS)
            acc ^= rotated
        return acc
    if weights is None:
        weights = [1.0] * k
    total = float(sum(weights))
    acc = np.zeros((n, BITS), dtype=np.float32)
    for pos in range(k):
        idx = tokens.shape[1] - k + pos
        rotated = rotate_bits(word_vecs[tokens[:, idx]], (pos * STRIDE) % BITS)
        acc += rotated * np.float32(weights[pos])
    return (acc * 2 > total).astype(np.uint8)


def aggregate(rows: np.ndarray, targets: np.ndarray):
    buckets: dict[bytes, list[tuple[int, int]]] = {}
    counts: dict[bytes, collections.Counter[int]] = {}
    for i in range(rows.shape[0]):
        key = rows[i].tobytes()
        if key not in counts:
            counts[key] = collections.Counter()
        counts[key][int(targets[i])] += 1
    keys = list(counts.keys())
    arrays = np.frombuffer(b"".join(keys), dtype=np.uint8).reshape(len(keys), BITS)
    lists = [list(counts[k].items()) for k in keys]
    return arrays, lists


def nearest_distances(qbits: np.ndarray, train_bits: np.ndarray,
                      topn: int) -> tuple[np.ndarray, np.ndarray]:
    qsign = qbits.astype(np.float32) * 2.0 - 1.0
    tsign = train_bits.astype(np.float32) * 2.0 - 1.0
    sim = qsign @ tsign.T
    dist = (BITS - sim) * 0.5
    idx = np.argpartition(dist, min(topn, dist.shape[1] - 1), axis=1)[:, :topn]
    rows = np.arange(dist.shape[0])[:, None]
    d = dist[rows, idx]
    order = np.argsort(d, axis=1)
    return np.take_along_axis(idx, order, axis=1), np.take_along_axis(d, order, axis=1)


def evaluate_cached(val_targets: np.ndarray, neighbor_idx: np.ndarray,
                    neighbor_dist: np.ndarray, train_lists, beta: float,
                    unigram: np.ndarray, prior: float) -> dict:
    n = len(val_targets)
    top1 = top5 = 0
    mrr = 0.0
    prior_vec = np.log(unigram + 1.0) * prior
    nvocab = len(unigram)
    for i in range(n):
        scores = prior_vec.copy() if prior > 0 else np.zeros(nvocab, dtype=np.float64)
        for j, d in zip(neighbor_idx[i], neighbor_dist[i]):
            w = float(np.exp(-beta * float(d)))
            for target, count in train_lists[int(j)]:
                scores[target] += w * count
        ranked = np.argsort(-scores, kind="stable")[:5]
        target = int(val_targets[i])
        rank = next((r for r, tok in enumerate(ranked) if int(tok) == target), 99)
        if rank == 0:
            top1 += 1
        if rank < 5:
            top5 += 1
        mrr += 1.0 / (rank + 1)
    return {"top1": top1 / n, "top5": top5 / n, "mrr": mrr / n}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "bare_k8"))
    parser.add_argument("--vsa-window", default="2,4,5,8")
    parser.add_argument("--codebook", default="word,char")
    parser.add_argument("--char-n", type=int, default=3)
    parser.add_argument("--weights", default="uniform")
    parser.add_argument("--xor", action="store_true")
    parser.add_argument("--beta", default="0.005,0.01,0.02,0.04")
    parser.add_argument("--topn", type=int, default=16)
    parser.add_argument("--prior", default="0")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    data = Path(args.data)
    vocab = load_vocab(data / "vocab.txt")
    train_ctx, train_tgt = load_pairs(data / "train.txt")
    val_ctx, val_tgt = load_pairs(data / "val.txt")
    if args.limit:
        val_ctx, val_tgt = val_ctx[: args.limit], val_tgt[: args.limit]
    unigram = np.bincount(train_tgt, minlength=len(vocab)).astype(np.float64)
    results = []
    for cb in args.codebook.split(","):
        if cb == "word":
            word_vecs = random_word_vectors(len(vocab), 42)
        else:
            word_vecs = char_word_vectors(vocab, 42, args.char_n)
        for ktext in args.vsa_window.split(","):
            k = int(ktext)
            if args.weights == "uniform":
                weights = [1.0] * k
            else:
                weights = [float(x) for x in args.weights.split(",")][-k:]
            train_ctx_bits = build_contexts(train_ctx, word_vecs, k, weights, args.xor)
            val_ctx_bits = build_contexts(val_ctx, word_vecs, k, weights, args.xor)
            train_bits, train_lists = aggregate(train_ctx_bits, train_tgt)
            neighbor_idx, neighbor_dist = nearest_distances(val_ctx_bits, train_bits,
                                                            args.topn)
            for beta in [float(x) for x in args.beta.split(",")]:
                for prior in [float(x) for x in args.prior.split(",")]:
                    metrics = evaluate_cached(val_tgt, neighbor_idx, neighbor_dist,
                                              train_lists, beta, unigram, prior)
                    row = {"codebook": cb, "k": k, "weights": args.weights,
                           "xor": args.xor, "beta": beta, "prior": prior, **metrics}
                    results.append(row)
                    print(f"[probe] codebook={cb} k={k} w={args.weights} xor={args.xor} "
                          f"beta={beta} prior={prior} top1={metrics['top1']:.4f} "
                          f"top5={metrics['top5']:.4f} mrr={metrics['mrr']:.4f}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
