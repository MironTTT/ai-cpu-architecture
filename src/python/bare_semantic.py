"""Build PMI + truncated-SVD word embeddings and a BARE hypervector codebook.

The input is the BlendedSkillTalk training dialogue corpus (real train pairs,
without the synthetic rows and without held-out validation pairs).  The
embeddings are trained without backpropagation:

1. symmetric co-occurrence counts inside a sliding window;
2. positive PMI with context-distribution smoothing (alpha = 0.75);
3. randomized truncated SVD on the sparse PPMI matrix (numpy only);
4. random-hyperplane (SimHash) binarization of the 256/512-dimensional rows.

The 1024-bit codebook is read by the C++ BARE engine with
``--codebook semantic --embeddings FILE``.  The continuous embeddings remain in
``semantic-<dim>.npy`` for inspection and nearest-neighbour checks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from diffgraph.graphgpt import tokenize  # noqa: E402

PAD, BOS, UNK, EOS, USER, BOT = 0, 1, 2, 3, 4, 5
HV_MAGIC = b"BAREHV01"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_sequences(pairs: list[dict], index: dict[str, int]) -> list[np.ndarray]:
    seqs = []
    for row in pairs:
        user = [index.get(t, UNK) for t in tokenize(row["user"])]
        bot = [index.get(t, UNK) for t in tokenize(row["bot"])]
        seqs.append(np.asarray([BOS, USER] + user + [BOT] + bot + [EOS], dtype=np.int32))
    return seqs


def cooccurrence(seqs: list[np.ndarray], vocab: int, window: int) -> tuple[np.ndarray, ...]:
    parts: list[np.ndarray] = []
    for d in range(1, window + 1):
        left = []
        right = []
        for seq in seqs:
            if seq.size > d:
                left.append(seq[:-d])
                right.append(seq[d:])
        if not left:
            continue
        a = np.concatenate(left).astype(np.int64)
        b = np.concatenate(right).astype(np.int64)
        parts.append(a * vocab + b)
        parts.append(b * vocab + a)
    keys = np.concatenate(parts)
    uniq, counts = np.unique(keys, return_counts=True)
    rows = (uniq // vocab).astype(np.int32)
    cols = (uniq % vocab).astype(np.int32)
    return rows, cols, counts.astype(np.float32)


def csr_from_sorted(rows: np.ndarray, cols: np.ndarray, vals: np.ndarray,
                    n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    row_nnz = np.bincount(rows, minlength=n)
    indptr = np.empty(n + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(row_nnz, out=indptr[1:])
    return indptr, cols.astype(np.int32), vals.astype(np.float32)


def csr_matmul_dense(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray,
                     n: int, x: np.ndarray) -> np.ndarray:
    out = np.empty((n, x.shape[1]), dtype=np.float32)
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        if e > s:
            out[i] = data[s:e] @ x[indices[s:e]]
        else:
            out[i] = 0.0
    return out


def transpose_csr(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray,
                  n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    order = np.argsort(indices.astype(np.int64), kind="stable")
    rows_t = indices[order].astype(np.int32)
    cols_t = rows[order].astype(np.int32)
    vals_t = data[order]
    # Stable sort by the new row keeps columns ordered inside a row only if the
    # original rows were ordered; sort once more with lexsort to be safe.
    order2 = np.lexsort((cols_t, rows_t))
    return csr_from_sorted(rows_t[order2], cols_t[order2], vals_t[order2], n)


def randomized_svd(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray,
                   n: int, rank: int, oversample: int, niter: int, seed: int):
    rng = np.random.default_rng(seed)
    l = min(n, rank + oversample)
    omega = rng.standard_normal((n, l)).astype(np.float32)
    y = csr_matmul_dense(indptr, indices, data, n, omega)
    q, _ = np.linalg.qr(y, mode="reduced")
    indptr_t, indices_t, data_t = transpose_csr(indptr, indices, data, n)
    for _ in range(niter):
        z = csr_matmul_dense(indptr_t, indices_t, data_t, n, q)
        y = csr_matmul_dense(indptr, indices, data, n, z)
        q, _ = np.linalg.qr(y, mode="reduced")
    # B = Q^T A is l x n; compute A^T Q (n x l) and transpose.
    b = csr_matmul_dense(indptr_t, indices_t, data_t, n, q).T
    ub, s, _ = np.linalg.svd(b, full_matrices=False)
    u = q @ ub
    return u[:, :rank].astype(np.float32), s[:rank].astype(np.float32)


def save_hv(path: Path, bits: np.ndarray, dim: int) -> None:
    if bits.shape[1] != 1024:
        raise ValueError("hypervector width must be 1024")
    packed = np.packbits(bits.astype(np.uint8), axis=1, bitorder="little")
    header = np.array([1, bits.shape[0], 1024, dim], dtype="<u4")
    with path.open("wb") as handle:
        handle.write(HV_MAGIC)
        handle.write(header.tobytes())
        handle.write(packed.tobytes())
    if packed.shape[1] != 128:
        raise ValueError("packed width must be 128 bytes")


def simhash(embeddings: np.ndarray, bits: int, seed: int) -> np.ndarray:
    # Remove the vocabulary-mean component before binarization.  Without it the
    # common direction makes many SimHash bits almost constant, which skews the
    # context LSH buckets and wastes Hamming resolution.
    centered = embeddings.astype(np.float32) - embeddings.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    unit = (centered / norms).astype(np.float32)
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((unit.shape[1], bits)).astype(np.float32)
    out = np.empty((unit.shape[0], bits), dtype=np.uint8)
    step = 2048
    for start in range(0, unit.shape[0], step):
        stop = min(start + step, unit.shape[0])
        out[start:stop] = (unit[start:stop] @ proj > 0.0).astype(np.uint8)
    # Words whose centered row is zero would get the same all-zero hypervector.
    zero_rows = ~np.any(centered, axis=1)
    if np.any(zero_rows):
        rng2 = np.random.default_rng(seed ^ 0x5EED)
        out[zero_rows] = rng2.integers(0, 2, size=(int(zero_rows.sum()), bits),
                                       dtype=np.uint8)
    return out


def similarity_report(embeddings: np.ndarray, bits: np.ndarray, words: list[str],
                      seed: int, samples: int = 4000) -> dict:
    rng = np.random.default_rng(seed)
    n = embeddings.shape[0]
    a = rng.integers(0, n, size=samples)
    b = rng.integers(0, n, size=samples)
    ea = embeddings[a].astype(np.float64)
    eb = embeddings[b].astype(np.float64)
    denom = np.linalg.norm(ea, axis=1) * np.linalg.norm(eb, axis=1)
    denom[denom == 0.0] = 1.0
    cos = (ea * eb).sum(axis=1) / denom
    ham = (bits[a] != bits[b]).sum(axis=1).astype(np.float64)
    corr = float(np.corrcoef(cos, ham)[0, 1]) if samples > 1 else 0.0
    bit_prob = bits.astype(np.float32).mean(axis=0)
    return {
        "pairs": samples,
        "pearson_cosine_vs_hamming": round(corr, 4),
        "mean_cosine": round(float(cos.mean()), 4),
        "mean_hamming": round(float(ham.mean()), 2),
        "bit_prob_mean": round(float(bit_prob.mean()), 4),
        "bit_prob_std": round(float(bit_prob.std()), 4),
    }


def nearest_words(embeddings: np.ndarray, words: list[str], probes: list[str],
                  top: int = 8) -> dict:
    unit = embeddings.astype(np.float32).copy()
    norms = np.linalg.norm(unit, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    unit /= norms
    index = {w: i for i, w in enumerate(words)}
    out: dict[str, list[str]] = {}
    for probe in probes:
        if probe not in index:
            continue
        i = index[probe]
        sims = unit @ unit[i]
        sims[i] = -2.0
        order = np.argsort(-sims)[:top]
        out[probe] = [f"{words[j]} ({sims[j]:.3f})" for j in order]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "bare_dialog"))
    parser.add_argument("--vocab", default="")
    parser.add_argument("--pairs",
                        default=str(ROOT / "data" / "dialog" / "pairs_train.jsonl"))
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--rank", type=int, default=512)
    parser.add_argument("--dims", default="256,512")
    parser.add_argument("--alpha", type=float, default=0.75)
    parser.add_argument("--oversample", type=int, default=32)
    parser.add_argument("--power-iters", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--real-only", action="store_true", default=True)
    args = parser.parse_args()

    data = Path(args.data)
    vocab_path = Path(args.vocab) if args.vocab else data / "vocab.txt"
    lines = vocab_path.read_text(encoding="utf-8").splitlines()
    n = int(lines[0])
    words = lines[1:1 + n]
    index = {w: i for i, w in enumerate(words)}
    pairs = read_jsonl(Path(args.pairs))
    pairs = [r for r in pairs if r.get("source") == "bst"]
    seqs = build_sequences(pairs, index)
    tokens = sum(len(s) for s in seqs)
    print(f"[semantic] corpus=pairs:{len(pairs)} tokens={tokens} vocab={n} window={args.window}")

    t0 = time.time()
    rows, cols, counts = cooccurrence(seqs, n, args.window)
    print(f"[semantic] cooccurrence nnz={counts.size} sec={time.time() - t0:.2f}")

    row_sum = np.bincount(rows, weights=counts, minlength=n).astype(np.float64)
    col_sum = np.bincount(cols, weights=counts, minlength=n).astype(np.float64)
    smoothed_cols = np.power(np.maximum(col_sum, 1e-12), args.alpha)
    total_smooth = float(smoothed_cols.sum())
    pmi = np.log((counts.astype(np.float64) * total_smooth) /
                 (np.maximum(row_sum[rows], 1e-12) * np.maximum(smoothed_cols[cols], 1e-12)))
    keep = pmi > 0.0
    rows_p, cols_p, vals_p = rows[keep], cols[keep], pmi[keep].astype(np.float32)
    # keys were built row-major, so the filtered arrays are still row-sorted.
    indptr, indices, data_vals = csr_from_sorted(rows_p, cols_p, vals_p, n)
    print(f"[semantic] ppmi nnz={vals_p.size} zero_fraction={1.0 - vals_p.size / max(1, counts.size):.3f}")

    rank = min(args.rank, n - 1)
    t0 = time.time()
    u, s = randomized_svd(indptr, indices, data_vals, n, rank, args.oversample,
                          args.power_iters, args.seed)
    normsq = float((data_vals.astype(np.float64) ** 2).sum())
    explained = float((s.astype(np.float64) ** 2).sum() / max(normsq, 1e-30))
    print(f"[semantic] svd rank={rank} sec={time.time() - t0:.2f} "
          f"explained={explained:.4f}")

    embeddings = u * s[None, :]
    np.save(data / f"semantic-{rank}.npy", embeddings)
    dims = sorted({int(x) for x in args.dims.split(",") if x.strip()} | {rank})
    meta = {
        "kind": "bare-semantic-codebook",
        "source": "BlendedSkillTalk real training pairs (no synthetic, no validation)",
        "vocab_size": n,
        "train_pairs": len(pairs),
        "tokens": tokens,
        "window": args.window,
        "pmi": "positive PMI, context-distribution smoothing alpha=" + str(args.alpha),
        "alpha": args.alpha,
        "rank": rank,
        "svd": "randomized truncated SVD, numpy only",
        "oversample": args.oversample,
        "power_iters": args.power_iters,
        "explained_energy": round(explained, 6),
        "singular_top16": [round(float(x), 4) for x in s[:16]],
        "singular_last": round(float(s[-1]), 4),
        "codebooks": {},
        "seed": args.seed,
    }
    for dim in dims:
        if dim > rank:
            continue
        emb_dim = embeddings[:, :dim].astype(np.float32)
        hv_seed = args.seed + dim
        bits = simhash(emb_dim, 1024, hv_seed)
        hv_path = data / f"semantic-{dim}.hv"
        save_hv(hv_path, bits, dim)
        np.save(data / f"semantic-{dim}.npy", emb_dim)
        report = similarity_report(emb_dim, bits, words, args.seed)
        report["neighbors"] = nearest_words(
            emb_dim, words, ["good", "happy", "what", "like", "music", "friend", "yes", "i"])
        report["hv_file"] = str(hv_path.relative_to(ROOT))
        report["hv_bytes"] = hv_path.stat().st_size
        meta["codebooks"][str(dim)] = report
        print(f"[semantic] dim={dim} hv={hv_path.name} "
              f"corr={report['pearson_cosine_vs_hamming']} hamming={report['mean_hamming']}")

    (data / "semantic-meta.json").write_text(json.dumps(meta, indent=2) + "\n",
                                             encoding="utf-8")
    print(f"[semantic] meta={data / 'semantic-meta.json'}")


if __name__ == "__main__":
    main()
