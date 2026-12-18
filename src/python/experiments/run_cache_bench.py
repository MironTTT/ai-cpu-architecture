"""Run the cache-residency benchmark repeatedly and aggregate per-run medians.

Each invocation of cachebench generates 500 tokens for one variant. The runner
interleaves variants so slow drift in CPU clocks affects all of them, and keeps
the raw JSON files under results/cachebench/raw/<tag>/.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS = PROJECT_ROOT / "results" / "cachebench"
VARIANTS = ["f32", "f32t", "i8", "i8t"]


def run_one(exe: Path, variant: str, out: Path, tokens: int, warmup: int,
            thrash_mb: int, core: int) -> dict:
    cmd = [
        str(exe), "--variant", variant,
        "--tokens", str(tokens),
        "--warmup", str(warmup),
        "--thrash-mb", str(thrash_mb),
        "--core", str(core),
        "--out", str(out),
    ]
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed: {proc.stderr}")
    return json.loads(out.read_text(encoding="utf-8"))


def summarize(runs: list[dict]) -> dict:
    def med(key: str) -> float:
        return statistics.median(r[key] for r in runs)

    def spread(key: str) -> tuple[float, float]:
        vals = [r[key] for r in runs]
        return min(vals), max(vals)

    all_tokens = [v for r in runs for v in r["per_token_ms"]]
    total_per_token = [
        t + (e if r["per_token_evict_ms"] else 0.0)
        for r in runs
        for t, e in zip(
            r["per_token_ms"],
            r["per_token_evict_ms"] if r["per_token_evict_ms"] else [0.0] * len(r["per_token_ms"]),
        )
    ]
    median_total = statistics.median(total_per_token)
    out = {
        "variant": runs[0]["variant"],
        "runs": len(runs),
        "tokens_per_run": runs[0]["tokens"],
        "weight_bytes": runs[0]["weight_bytes"],
        "working_bytes": runs[0]["working_bytes"],
        "median_ms": med("median_ms"),
        "median_of_all_tokens_ms": statistics.median(all_tokens),
        "min_run_median_ms": spread("median_ms")[0],
        "max_run_median_ms": spread("median_ms")[1],
        "median_graph_ms": med("median_graph_ms"),
        "median_search_ms": med("median_search_ms"),
        "median_evict_ms": med("median_evict_ms"),
        "tokens_per_sec": 1000.0 / med("median_ms"),
        "total_ms": median_total,
        "total_of_run_totals_ms": med("total_ms"),
        "total_tokens_per_sec": 1000.0 / median_total if median_total else 0.0,
        "run_medians_ms": [r["median_ms"] for r in runs],
        "run_evict_ms": [r["median_evict_ms"] for r in runs],
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="avx2")
    ap.add_argument("--binary", default="cachebench_avx2.exe")
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--tokens", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=32)
    ap.add_argument("--thrash-mb", type=int, default=50)
    ap.add_argument("--core", type=int, default=4)
    args = ap.parse_args()

    exe = PROJECT_ROOT / "src" / "cpp" / args.binary
    if not exe.exists():
        raise SystemExit(f"binary not found: {exe}")
    raw_dir = RESULTS / "raw" / args.tag
    raw_dir.mkdir(parents=True, exist_ok=True)

    for variant in VARIANTS:
        dry = raw_dir / f"{variant}-warmup.json"
        run_one(exe, variant, dry, 200, args.warmup, args.thrash_mb, args.core)
        dry.unlink(missing_ok=True)

    per_variant: dict[str, list[dict]] = {v: [] for v in VARIANTS}
    for rep in range(1, args.repeats + 1):
        for variant in VARIANTS:
            out = raw_dir / f"{variant}-run{rep}.json"
            per_variant[variant].append(
                run_one(exe, variant, out, args.tokens, args.warmup,
                        args.thrash_mb, args.core))

    summary = {v: summarize(runs) for v, runs in per_variant.items()}
    fast = summary["i8"]
    slow = summary["f32t"]
    derived = {
        "speedup_fast_vs_slow_total": slow["total_ms"] / fast["median_ms"],
        "speedup_fast_vs_slow_inference_only": slow["median_ms"] / fast["median_ms"],
        "same_model_cache_effect_i8": summary["i8t"]["median_ms"] / fast["median_ms"],
        "same_model_cache_effect_f32": summary["f32t"]["median_ms"] / summary["f32"]["median_ms"],
        "slow_eviction_share": slow["median_evict_ms"] / slow["total_ms"],
        "fast_working_set_mb": fast["working_bytes"] / (1024 * 1024),
        "slow_working_set_mb": slow["working_bytes"] / (1024 * 1024),
    }
    payload = {
        "tag": args.tag,
        "binary": args.binary,
        "tokens": args.tokens,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "thrash_mb": args.thrash_mb,
        "core": args.core,
        "variants": summary,
        "derived": derived,
    }
    out_path = RESULTS / f"summary-{args.tag}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for v in VARIANTS:
        s = summary[v]
        print(f"[cachebench-run] tag={args.tag} variant={v} median_ms={s['median_ms']:.4f} "
              f"range_ms={s['min_run_median_ms']:.4f}-{s['max_run_median_ms']:.4f} "
              f"tok_s={s['tokens_per_sec']:.1f} total_ms={s['total_ms']:.4f} "
              f"total_tok_s={s['total_tokens_per_sec']:.1f}")
    print(f"[cachebench-run] tag={args.tag} speedup_fast_vs_slow_total={derived['speedup_fast_vs_slow_total']:.2f} "
          f"speedup_inference_only={derived['speedup_fast_vs_slow_inference_only']:.2f} "
          f"cache_effect_i8={derived['same_model_cache_effect_i8']:.2f} "
          f"cache_effect_f32={derived['same_model_cache_effect_f32']:.2f} "
          f"eviction_share={derived['slow_eviction_share']:.3f} out={out_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
