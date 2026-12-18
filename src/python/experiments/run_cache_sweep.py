"""Sweep the eviction-buffer size for the int8 model.

The model itself is 3.79 MB and L3 is 12 MiB. Increasing the touched buffer
from 0 to 64 MiB shows where the working set stops fitting in L3.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from run_cache_bench import PROJECT_ROOT, RESULTS, run_one

SIZES_MB = [0, 4, 8, 12, 16, 24, 32, 48, 64]
REPEATS = 3
TOKENS = 500
WARMUP = 32
CORE = 4


def main() -> None:
    exe = PROJECT_ROOT / "src" / "cpp" / "cachebench_avx2.exe"
    raw_dir = RESULTS / "raw" / "sweep-i8"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for size in SIZES_MB:
        runs = []
        for rep in range(1, REPEATS + 1):
            out = raw_dir / f"thrash-{size}mb-run{rep}.json"
            runs.append(run_one(exe, "i8t", out, TOKENS, WARMUP, size, CORE))
        rows.append({
            "thrash_mb": size,
            "runs": REPEATS,
            "working_bytes": runs[0]["working_bytes"],
            "inference_ms": statistics.median(r["median_ms"] for r in runs),
            "evict_ms": statistics.median(r["median_evict_ms"] for r in runs),
            "total_ms": statistics.median(r["total_ms"] for r in runs),
            "tokens_per_sec": 1000.0 / statistics.median(r["median_ms"] for r in runs),
        })
        row = rows[-1]
        print(f"[cache-sweep] thrash_mb={size} working_mb={row['working_bytes'] / 1e6:.2f} "
              f"inference_ms={row['inference_ms']:.4f} evict_ms={row['evict_ms']:.4f} "
              f"total_ms={row['total_ms']:.4f} tok_s={row['tokens_per_sec']:.1f}")
    path = RESULTS / "summary-sweep-i8.json"
    path.write_text(json.dumps({"model": "i8", "tokens": TOKENS, "warmup": WARMUP,
                                "repeats": REPEATS, "core": CORE, "rows": rows},
                               indent=2), encoding="utf-8")
    print(f"[cache-sweep] out={path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
