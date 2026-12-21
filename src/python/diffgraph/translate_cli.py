"""CLI Text-to-Concept: ``python cli.py "king - man + woman"``.

Thin on purpose: all work lives in :mod:`diffgraph.translate`; this file only
parses arguments and prints.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from datetime import datetime
from pathlib import Path

from .minilm import DEFAULT_MODEL_DIR
from .translate import (
    DEFAULT_CPP,
    PROJECTION_JSON,
    RELATION_JSON,
    TRANSLATE_DIR,
    Translator,
)

#: Expectations are compared, never substituted: answers still come from C++.
DEMO_CASES: tuple[tuple[str, str], ...] = (
    ("king - man + woman", "queen"),
    ("dog eat", "meat"),
)

BENCH_CASES: tuple[tuple[str, str], ...] = (
    ("king - man + woman", "queen"),
    ("dog eat", "meat"),
    ("doctor work", "hospital"),
)

MODE_LABELS = {
    "analogy-graph": "analogy (graph)",
    "expression": "expression",
    "concept": "concept",
    "sum": "sum",
}


def _setup_console() -> None:
    """UTF-8 for stdout/stderr: the Windows console defaults to cp1251."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _fmt_time(ms: float) -> str:
    if ms < 0.001:
        return f"{ms * 1e6:.1f} ns"
    if ms < 1.0:
        return f"{ms * 1000:.1f} us"
    return f"{ms:.2f} ms"


def _mode_label(mode: str) -> str:
    if mode.startswith("relation:"):
        return f"relation: {mode.split(':', 1)[1]}"
    return MODE_LABELS.get(mode, mode)


def _print_result(result, show_top: bool = True, show_cpp: bool = False) -> None:
    print(f"\n  query:      {result.expression}")
    print(f"  mode:       {_mode_label(result.mode)}")
    if result.graph:
        print(f"  graph:      {Path(result.graph).name}")
    if result.exclude:
        print(f"  excluded:   {', '.join(result.exclude)}")
    if result.oov:
        print(f"  out of vocabulary: {', '.join(result.oov)} "
              f"(a vector was built, but the answer comes from 2000 codebook words)")
    margin = f"   (margin {result.margin:+.4f})" if len(result.top) > 1 else ""
    print(f"  answer:     {result.best_word}   cos={result.best_cos:+.4f}{margin}")
    if show_top and len(result.top) > 1:
        print("  top:")
        for i, item in enumerate(result.top, 1):
            mark = "  <-" if i == 1 else ""
            print(f"    {i}. {item['word']:<18} cos={item['cos']:+.4f}{mark}")
    t = result.timings
    graph_note = ("no graph" if t["cpp_graph_us"] <= 0
                  else f"graph {_fmt_time(t['cpp_graph_us'] / 1000)}")
    print("  time:")
    print(f"    MiniLM + projection {_fmt_time(t['neuro_ms']):>10}")
    print(f"    C++ core            {_fmt_time(t['cpp_total_us'] / 1000):>10}"
          f"   ({graph_note})")
    print(f"    C++ process         {_fmt_time(t['cpp_wall_ms']):>10}")
    print(f"    total               {_fmt_time(t['total_ms']):>10}")
    if show_cpp:
        print("\n  C++ output:")
        for line in result.cpp.get("_stdout", "").splitlines():
            print(f"    {line}")


def _print_demo(translator: Translator, top: int, min_ms: int) -> int:
    print("=" * 70)
    print("  TEXT-TO-CONCEPT DEMO")
    print("=" * 70)
    print(f"  {translator.describe()}")
    print(f"  codebook: {translator.space.n_words} words x {translator.space.width}, "
          f"roles: {', '.join(translator.space.role_names())}")

    rows = []
    ok = True
    for text, expected in DEMO_CASES:
        result = translator.query(text, top=top, min_ms=min_ms, fresh=True)
        _print_result(result, show_top=True)
        hit = result.best_word == expected
        ok &= hit
        rows.append((text, result, expected, hit))

    print("\n" + "-" * 70)
    print(f"  {'query':<22} {'answer':<14} {'cos':>8} {'margin':>8} "
          f"{'MiniLM':>9} {'C++ core':>10}")
    for text, r, expected, hit in rows:
        mark = "" if hit else f"  (expected {expected})"
        print(f"  {text:<22} {r.best_word:<14} {r.best_cos:>+8.4f} "
              f"{r.margin:>+8.4f} {_fmt_time(r.timings['neuro_ms']):>9} "
              f"{_fmt_time(r.timings['cpp_total_us'] / 1000):>10}{mark}")
    print("-" * 70)
    print("  both demos match" if ok else "  WARNING: not all expectations matched")
    print("  margin is the gap between the first and second answer; "
          "C++ core is graph + search without process startup")
    print("=" * 70)
    return 0 if ok else 1


def _stats(values: list[float]) -> dict:
    return {
        "n": len(values),
        "median": float(statistics.median(values)),
        "mean": float(statistics.fmean(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _print_bench(translator: Translator, repeat: int, top: int, min_ms: int) -> int:
    print("=" * 70)
    print("  SPEED TEST: neural translator vs graph")
    print("=" * 70)
    print(f"  {translator.describe()}")
    print(f"  repeats per query: {repeat}; codebook: "
          f"{translator.space.n_words}×{translator.space.width}")
    print("  MiniLM encodes words, applies the linear layer and projects into the codebook;")
    print("  C++ core executes the graph and searches 2000 words (no startup).\n")

    payload = {
        "format": "diffgraph-text2concept-bench",
        "version": 1,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": None,
        "model": translator.encoder.describe(),
        "load_seconds": translator.load_seconds,
        "projector": translator.projector.meta,
        "relations": translator.relations.meta,
        "repeat": repeat,
        "cases": [],
    }
    try:
        import os
        payload["cpu_count"] = os.cpu_count()
    except Exception:
        pass

    for text, expected in BENCH_CASES:
        # Warm-up: the first Windows process launch costs much more (file cache,
        # DLL loading).
        translator.query(text, top=top, min_ms=2, fresh=True)
        samples = []
        last = None
        for _ in range(repeat):
            r = translator.query(text, top=top, min_ms=min_ms, fresh=True)
            last = r
            samples.append({
                "neuro_ms": r.timings["neuro_ms"],
                "cpp_core_ms": r.timings["cpp_total_us"] / 1000,
                "cpp_graph_ms": r.timings["cpp_graph_us"] / 1000,
                "cpp_readout_ms": r.timings["cpp_readout_us"] / 1000,
                "cpp_load_ms": r.timings["cpp_load_ms"],
                "cpp_wall_ms": r.timings["cpp_wall_ms"],
                "total_ms": r.timings["total_ms"],
            })
        case = {
            "query": text,
            "expected": expected,
            "mode": last.mode,
            "best": last.best_word,
            "cos": last.best_cos,
            "hit": last.best_word == expected,
            "samples": samples,
            "stats": {
                key: _stats([s[key] for s in samples])
                for key in ("neuro_ms", "cpp_core_ms", "cpp_graph_ms",
                            "cpp_readout_ms", "cpp_load_ms", "cpp_wall_ms",
                            "total_ms")
            },
        }
        payload["cases"].append(case)

        st = case["stats"]
        print(f"  {text}")
        print(f"    answer: {last.best_word} (cos={last.best_cos:+.4f}, "
              f"mode {_mode_label(last.mode)})")
        print(f"    MiniLM + projection: median {_fmt_time(st['neuro_ms']['median']):>10}"
              f"   [{_fmt_time(st['neuro_ms']['min'])} .. "
              f"{_fmt_time(st['neuro_ms']['max'])}]")
        graph_txt = (_fmt_time(st["cpp_graph_ms"]["median"])
                     if st["cpp_graph_ms"]["median"] > 0 else "n/a")
        print(f"    C++ graph           : median {graph_txt:>10}")
        print(f"    C++ search          : median {_fmt_time(st['cpp_readout_ms']['median']):>10}")
        print(f"    C++ load            : median {_fmt_time(st['cpp_load_ms']['median']):>10}"
              f"   (codebook + graph in a new process)")
        core_label = ("C++ core (graph+search)" if st["cpp_graph_ms"]["median"] > 0
                      else "C++ core (search)")
        print(f"    {core_label:<18}: median "
              f"{_fmt_time(st['cpp_core_ms']['median']):>10}")
        print(f"    C++ with process    : median {_fmt_time(st['cpp_wall_ms']['median']):>10}")
        print(f"    full cycle          : median {_fmt_time(st['total_ms']['median']):>10}")
        print(f"    core speedup over the neural path: "
              f"x{st['neuro_ms']['median'] / max(st['cpp_core_ms']['median'], 1e-9):.1f}")
        print()

    # Summary: medians across all queries.
    all_neuro = [c["stats"]["neuro_ms"]["median"] for c in payload["cases"]]
    all_core = [c["stats"]["cpp_core_ms"]["median"] for c in payload["cases"]]
    all_wall = [c["stats"]["cpp_wall_ms"]["median"] for c in payload["cases"]]
    payload["summary"] = {
        "median_neuro_ms": float(statistics.median(all_neuro)),
        "median_cpp_core_ms": float(statistics.median(all_core)),
        "median_cpp_wall_ms": float(statistics.median(all_wall)),
        "all_hits": all(c["hit"] for c in payload["cases"]),
        "note": "C++ core excludes process startup; wall includes it.",
    }
    summary = payload["summary"]
    print("-" * 70)
    print(f"  neural median: {_fmt_time(summary['median_neuro_ms'])}; "
          f"C++ core: {_fmt_time(summary['median_cpp_core_ms'])}; "
          f"with process: {_fmt_time(summary['median_cpp_wall_ms'])}")
    print(f"  core is faster than the neural path by "
          f"x{summary['median_neuro_ms'] / max(summary['median_cpp_core_ms'], 1e-9):.1f}x")
    print("  process startup on Windows costs tens of milliseconds,")
    print("  which is the CLI cost, not the graph cost; in-process there is none.")

    path = TRANSLATE_DIR / "benchmark.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  Benchmark JSON: {path}")
    print("=" * 70)
    return 0 if summary["all_hits"] else 1


def _interactive(translator: Translator, top: int, use_graph: bool,
                 exclude_inputs: bool, min_ms: int) -> int:
    print("Text-to-Concept. Examples: king - man + woman | dog eat | doctor work")
    print("Empty line or exit to quit.")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text or text.lower() in {"exit", "quit", "q"}:
            return 0
        try:
            result = translator.query(text, top=top, use_graph=use_graph,
                                      exclude_inputs=exclude_inputs,
                                      min_ms=min_ms)
            _print_result(result, show_top=True)
        except (ValueError, KeyError, FileNotFoundError, RuntimeError) as exc:
            print(f"  error: {exc}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cli.py",
        description="Text-to-Concept: text -> MiniLM -> stage 7 codebook -> C++ graph.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python cli.py \"king - man + woman\"\n"
            "  python cli.py \"dog eat\"\n"
            "  python cli.py --demo\n"
            "  python cli.py --bench --repeat 10\n"
            "  python cli.py --fit\n"
        ),
    )
    p.add_argument("query", nargs="*", help="query words, +, - (in quotes)")
    p.add_argument("--top", type=int, default=5, help="number of answers to show")
    p.add_argument("--no-graph", action="store_true",
                   help="do not use the analogy graph; compute directly")
    p.add_argument("--keep-inputs", action="store_true",
                   help="do not exclude input words from answers")
    p.add_argument("--json", action="store_true", help="machine-readable JSON")
    p.add_argument("--demo", action="store_true", help="run the two demo queries")
    p.add_argument("--bench", action="store_true", help="benchmark the pipeline")
    p.add_argument("--repeat", type=int, default=8, help="repeats in --bench")
    p.add_argument("--fit", action="store_true",
                   help="retrain the linear layer and relation operators")
    p.add_argument("--min-ms", type=int, default=10,
                   help="minimum measurement time inside C++, ms")
    p.add_argument("--model", default=str(DEFAULT_MODEL_DIR),
                   help="all-MiniLM-L6-v2 directory")
    p.add_argument("--exe", default=str(DEFAULT_CPP),
                   help="path to graph_evolve.exe")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    _setup_console()
    args = build_parser().parse_args(argv)

    text = " ".join(args.query).strip()

    try:
        if args.fit:
            print("Retraining Text-to-Concept ...")
            tr = Translator(model_dir=args.model, refit=True,
                            verbose=True, exe=args.exe)
            print(f"\n  linear layer: {PROJECTION_JSON}")
            print(f"  relations:     {RELATION_JSON}")
            print(f"  {tr.describe()}")
            return 0

        tr = Translator(model_dir=args.model, verbose=args.verbose, exe=args.exe)

        if args.demo:
            return _print_demo(tr, args.top, args.min_ms)
        if args.bench:
            return _print_bench(tr, max(1, args.repeat), args.top, args.min_ms)

        if not text:
            if sys.stdin.isatty():
                return _interactive(tr, args.top, not args.no_graph,
                                    not args.keep_inputs, args.min_ms)
            build_parser().print_help()
            return 2

        result = tr.query(text, top=args.top, use_graph=not args.no_graph,
                          exclude_inputs=not args.keep_inputs,
                          min_ms=args.min_ms)
        if args.json:
            print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
        else:
            _print_result(result, show_top=True, show_cpp=args.verbose)
        return 0
    except (ValueError, KeyError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
