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
    "analogy-graph": "аналогия (граф)",
    "expression": "выражение",
    "concept": "концепт",
    "sum": "сумма",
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
        return f"{ms * 1e6:.1f} нс"
    if ms < 1.0:
        return f"{ms * 1000:.1f} мкс"
    return f"{ms:.2f} мс"


def _mode_label(mode: str) -> str:
    if mode.startswith("relation:"):
        return f"отношение: {mode.split(':', 1)[1]}"
    return MODE_LABELS.get(mode, mode)


def _print_result(result, show_top: bool = True, show_cpp: bool = False) -> None:
    print(f"\n  запрос:   {result.expression}")
    print(f"  режим:    {_mode_label(result.mode)}")
    if result.graph:
        print(f"  граф:     {Path(result.graph).name}")
    if result.exclude:
        print(f"  исключено: {', '.join(result.exclude)}")
    if result.oov:
        print(f"  вне словаря: {', '.join(result.oov)} "
              f"(вектор построен, но ответ — из 2000 слов кодбука)")
    margin = f"   (запас {result.margin:+.4f})" if len(result.top) > 1 else ""
    print(f"  ответ:    {result.best_word}   cos={result.best_cos:+.4f}{margin}")
    if show_top and len(result.top) > 1:
        print("  топ:")
        for i, item in enumerate(result.top, 1):
            mark = "  <-" if i == 1 else ""
            print(f"    {i}. {item['word']:<18} cos={item['cos']:+.4f}{mark}")
    t = result.timings
    graph_note = ("без графа" if t["cpp_graph_us"] <= 0
                  else f"граф {_fmt_time(t['cpp_graph_us'] / 1000)}")
    print("  время:")
    print(f"    MiniLM + проекция  {_fmt_time(t['neuro_ms']):>10}")
    print(f"    C++ ядро           {_fmt_time(t['cpp_total_us'] / 1000):>10}"
          f"   ({graph_note})")
    print(f"    C++ процесс        {_fmt_time(t['cpp_wall_ms']):>10}")
    print(f"    итого              {_fmt_time(t['total_ms']):>10}")
    if show_cpp:
        print("\n  вывод C++:")
        for line in result.cpp.get("_stdout", "").splitlines():
            print(f"    {line}")


def _print_demo(translator: Translator, top: int, min_ms: int) -> int:
    print("=" * 70)
    print("  ДЕМО TEXT-TO-CONCEPT")
    print("=" * 70)
    print(f"  {translator.describe()}")
    print(f"  кодбук: {translator.space.n_words} слов × {translator.space.width}, "
          f"роли: {', '.join(translator.space.role_names())}")

    rows = []
    ok = True
    for text, expected in DEMO_CASES:
        result = translator.query(text, top=top, min_ms=min_ms, fresh=True)
        _print_result(result, show_top=True)
        hit = result.best_word == expected
        ok &= hit
        rows.append((text, result, expected, hit))

    print("\n" + "-" * 70)
    print(f"  {'запрос':<22} {'ответ':<14} {'cos':>8} {'запас':>8} "
          f"{'MiniLM':>9} {'C++ ядро':>10}")
    for text, r, expected, hit in rows:
        mark = "" if hit else f"  (ждали {expected})"
        print(f"  {text:<22} {r.best_word:<14} {r.best_cos:>+8.4f} "
              f"{r.margin:>+8.4f} {_fmt_time(r.timings['neuro_ms']):>9} "
              f"{_fmt_time(r.timings['cpp_total_us'] / 1000):>10}{mark}")
    print("-" * 70)
    print("  оба демо сошлись" if ok else "  ВНИМАНИЕ: не все ожидания сошлись")
    print("  запас — отрыв первого ответа от второго; "
          "C++ ядро — граф+поиск без запуска процесса")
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
    print("  ЗАМЕР СКОРОСТИ: нейро-переводчик против графа")
    print("=" * 70)
    print(f"  {translator.describe()}")
    print(f"  повторов на запрос: {repeat}; кодбук: "
          f"{translator.space.n_words}×{translator.space.width}")
    print("  MiniLM — кодирование слов + линейный слой + проекция в кодбук;")
    print("  C++ ядро — исполнение графа и поиск по 2000 словам (без старта).\n")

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
        print(f"    ответ: {last.best_word} (cos={last.best_cos:+.4f}, "
              f"режим {_mode_label(last.mode)})")
        print(f"    MiniLM + проекция : median {_fmt_time(st['neuro_ms']['median']):>10}"
              f"   [{_fmt_time(st['neuro_ms']['min'])} .. "
              f"{_fmt_time(st['neuro_ms']['max'])}]")
        graph_txt = (_fmt_time(st["cpp_graph_ms"]["median"])
                     if st["cpp_graph_ms"]["median"] > 0 else "нет")
        print(f"    C++ граф          : median {graph_txt:>10}")
        print(f"    C++ поиск         : median {_fmt_time(st['cpp_readout_ms']['median']):>10}")
        print(f"    C++ загрузка      : median {_fmt_time(st['cpp_load_ms']['median']):>10}"
              f"   (кодбук + граф в новом процессе)")
        core_label = ("C++ ядро (граф+поиск)" if st["cpp_graph_ms"]["median"] > 0
                      else "C++ ядро (поиск)")
        print(f"    {core_label:<18}: median "
              f"{_fmt_time(st['cpp_core_ms']['median']):>10}")
        print(f"    C++ с процессом   : median {_fmt_time(st['cpp_wall_ms']['median']):>10}")
        print(f"    полный цикл       : median {_fmt_time(st['total_ms']['median']):>10}")
        print(f"    ускорение ядра против нейросети: "
              f"×{st['neuro_ms']['median'] / max(st['cpp_core_ms']['median'], 1e-9):.1f}")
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
        "note": "C++ ядро не включает запуск процесса; wall — включает.",
    }
    summary = payload["summary"]
    print("-" * 70)
    print(f"  медиана нейросети: {_fmt_time(summary['median_neuro_ms'])}; "
          f"C++ ядро: {_fmt_time(summary['median_cpp_core_ms'])}; "
          f"с процессом: {_fmt_time(summary['median_cpp_wall_ms'])}")
    print(f"  ядро быстрее нейросети в "
          f"×{summary['median_neuro_ms'] / max(summary['median_cpp_core_ms'], 1e-9):.1f} раз")
    print("  но запуск процесса на Windows стоит десятки миллисекунд —")
    print("  это цена CLI, а не графа; в одном процессе её нет.")

    path = TRANSLATE_DIR / "benchmark.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  JSON замера: {path}")
    print("=" * 70)
    return 0 if summary["all_hits"] else 1


def _interactive(translator: Translator, top: int, use_graph: bool,
                 exclude_inputs: bool, min_ms: int) -> int:
    print("Text-to-Concept. Примеры: king - man + woman | dog eat | doctor work")
    print("Пустая строка или exit — выход.")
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
            print(f"  ошибка: {exc}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cli.py",
        description="Text-to-Concept: текст -> MiniLM -> кодбук этапа 7 -> граф C++.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "примеры:\n"
            "  python cli.py \"king - man + woman\"\n"
            "  python cli.py \"dog eat\"\n"
            "  python cli.py --demo\n"
            "  python cli.py --bench --repeat 10\n"
            "  python cli.py --fit\n"
        ),
    )
    p.add_argument("query", nargs="*", help="запрос: слова, +, - (в кавычках)")
    p.add_argument("--top", type=int, default=5, help="сколько ответов показать")
    p.add_argument("--no-graph", action="store_true",
                   help="не использовать граф analogy, считать напрямую")
    p.add_argument("--keep-inputs", action="store_true",
                   help="не исключать входные слова из ответов")
    p.add_argument("--json", action="store_true", help="машиночитаемый JSON")
    p.add_argument("--demo", action="store_true", help="два демо из задания")
    p.add_argument("--bench", action="store_true", help="замер скорости пайплайна")
    p.add_argument("--repeat", type=int, default=8, help="повторов в --bench")
    p.add_argument("--fit", action="store_true",
                   help="переобучить линейный слой и операторы отношений")
    p.add_argument("--min-ms", type=int, default=10,
                   help="минимум времени замеров внутри C++, мс")
    p.add_argument("--model", default=str(DEFAULT_MODEL_DIR),
                   help="папка all-MiniLM-L6-v2")
    p.add_argument("--exe", default=str(DEFAULT_CPP),
                   help="путь к graph_evolve.exe")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    _setup_console()
    args = build_parser().parse_args(argv)

    text = " ".join(args.query).strip()

    try:
        if args.fit:
            print("Переобучение Text-to-Concept ...")
            tr = Translator(model_dir=args.model, refit=True,
                            verbose=True, exe=args.exe)
            print(f"\n  линейный слой: {PROJECTION_JSON}")
            print(f"  отношения:     {RELATION_JSON}")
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
        print(f"ошибка: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
