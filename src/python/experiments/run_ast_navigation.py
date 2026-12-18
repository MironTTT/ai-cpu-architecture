"""Contextual code test: dumb full-file prompt versus AST/symbol-table prompt.

Target: add logging at the start of `execute` in src/cpp/graph.h. Both prompts
are sent to the local Qwen2.5-3B-Instruct model. Each response is extracted into
a function, spliced back into a copy of graph.h, compiled with MSVC, and run on
a small graph that checks the return value and the log output.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "python" / "experiments"))

from cpp_ast import (build_smart_context, dependency_closure, match_brace,  # noqa: E402
                     parse_cpp, sanitize)

TARGET_FILE = PROJECT_ROOT / "src" / "cpp" / "graph.h"
TARGET_FUNCTION = "execute"
MODEL_PATH = PROJECT_ROOT / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf"
RESULTS_DIR = PROJECT_ROOT / "results" / "ast_navigation"
GRAPH_REL = "src/cpp/graph.h"

TASK_TEMPLATE = """You are working in a C++17 project. {context_note}

Task: add a log line at the beginning of the function `execute`. The log must print the number of graph nodes and the number of inputs to stderr.

Output rules:
- Return the complete modified `execute` function, including its signature.
- Return exactly one ```cpp code block containing only that function. Do not repeat the source file, its headers, or other functions.
- The first statement inside the function body must be the log line, for example: std::cerr << "execute nodes=" << g.nodes.size() << " inputs=" << g.inputs.size() << "\\n";
- Do not add #include lines; the test harness already includes <cstdio> and <iostream>.
- Keep the function signature and behavior unchanged.

{label}:
```cpp
{source}
```
"""


def find_vcvars() -> str:
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / \
        "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    candidates: list[str] = []
    if vswhere.exists():
        out = subprocess.run([str(vswhere), "-latest", "-products", "*",
                              "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                              "-property", "installationPath"],
                             capture_output=True, text=True)
        if out.stdout.strip():
            candidates.append(str(Path(out.stdout.strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"))
    candidates += [
        r"D:\Visual C++\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    raise FileNotFoundError("MSVC vcvars64.bat not found")


def extract_code_block(text: str) -> str:
    blocks = re.findall(r"```(?:cpp|c\+\+|c)?[ \t]*\r?\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len)
    # Truncated or missing closing fence: use the last fenced start to the end.
    m = re.search(r"```(?:cpp|c\+\+|c)?[ \t]*\r?\n(.*)$", text, re.S)
    return m.group(1) if m else text.strip()


def extract_function(code: str, name: str) -> str | None:
    try:
        parsed = parse_cpp(code)
        return parsed.find_function(name).text
    except (KeyError, ValueError):
        pass
    # Fallback for a response wrapped in a namespace or similar: locate the
    # signature and balance braces from the first following '{'.
    clean = code
    m = re.search(r"\b" + re.escape(name) + r"\s*\(", clean)
    if not m:
        return None
    brace = clean.find("{", m.end())
    if brace < 0:
        return None
    depth = 0
    for i in range(brace, len(clean)):
        if clean[i] == "{":
            depth += 1
        elif clean[i] == "}":
            depth -= 1
            if depth == 0:
                start = clean.rfind("\n", 0, m.start())
                return clean[start + 1:i + 1].strip()
    return None


def log_is_first(function: str) -> bool:
    """True when the first statement after the opening brace is a logging call."""
    clean = sanitize(function)
    brace = clean.find("{")
    if brace < 0:
        return False
    try:
        end = match_brace(clean, brace)
    except ValueError:
        return False
    body = clean[brace + 1:end].lstrip()
    return bool(re.match(
        r"^(?:std::)?(?:cerr|cout|clog|fprintf|printf|fputs|puts)\b", body))


def compile_and_run(label: str, patched_header: str, vcvars: str) -> dict:
    build_dir = RESULTS_DIR / "build" / label
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "graph.h").write_text(patched_header, encoding="utf-8")
    test_cpp = """#include <cstdio>
#include <iostream>
#include "graph.h"

int main() {
    Graph g;
    g.addConst(7);
    g.addInput();
    const int32_t sum = g.addNode(Op::Add, 0, 1);
    g.outputs.push_back(sum);
    const std::vector<int32_t> in{5};
    const auto out = execute(g, in);
    return (!out.empty() && out[0] == 12) ? 0 : 1;
}
"""
    (build_dir / "test.cpp").write_text(test_cpp, encoding="utf-8")
    env = dict(os.environ)
    env["VSLANG"] = "1033"
    build_bat = build_dir / "build.bat"
    build_bat.write_text(
        f'@echo off\r\ncall "{vcvars}" >nul\r\n'
        f'cl /nologo /std:c++17 /O2 /EHsc /Fe:test.exe /Fo:test.obj test.cpp\r\n',
        encoding="utf-8")
    comp = subprocess.run(["cmd.exe", "/c", "build.bat"], cwd=build_dir,
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env)
    result = {
        "label": label,
        "compile_ok": comp.returncode == 0,
        "compile_returncode": comp.returncode,
        "compile_output": (comp.stdout + comp.stderr).strip(),
        "run_ok": False,
        "behavior_ok": False,
        "log_output": "",
        "log_stdout": "",
        "log_stderr": "",
        "log_nodes": False,
        "log_inputs": False,
        "log_first": False,
    }
    exe = build_dir / "test.exe"
    if not result["compile_ok"] or not exe.exists():
        return result
    run = subprocess.run([str(exe)], cwd=build_dir, capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=30)
    log = (run.stdout + run.stderr).strip()
    result["run_ok"] = run.returncode in (0, 1)
    result["behavior_ok"] = run.returncode == 0
    result["log_output"] = log
    result["log_stdout"] = run.stdout.strip()
    result["log_stderr"] = run.stderr.strip()
    result["log_nodes"] = bool(re.search(r"\b3\b", log))
    result["log_inputs"] = bool(re.search(r"\b1\b", log))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--n-ctx", type=int, default=8192)
    ap.add_argument("--n-threads", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--dry-run", action="store_true", help="build prompts and parser report only")
    ap.add_argument("--conditions", default="dumb,smart")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    source = TARGET_FILE.read_text(encoding="utf-8")
    parsed = parse_cpp(source)
    closure = dependency_closure(parsed, TARGET_FUNCTION)
    target = closure["target"]
    smart_context = build_smart_context(parsed, closure)
    (RESULTS_DIR / "smart_context.h").write_text(smart_context, encoding="utf-8")

    # The smart context must be self-contained; compile it with the original
    # function before it is used as a prompt.
    vcvars = find_vcvars()
    # Use the compact context itself, not the full file, for the self-check.
    context_check = compile_and_run("smart-context-check", smart_context, vcvars)

    report = {
        "file": GRAPH_REL,
        "target_function": TARGET_FUNCTION,
        "target_lines": [source[:target.start].count("\n") + 1,
                         source[:target.end].count("\n") + 1],
        "file_bytes": len(source.encode("utf-8")),
        "file_lines": source.count("\n") + 1,
        "direct_user_types": closure["direct_types"],
        "direct_user_functions": closure["direct_functions"],
        "external_symbols": closure["external_symbols"],
        "included_types": closure["all_type_names"],
        "included_functions": closure["all_function_names"],
        "smart_context_bytes": len(smart_context.encode("utf-8")),
        "smart_context_lines": smart_context.count("\n") + 1,
        "smart_context_check": context_check,
    }
    (RESULTS_DIR / "parser_report.json").write_text(json.dumps(report, indent=2),
                                                    encoding="utf-8")
    print(f"[ast-nav] parsed file={GRAPH_REL} lines={report['file_lines']} "
          f"target_lines={report['target_lines']} types={closure['all_type_names']} "
          f"functions={closure['all_function_names']} smart_bytes={len(smart_context)} "
          f"context_compile={'ok' if context_check['compile_ok'] else 'fail'}")

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    prompts = {}
    for condition in conditions:
        if condition == "dumb":
            body = source.rstrip()
            note = "Below is the complete source file."
            label = "Full file"
        elif condition == "smart":
            body = smart_context.rstrip()
            note = ("Below are the target function and the definitions of the types and "
                    "functions it uses, extracted by a parser. Other file content is omitted.")
            label = "Function and used symbols"
        else:
            raise SystemExit(f"unknown condition: {condition}")
        prompts[condition] = TASK_TEMPLATE.format(context_note=note, label=label,
                                                   source=body)
    (RESULTS_DIR / "prompts.json").write_text(
        json.dumps({k: {"chars": len(v), "text": v} for k, v in prompts.items()}, indent=2),
        encoding="utf-8")

    if args.dry_run:
        print("[ast-nav] dry run: prompts written, model not loaded")
        return

    from llama_cpp import Llama

    llm = Llama(model_path=str(MODEL_PATH), n_ctx=args.n_ctx, n_threads=args.n_threads,
                n_threads_batch=args.n_threads, n_batch=512, verbose=False)
    system = ("You are a precise C++ code assistant. Return only the requested function "
              "in one code block; never repeat the input file. Follow the output rules.")

    results = {"model": str(MODEL_PATH.relative_to(PROJECT_ROOT)), "n_ctx": args.n_ctx,
               "n_threads": args.n_threads, "max_tokens": args.max_tokens,
               "conditions": {}}
    for condition in conditions:
        prompt = prompts[condition]
        runs = []
        for rep in range(1, args.repeats + 1):
            llm.reset()
            start = time.perf_counter()
            response = llm.create_chat_completion(
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": prompt}],
                max_tokens=args.max_tokens, temperature=0.0, top_k=1,
                repeat_penalty=1.0, seed=42)
            seconds = time.perf_counter() - start
            text = response["choices"][0]["message"]["content"] or ""
            usage = response.get("usage", {})
            code = extract_code_block(text)
            function = extract_function(code, TARGET_FUNCTION)
            run = {
                "run": rep,
                "seconds": seconds,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "response_chars": len(text),
                "response": text,
                "extracted_function": function,
            }
            if function is not None:
                patched = source[:target.start] + function.rstrip() + "\n" + source[target.end:]
                label = f"{condition}-run{rep}"
                validation = compile_and_run(label, patched, vcvars)
                validation["log_first"] = log_is_first(function)
                run["validation"] = validation
                compile_ok = validation["compile_ok"]
                behavior_ok = validation["behavior_ok"]
                log_nodes = validation["log_nodes"]
                log_inputs = validation["log_inputs"]
                log_first = validation["log_first"]
            else:
                run["validation"] = {"compile_ok": False, "behavior_ok": False,
                                     "log_nodes": False, "log_inputs": False,
                                     "log_first": False}
                compile_ok = behavior_ok = log_nodes = log_inputs = log_first = False
            run["success"] = bool(compile_ok and behavior_ok and log_nodes and log_inputs and log_first)
            runs.append(run)
            print(f"[ast-nav] condition={condition} run={rep} seconds={seconds:.2f} "
                  f"prompt_tokens={run['prompt_tokens']} completion_tokens={run['completion_tokens']} "
                  f"compile={'ok' if compile_ok else 'fail'} behavior={'ok' if behavior_ok else 'fail'} "
                  f"log_nodes={'yes' if log_nodes else 'no'} log_inputs={'yes' if log_inputs else 'no'} "
                  f"log_first={'yes' if log_first else 'no'} "
                  f"success={'yes' if run['success'] else 'no'}")
        successes = sum(1 for r in runs if r["success"])
        prompt_tokens = [r["prompt_tokens"] for r in runs if r["prompt_tokens"]]
        completion_tokens = [r["completion_tokens"] for r in runs if r["completion_tokens"]]
        results["conditions"][condition] = {
            "source_chars": len(source) if condition == "dumb" else len(smart_context),
            "source_bytes": len(source.encode("utf-8")) if condition == "dumb" else len(smart_context.encode("utf-8")),
            "runs": runs,
            "successes": successes,
            "runs_count": len(runs),
            "median_seconds": statistics.median(r["seconds"] for r in runs),
            "median_prompt_tokens": statistics.median(prompt_tokens) if prompt_tokens else None,
            "median_completion_tokens": statistics.median(completion_tokens) if completion_tokens else None,
        }
    out_path = RESULTS_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[ast-nav] results={out_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
