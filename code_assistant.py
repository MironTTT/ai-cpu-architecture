"""Code Assistant loop: AST context, local LLM edit, compiler check.

Usage:
    python code_assistant.py src/cpp/graph.h "Add logging at the start of execute" --target execute
    python code_assistant.py --demo

The model is the local Qwen2.5-3B-Instruct GGUF through llama.cpp. Graph-GPT is
an English TinyStories model and cannot edit C++, so it is not selected here.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src" / "python" / "experiments"))

from cpp_ast import (build_smart_context, dependency_closure, match_brace,  # noqa: E402
                     parse_cpp, sanitize)

DEFAULT_MODEL = PROJECT_ROOT / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf"
RESULTS_DIR = PROJECT_ROOT / "results" / "code_assistant"

SYSTEM_PROMPT = (
    "You are a precise C++17 code assistant. Return only the requested definition "
    "in one cpp code block. The code block must contain exactly one definition and "
    "must not copy the context types or helper functions."
)

PROMPT_TEMPLATE = """You are working in a C++17 project. Below are only the target {kind} `{name}` and the definitions of the types and functions it uses, extracted by cpp_ast.py from {file}. Other file content is omitted.

Task: {task}

Output rules:
- Return the complete modified {kind} `{name}`, including its declaration.
- Return exactly one ```cpp code block containing only that {kind}. Do not repeat the other definitions from the context.
- The code block must begin with the declaration `{signature}` and contain no other function or type definitions.
- Keep the original signature and qualifiers (inline, static, const, noexcept) unless the task requires changing them.
- Keep all behavior unrelated to the task unchanged.
- Do not copy the context's #include lines. Add an #include line only when the edit needs a new standard header, and put it at the top of the code block.
- Do not rename the {kind}.

{label}:
```cpp
{context}
```
"""

DEMO_TASKS = [
    {
        "label": "execute-log",
        "file": "src/cpp/graph.h",
        "target": "execute",
        "check": "log",
        "task": (
            "Add stderr logging at the start of the execute function: the number of graph "
            "nodes and the number of inputs. The first statement in the function body must be a line "
            "of the form std::cerr << \"execute nodes=\" << g.nodes.size() << \" inputs=\" "
            "<< g.inputs.size() << \"\\n\";"
        ),
    },
    {
        "label": "node-int32",
        "file": "src/cpp/graph.h",
        "target": "Node",
        "check": "no_plain_int",
        "task": (
            "Replace the int type in the Node struct with int32_t. If the Node fields already "
            "use int32_t, return the struct unchanged."
        ),
    },
    {
        "label": "executeinto-empty",
        "file": "src/cpp/graph.h",
        "target": "executeInto",
        "check": "empty_guard",
        "task": (
            "Add an empty-vector check in executeInto: if nIn == 0 or "
            "g.inputs.empty(), the function must return immediately without running the loop "
            "over nodes."
        ),
    },
]


def find_vcvars() -> str | None:
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / \
        "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    candidates: list[str] = []
    if vswhere.exists():
        out = subprocess.run(
            [str(vswhere), "-latest", "-products", "*",
             "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
             "-property", "installationPath"],
            capture_output=True, text=True)
        if out.stdout.strip():
            candidates.append(str(Path(out.stdout.strip()) / "VC" / "Auxiliary" /
                                  "Build" / "vcvars64.bat"))
    candidates += [
        r"D:\Visual C++\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return candidate
    return None


def resolve_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def resolve_target(parsed, task: str, explicit: str | None):
    if explicit:
        if explicit in parsed.functions:
            return parsed.find_function(explicit)
        if explicit in parsed.types:
            return parsed.find_type(explicit)
        raise KeyError(f"target not found: {explicit}")

    exact = []
    for definition in parsed.definitions:
        pattern = r"(?<![A-Za-z0-9_])" + re.escape(definition.name) + r"(?![A-Za-z0-9_])"
        if re.search(pattern, task):
            exact.append(definition)
    if exact:
        # Prefer the longest symbol so executeInto wins over execute.
        exact.sort(key=lambda d: (-len(d.name), 0 if d.kind == "function" else 1, d.start))
        return exact[0]

    lower = task.lower()
    folded = [d for d in parsed.definitions if d.name.lower() in lower]
    if folded:
        folded.sort(key=lambda d: (-len(d.name), d.start))
        return folded[0]

    task_ids = set(re.findall(r"[A-Za-z_]\w*", task))
    best = None
    best_score = 0
    for definition in parsed.definitions:
        ids = set(re.findall(r"[A-Za-z_]\w*", sanitize(definition.text)))
        score = len((task_ids & ids) - {definition.name})
        if definition.name in task_ids:
            score += 10
        if score > best_score:
            best_score = score
            best = definition
    if best is not None:
        return best
    raise KeyError("no target definition found; pass --target NAME")


def extract_code_block(text: str) -> str:
    blocks = re.findall(r"```(?:cpp|c\+\+|c)?[ \t]*\r?\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len)
    match = re.search(r"```(?:cpp|c\+\+|c)?[ \t]*\r?\n(.*)$", text, re.S)
    return match.group(1) if match else text.strip()


def extract_definition(code: str, name: str, kind: str) -> str | None:
    try:
        parsed = parse_cpp(code)
        # If the model echoed the context before the edit, the last occurrence
        # is the modified definition.
        matches = [d for d in parsed.definitions
                   if d.name == name and d.kind == kind]
        if matches:
            return matches[-1].text
    except ValueError:
        pass
    if kind == "function":
        match = re.search(r"\b" + re.escape(name) + r"\s*\(", code)
        if not match:
            return None
        brace = code.find("{", match.end())
        if brace < 0:
            return None
        try:
            end = match_brace(code, brace)
        except ValueError:
            return None
        start = code.rfind("\n", 0, match.start())
        return code[start + 1:end + 1].strip()

    match = re.search(
        r"\b(?:class|struct|enum(?:\s+class)?|union)\s+" + re.escape(name) + r"\b",
        code)
    if not match:
        return None
    brace = code.find("{", match.end())
    if brace < 0:
        return None
    try:
        end = match_brace(code, brace)
    except ValueError:
        return None
    end += 1
    while end < len(code) and code[end] in " \t\r\n":
        end += 1
    if end < len(code) and code[end] == ";":
        end += 1
    return code[match.start():end].strip()


def code_includes(code: str) -> list[str]:
    return [match.group(0).strip()
            for match in re.finditer(r"(?m)^\s*#\s*include\s+[<\"][^>\"]+[>\"]\s*$", code)]


STANDARD_INCLUDE_RULES = [
    (r"\bstd::(?:cerr|cout|clog)\b", "#include <iostream>"),
    (r"\b(?:fprintf|printf|fputs|puts|FILE)\b|\b(?:stderr|stdout)\b", "#include <cstdio>"),
    (r"\bstd::(?:string|to_string|stoi|stol)\b", "#include <string>"),
    (r"\bstd::vector\b", "#include <vector>"),
    (r"\bstd::(?:memcpy|memset|memcmp)\b", "#include <cstring>"),
    (r"\bstd::(?:tanh|sqrt|fabs|exp|log|pow)\b", "#include <cmath>"),
    (r"\b(?:int8_t|int16_t|int32_t|int64_t|uint8_t|uint16_t|uint32_t|uint64_t)\b",
     "#include <cstdint>"),
    (r"\bsize_t\b", "#include <cstddef>"),
]


def required_includes(definition: str) -> list[str]:
    clean = sanitize(definition)
    found = []
    for pattern, include in STANDARD_INCLUDE_RULES:
        if re.search(pattern, clean) and include not in found:
            found.append(include)
    return found


def add_includes(source: str, includes: list[str]) -> tuple[str, list[str]]:
    if not includes:
        return source, []
    existing = {
        re.sub(r"\s+", " ", line.strip())
        for line in source.splitlines() if line.strip().startswith("#include")
    }
    missing = []
    for include in includes:
        norm = re.sub(r"\s+", " ", include.strip())
        if norm not in existing and norm not in missing:
            missing.append(norm)
    if not missing:
        return source, []

    newline = "\r\n" if "\r\n" in source else "\n"
    lines = source.splitlines(keepends=True)
    insert_after = None
    for index, line in enumerate(lines[:200]):
        if line.strip().startswith("#include"):
            insert_after = index
    if insert_after is None:
        for index, line in enumerate(lines[:10]):
            if line.strip() == "#pragma once":
                insert_after = index
                break
    if insert_after is None:
        insert_after = -1
    insertion = "".join(include + newline for include in missing)
    lines.insert(insert_after + 1, insertion)
    return "".join(lines), missing


def function_body(definition: str) -> str:
    clean = sanitize(definition)
    brace = clean.find("{")
    if brace < 0:
        return ""
    try:
        end = match_brace(clean, brace)
    except ValueError:
        return clean[brace + 1:]
    return clean[brace + 1:end]


def check_edit(check: str, definition: str) -> dict:
    if check == "log":
        body = function_body(definition).lstrip()
        pattern = r"^(?:std::)?(?:cerr|cout|clog|fprintf|printf|fputs|puts)\b"
        has_log = bool(re.search(
            r"(?:std::)?(?:cerr|cout|clog)|fprintf|printf|fputs|puts",
            function_body(definition)))
        log_first = bool(re.match(pattern, body))
        return {"has_log": has_log, "log_first": log_first,
                "ok": has_log and log_first}
    if check == "no_plain_int":
        clean = sanitize(definition)
        no_plain_int = not re.search(r"\bint\b", clean)
        has_int32 = bool(re.search(r"\bint32_t\b", clean))
        return {"no_plain_int": no_plain_int, "has_int32_t": has_int32,
                "ok": no_plain_int and has_int32}
    if check == "empty_guard":
        body = function_body(definition)
        guard = bool(re.search(
            r"\.empty\s*\(|\.size\s*\(\)\s*==\s*0|\bnIn\s*==\s*0|\bnIn\s*<\s*1|"
            r"\bin\s*==\s*(?:nullptr|NULL|0)|\bout\s*==\s*(?:nullptr|NULL|0)",
            body))
        return {"empty_guard": guard, "ok": guard}
    return {"ok": True}


def compile_patched(label: str, file_path: Path, patched: str,
                    compiler: tuple[str, str | None],
                    results_dir: Path | None = None) -> dict:
    build_dir = (Path(results_dir) if results_dir is not None else RESULTS_DIR) / label / "build"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    # Headers from the source directory are needed by a patched .cpp file.
    for header in list(file_path.parent.glob("*.h")) + list(file_path.parent.glob("*.hpp")):
        if header.name != file_path.name:
            shutil.copy2(header, build_dir / header.name)
    (build_dir / file_path.name).write_text(patched, encoding="utf-8")

    if file_path.suffix in (".h", ".hpp"):
        compile_input = build_dir / "compile_check.cpp"
        compile_input.write_text(
            f'#include "{file_path.name}"\nint main() {{ return 0; }}\n',
            encoding="utf-8")
    else:
        compile_input = build_dir / file_path.name
    obj = build_dir / (compile_input.stem + ".obj")

    kind, tool = compiler
    if kind == "msvc":
        batch = build_dir / "build.bat"
        batch.write_text(
            f'@echo off\r\ncall "{tool}" >nul\r\n'
            f'cl /nologo /std:c++17 /O2 /EHsc /utf-8 /c '
            f'/Fo:"{obj.name}" "{compile_input.name}"\r\n',
            encoding="utf-8")
        env = dict(os.environ)
        env["VSLANG"] = "1033"
        proc = subprocess.run(["cmd.exe", "/c", batch.name], cwd=build_dir,
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", env=env, timeout=120)
    else:
        proc = subprocess.run(
            [tool, "-std=c++17", "-O2", "-c", compile_input.name, "-o", obj.name],
            cwd=build_dir, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=120)
    output = (proc.stdout + proc.stderr).strip()
    try:
        build_rel = str(build_dir.relative_to(PROJECT_ROOT))
    except ValueError:
        build_rel = str(build_dir)
    return {
        "compiled": proc.returncode == 0 and obj.exists(),
        "returncode": proc.returncode,
        "compiler": kind,
        "output": output,
        "build_dir": build_rel,
    }


def find_compiler(choice: str) -> tuple[str, str | None]:
    if choice in ("auto", "msvc"):
        vcvars = find_vcvars()
        if vcvars:
            return "msvc", vcvars
        if choice == "msvc":
            raise FileNotFoundError("MSVC vcvars64.bat not found")
    gpp = shutil.which("g++")
    if gpp:
        return "g++", gpp
    raise FileNotFoundError("no compiler found: MSVC or g++")


def run_task(task: dict, args, llm, compiler: tuple[str, str | None]) -> dict:
    file_path = resolve_path(task["file"])
    source = file_path.read_bytes().decode("utf-8")
    parsed = parse_cpp(source)
    target = resolve_target(parsed, task["task"], task.get("target"))
    closure = dependency_closure(parsed, target.name, target.kind)
    context = build_smart_context(parsed, closure)

    kind = "type" if target.kind == "type" else "function"
    label_text = "Type and used symbols" if target.kind == "type" else \
        "Function and used symbols"
    signature = re.sub(r"\s+", " ", target.text.split("{", 1)[0]).strip()
    prompt = PROMPT_TEMPLATE.format(
        kind=kind, name=target.name, file=task["file"], task=task["task"],
        label=label_text, signature=signature, context=context.rstrip())

    run_dir = RESULTS_DIR / task["label"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

    start_line = source[:target.start].count("\n") + 1
    end_line = source[:target.end].count("\n") + 1
    result = {
        "label": task["label"],
        "file": task["file"],
        "task": task["task"],
        "target": {
            "name": target.name,
            "kind": target.kind,
            "lines": [start_line, end_line],
        },
        "file_bytes": len(source.encode("utf-8")),
        "file_lines": source.count("\n") + 1,
        "context_bytes": len(context.encode("utf-8")),
        "context_lines": context.count("\n") + 1,
        "direct_user_types": closure["direct_types"],
        "direct_user_functions": closure["direct_functions"],
        "included_types": closure["all_type_names"],
        "included_functions": closure["all_function_names"],
        "external_symbols": closure["external_symbols"],
        "prompt_bytes": len(prompt.encode("utf-8")),
        "prompt_chars": len(prompt),
    }

    if args.dry_run:
        result["compiled"] = None
        result["task_success"] = None
        print(f"[code-assistant] task={task['label']} target={target.kind}:{target.name} "
              f"context_bytes={result['context_bytes']} prompt_bytes={result['prompt_bytes']} "
              f"dry_run=1")
        return result

    llm.reset()
    started = time.perf_counter()
    response = llm.create_chat_completion(
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": prompt}],
        max_tokens=args.max_tokens, temperature=0.0, top_k=1,
        repeat_penalty=1.0, seed=42)
    seconds = time.perf_counter() - started
    text = response["choices"][0]["message"]["content"] or ""
    usage = response.get("usage", {}) or {}
    (run_dir / "response.txt").write_text(text, encoding="utf-8")

    code = extract_code_block(text)
    includes = code_includes(code)
    definition = extract_definition(code, target.name, target.kind)
    result.update({
        "seconds": seconds,
        "response_chars": len(text),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "response": text,
        "extracted_definition": definition,
        "include_lines": includes,
    })

    if definition is None:
        result.update({
            "changed": False,
            "includes_added": [],
            "compiled": False,
            "compile_output": "model response did not contain the target definition",
            "compiler": compiler[0],
            "task_success": False,
        })
        (run_dir / "result.json").write_text(json.dumps(result, indent=2),
                                             encoding="utf-8")
        print(f"[code-assistant] task={task['label']} target={target.kind}:{target.name} "
              f"seconds={seconds:.2f} prompt_bytes={result['prompt_bytes']} "
              f"prompt_tokens={result['prompt_tokens']} compile=FAIL extract=FAIL")
        return result

    replacement = definition.rstrip()
    patched = source[:target.start] + replacement + source[target.end:]
    patched, added = add_includes(patched, includes + required_includes(definition))
    changed = patched != source
    (run_dir / "patched").mkdir(exist_ok=True)
    patched_path = run_dir / "patched" / file_path.name
    patched_path.write_text(patched, encoding="utf-8")

    check = check_edit(task.get("check", "compile"), definition)
    compile_result = compile_patched(task["label"], file_path, patched, compiler)
    result.update({
        "changed": changed,
        "includes_added": added,
        "patched_file": str(patched_path.relative_to(PROJECT_ROOT)),
        "task_check": check,
        "compiled": compile_result["compiled"],
        "compile_returncode": compile_result["returncode"],
        "compiler": compile_result["compiler"],
        "compile_output": compile_result["output"],
        "compile_build_dir": compile_result["build_dir"],
        "task_success": bool(compile_result["compiled"] and check.get("ok", True)),
    })

    if args.apply and compile_result["compiled"]:
        file_path.write_bytes(patched.encode("utf-8"))
        result["applied"] = True

    (run_dir / "result.json").write_text(json.dumps(result, indent=2),
                                         encoding="utf-8")

    print(f"[code-assistant] task={task['label']} target={target.kind}:{target.name} "
          f"seconds={seconds:.2f} prompt_bytes={result['prompt_bytes']} "
          f"prompt_tokens={result['prompt_tokens']} "
          f"completion_tokens={result['completion_tokens']} "
          f"check={'ok' if check.get('ok', True) else 'fail'} "
          f"task_success={'yes' if result['task_success'] else 'no'}")
    if compile_result["compiled"]:
        print(f"[code-assistant] task={task['label']} compile: Compiled OK")
    else:
        print(f"[code-assistant] task={task['label']} compile: FAILED")
        for line in compile_result["output"].splitlines()[:20]:
            print(f"[code-assistant] error: {line}")
    return result


def build_llm(args):
    from llama_cpp import Llama
    return Llama(model_path=str(args.model), n_ctx=args.n_ctx,
                 n_threads=args.n_threads, n_threads_batch=args.n_threads,
                 n_batch=512, verbose=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="AST + LLM + compiler code assistant")
    parser.add_argument("file", nargs="?", help="C++ source file to edit")
    parser.add_argument("task", nargs="?", help="task text in natural language")
    parser.add_argument("--file", dest="file_opt", help="C++ source file to edit")
    parser.add_argument("--task", dest="task_opt", help="task text in natural language")
    parser.add_argument("--target", help="explicit function or type name")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="GGUF model path")
    parser.add_argument("--demo", action="store_true", help="run the three demo tasks")
    parser.add_argument("--dry-run", action="store_true", help="build prompts only")
    parser.add_argument("--apply", action="store_true", help="write a compiling edit in place")
    parser.add_argument("--compiler", choices=["auto", "msvc", "g++"], default="auto")
    parser.add_argument("--n-ctx", type=int, default=8192)
    parser.add_argument("--n-threads", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--out", default=str(RESULTS_DIR / "results.json"))
    parser.add_argument("--label", help="result directory label for a single task")
    args = parser.parse_args()

    file_arg = args.file_opt or args.file
    task_arg = args.task_opt or args.task
    if args.demo:
        tasks = [dict(task) for task in DEMO_TASKS]
    else:
        if not file_arg or not task_arg:
            parser.error("file and task are required unless --demo is used")
        label = args.label or "single"
        task = {"label": label, "file": file_arg, "task": task_arg}
        if args.target:
            task["target"] = args.target
        tasks = [task]

    for task in tasks:
        task["file"] = str(resolve_path(task["file"]).relative_to(PROJECT_ROOT)) \
            if resolve_path(task["file"]).is_relative_to(PROJECT_ROOT) else task["file"]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    compiler = find_compiler(args.compiler)
    llm = None
    load_seconds = 0.0
    if not args.dry_run:
        started = time.perf_counter()
        llm = build_llm(args)
        load_seconds = time.perf_counter() - started

    results = {
        "model": str(Path(args.model).resolve().relative_to(PROJECT_ROOT))
        if Path(args.model).resolve().is_relative_to(PROJECT_ROOT) else args.model,
        "model_type": "Qwen2.5-3B-Instruct Q4_K_M via llama.cpp (local CPU)",
        "graph_gpt_code_capable": False,
        "compiler": compiler[0],
        "model_load_seconds": load_seconds,
        "n_ctx": args.n_ctx,
        "n_threads": args.n_threads,
        "max_tokens": args.max_tokens,
        "tasks": [],
    }
    for task in tasks:
        results["tasks"].append(run_task(task, args, llm, compiler))

    totals = {
        "tasks": len(results["tasks"]),
        "compiled": sum(1 for task in results["tasks"] if task.get("compiled")),
        "task_success": sum(1 for task in results["tasks"] if task.get("task_success")),
        "seconds": sum(task.get("seconds", 0.0) for task in results["tasks"]),
        "median_seconds": None,
    }
    timings = sorted(task["seconds"] for task in results["tasks"] if "seconds" in task)
    if timings:
        totals["median_seconds"] = timings[len(timings) // 2]
    results["totals"] = totals

    out_path = resolve_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[code-assistant] results={out_path} tasks={totals['tasks']} "
          f"compiled={totals['compiled']} task_success={totals['task_success']} "
          f"model_load_s={load_seconds:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
