#!/usr/bin/env python3
"""AST and compiler bridge for the SCC CALL_TOOL circuit.

The parser and compiler loop already exist in this repository:
  src/python/experiments/cpp_ast.py  (top-level function/type parser)
  code_assistant.py                  (MSVC/g++ discovery and compile check)
This file only exposes them as line-oriented key=value output for C++.

Commands:
  find       locate a function/type and return byte offsets for the body brace
  compile    compile the patched header or source with the existing checker
  check-log  verify that the function's first body statement is the SCC log
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python" / "experiments"))
sys.path.insert(0, str(ROOT))

from cpp_ast import (Definition, build_smart_context, dependency_closure,  # noqa: E402
                     parse_cpp, sanitize)
from code_assistant import compile_patched, find_compiler  # noqa: E402


def resolve_file(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (ROOT / path)


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def read_source(path: Path) -> str:
    # Keep CRLF bytes intact: byte offsets returned to C++ must match the file.
    return path.read_bytes().decode("utf-8")


def byte_offset(source: str, position: int) -> int:
    return len(source[:position].encode("utf-8"))


def find_definition(source: str, target: str) -> Definition:
    parsed = parse_cpp(source)
    for definition in parsed.definitions:
        if definition.name == target and definition.kind == "function":
            return definition
    for definition in parsed.definitions:
        if definition.name == target and definition.kind == "type":
            return definition
    raise KeyError(f"definition not found: {target}")


def find_body_start(source: str, definition: Definition) -> int | None:
    if definition.kind != "function":
        return None
    brace = sanitize(source).find("{", definition.start, definition.end)
    if brace < 0:
        return None
    return brace


def has_log_statement(source: str, definition: Definition) -> bool:
    brace = find_body_start(source, definition)
    if brace is None:
        return False
    body = source[brace + 1:definition.end - 1].lstrip()
    marker = f'std::fprintf(stderr, "{definition.name} nodes='
    return body.startswith(marker)


def command_find(args) -> int:
    path = resolve_file(args.file)
    source = read_source(path)
    definition = find_definition(source, args.target)
    parsed = parse_cpp(source)
    closure = dependency_closure(parsed, definition.name, definition.kind)
    context = build_smart_context(parsed, closure)
    brace = find_body_start(source, definition)
    print("ok=1")
    print(f"file={display_path(path)}")
    print(f"target={definition.name}")
    print(f"kind={definition.kind}")
    print(f"start={byte_offset(source, definition.start)}")
    print(f"end={byte_offset(source, definition.end)}")
    print(f"body_open={byte_offset(source, brace) if brace is not None else -1}")
    print(f"has_log={'1' if has_log_statement(source, definition) else '0'}")
    print(f"has_cstdio={'1' if ('#include <cstdio>' in source or '#include <stdio.h>' in source) else '0'}")
    print(f"context_bytes={len(context.encode('utf-8'))}")
    print("closure=" + ",".join(d.name for d in closure["selected"]))
    return 0


def command_compile(args) -> int:
    file_arg = Path(args.file)
    path = resolve_file(args.file)
    source = read_source(path)
    compiler = find_compiler("auto")
    result = compile_patched(
        args.label,
        path,
        source,
        compiler,
        results_dir=ROOT / "results" / "scc" / "code",
    )
    print("ok=1")
    print(f"file={file_arg.as_posix()}")
    print(f"compiled={'1' if result['compiled'] else '0'}")
    print(f"returncode={result['returncode']}")
    print(f"compiler={result['compiler']}")
    print(f"build_dir={result['build_dir']}")
    print("output_begin")
    print(result["output"])
    print("output_end")
    return 0


def command_check_log(args) -> int:
    path = resolve_file(args.file)
    source = read_source(path)
    definition = find_definition(source, args.target)
    print("ok=1")
    print(f"file={display_path(path)}")
    print(f"target={definition.name}")
    print(f"has_log={'1' if has_log_statement(source, definition) else '0'}")
    return 0


def build_parser():
    import argparse

    parser = argparse.ArgumentParser(description="SCC AST/compiler bridge")
    sub = parser.add_subparsers(dest="command", required=True)

    find = sub.add_parser("find")
    find.add_argument("--file", required=True)
    find.add_argument("--target", required=True)
    find.set_defaults(func=command_find)

    compile_cmd = sub.add_parser("compile")
    compile_cmd.add_argument("--file", required=True)
    compile_cmd.add_argument("--label", required=True)
    compile_cmd.set_defaults(func=command_compile)

    check = sub.add_parser("check-log")
    check.add_argument("--file", required=True)
    check.add_argument("--target", required=True)
    check.set_defaults(func=command_check_log)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.func(args)
    except Exception as exc:  # keep C++ CALL_TOOL failures parseable
        print("ok=0")
        print(f"error={type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
