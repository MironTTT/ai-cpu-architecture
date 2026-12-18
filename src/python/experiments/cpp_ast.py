"""Minimal C++ function/type parser for the AST-navigation experiment.

The project has no third-party parser dependency, so this module uses a small
lexer for comments and literals plus top-level brace matching. It recognizes
top-level function and type definitions, builds a symbol table, and extracts
the transitive closure of user-defined types and functions used by a target
function. It is not a general C++ parser; it covers the style used in
src/cpp/graph.h and evolve.cpp.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

IDENT_RE = re.compile(r"[A-Za-z_]\w*")
TYPE_HEAD_RE = re.compile(r"\b(?:class|struct|enum(?:\s+class)?|union)\s+([A-Za-z_]\w*)")
FUNC_NAME_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
INCLUDE_RE = re.compile(r'^\s*#include\s+[<"][^>"]+[>"]', re.M)


@dataclass
class Definition:
    kind: str          # "function" | "type"
    name: str
    start: int
    end: int
    text: str


@dataclass
class ParseResult:
    source: str
    definitions: list[Definition]
    includes: list[str] = field(default_factory=list)

    @property
    def types(self) -> dict[str, Definition]:
        return {d.name: d for d in self.definitions if d.kind == "type"}

    @property
    def functions(self) -> dict[str, Definition]:
        return {d.name: d for d in self.definitions if d.kind == "function"}

    def find_function(self, name: str) -> Definition:
        for d in self.definitions:
            if d.kind == "function" and d.name == name:
                return d
        raise KeyError(f"function not found: {name}")

    def find_type(self, name: str) -> Definition:
        for d in self.definitions:
            if d.kind == "type" and d.name == name:
                return d
        raise KeyError(f"type not found: {name}")


def sanitize(source: str) -> str:
    """Replace comments and string/char literals with spaces, preserving offsets."""
    out = list(source)
    i = 0
    n = len(source)
    while i < n:
        if source.startswith("//", i):
            j = source.find("\n", i)
            if j < 0:
                j = n
            for k in range(i, j):
                out[k] = " "
            i = j
        elif source.startswith("/*", i):
            j = source.find("*/", i + 2)
            j = n if j < 0 else j + 2
            for k in range(i, min(j, n)):
                if out[k] not in "\r\n":
                    out[k] = " "
            i = j
        elif source[i] in ('"', "'", "`"):
            quote = source[i]
            j = i + 1
            while j < n:
                if source[j] == "\\":
                    j += 2
                    continue
                if source[j] == quote:
                    j += 1
                    break
                if source[j] == "\n" and quote != "`":
                    break
                j += 1
            for k in range(i, min(j, n)):
                if out[k] not in "\r\n":
                    out[k] = " "
            i = j
        elif source[i] == "R" and i + 1 < n and source[i + 1] == '"':
            # Raw string literal: skip to )"
            j = source.find(')"', i + 2)
            j = n if j < 0 else j + 2
            for k in range(i, min(j, n)):
                if out[k] not in "\r\n":
                    out[k] = " "
            i = j
        else:
            i += 1
    return "".join(out)


def match_brace(clean: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(clean)):
        if clean[i] == "{":
            depth += 1
        elif clean[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("unbalanced braces")


def _trim_head_start(head: str) -> int:
    """Skip blank lines, comment-only lines, and preprocessor lines."""
    pos = 0
    for line in head.splitlines(keepends=True):
        s = line.lstrip("\ufeff").strip()
        if s and not s.startswith("#"):
            break
        pos += len(line)
    return pos


def parse_cpp(source: str) -> ParseResult:
    clean = sanitize(source)
    defs: list[Definition] = []
    i = 0
    n = len(clean)
    delim = 0
    while i < n:
        c = clean[i]
        if c == "{":
            close = match_brace(clean, i)
            head = clean[delim:i]
            head_start = delim + _trim_head_start(head)
            kind = ""
            name = ""
            type_match = TYPE_HEAD_RE.search(head)
            func_match = FUNC_NAME_RE.search(head)
            if type_match and (not func_match or type_match.start() < func_match.start()):
                kind = "type"
                name = type_match.group(1)
            elif func_match:
                kind = "function"
                name = func_match.group(1)
            if kind:
                end = close + 1
                if kind == "type" and end < n and clean[end] == ";":
                    end += 1
                defs.append(Definition(kind=kind, name=name, start=head_start,
                                       end=end, text=source[head_start:end]))
            i = close + 1
            delim = i
        elif c == ";":
            delim = i + 1
            i += 1
        elif c == "}":
            delim = i + 1
            i += 1
        else:
            i += 1
    includes = INCLUDE_RE.findall(source)
    return ParseResult(source=source, definitions=defs, includes=includes)


def _identifiers(text: str) -> set[str]:
    return set(IDENT_RE.findall(sanitize(text)))


def dependency_closure(parsed: ParseResult, target_name: str, kind: str = "function") -> dict:
    """Transitive user-defined types/functions used by a function or type."""
    if kind == "type":
        target = parsed.find_type(target_name)
    elif kind == "function":
        target = parsed.find_function(target_name)
    else:
        raise ValueError(f"unknown definition kind: {kind}")
    types = parsed.types
    funcs = parsed.functions
    type_names = set(types)
    func_names = set(funcs)

    selected: dict[tuple[str, str], Definition] = {}
    queue: list[Definition] = [target]
    selected[("function", target.name)] = target
    while queue:
        current = queue.pop()
        ids = _identifiers(current.text)
        for name in sorted(ids & type_names):
            key = ("type", name)
            if key not in selected:
                selected[key] = types[name]
                queue.append(types[name])
        for name in sorted(ids & func_names):
            if current.kind == "function" and name == current.name:
                continue
            key = ("function", name)
            if key not in selected:
                selected[key] = funcs[name]
                queue.append(funcs[name])

    direct_ids = _identifiers(target.text)
    skip_type = {target_name} if kind == "type" else set()
    skip_func = {target_name} if kind == "function" else set()
    direct_types = sorted((direct_ids & type_names) - skip_type)
    direct_funcs = sorted((direct_ids & func_names) - skip_func)
    externals = sorted(set(re.findall(r"std::[A-Za-z_]\w*", target.text)))
    for token in ("int8_t", "uint8_t", "int32_t", "int64_t", "uint64_t",
                  "size_t", "uint32_t", "int16_t", "uint16_t", "float", "double"):
        if re.search(r"\b" + token + r"\b", target.text):
            externals.append(token)
    externals = sorted(set(externals))

    ordered = sorted(selected.values(), key=lambda d: d.start)
    return {
        "target": target,
        "selected": ordered,
        "direct_types": direct_types,
        "direct_functions": direct_funcs,
        "external_symbols": externals,
        "all_type_names": sorted(k[1] for k in selected if k[0] == "type"),
        "all_function_names": sorted(k[1] for k in selected if k[0] == "function"),
    }


def build_smart_context(parsed: ParseResult, closure: dict) -> str:
    """Includes plus only the target function and its dependency closure."""
    parts: list[str] = []
    if parsed.includes:
        parts.append("\n".join(parsed.includes))
    target = closure["target"]
    for d in closure["selected"]:
        if d is target:
            continue
        label = "used type" if d.kind == "type" else "used function"
        parts.append(f"// {label}: {d.name}\n{d.text}")
    parts.append(f"// target {target.kind}: {target.name}\n{target.text}")
    return "\n\n".join(parts) + "\n"
