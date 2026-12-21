#!/usr/bin/env python
r"""Root entry point for Text-to-Concept (wraps diffgraph.translate_cli)."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _ensure_runtime() -> None:
    """Re-exec under .venv when torch is missing."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    if importlib.util.find_spec("torch") is not None:
        return
    venv = ROOT / ".venv" / "Scripts" / "python.exe"
    if venv.exists() and Path(sys.executable).resolve() != venv.resolve():
        print(f"[cli] torch not found, restarting via {venv}", file=sys.stderr)
        os.execv(str(venv), [str(venv), *sys.argv])
    raise SystemExit(
        "torch is required: run .\\.venv\\Scripts\\python.exe cli.py ... "
        "or install torch in the current interpreter"
    )


def main() -> int:
    _ensure_runtime()
    sys.path.insert(0, str(ROOT / "src" / "python"))
    from diffgraph.translate_cli import main as cli_main

    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
