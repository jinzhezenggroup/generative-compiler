#!/usr/bin/env python3
"""Verify compiler package dependency directions and repository invariants.

Enforces three structural contracts adapted from GenerativeQC's compiler
boundary audits:

1. ``generative_compiler.common`` must stay strictly layer-0 (no imports from
   ``tensor``, ``array_api``, ``torch_fx``, ``mlip``, ``torch``, ``pyscf``, or
   ``cupy``).
2. Importing ``generative_compiler`` and ``generative_compiler.rules`` must
   remain lightweight (no eager imports of ``torch``, ``pyscf``, or ``cupy``).
3. No extra tracked Markdown documentation exists outside ``README.md`` (Sphinx
   documentation uses pure reStructuredText ``.rst``).
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMON_DIR = ROOT / "python" / "generative_compiler" / "common"
FORBIDDEN_COMMON_IMPORTS = frozenset(
    {
        "generative_compiler.tensor",
        "generative_compiler.array_api",
        "generative_compiler.torch_fx",
        "generative_compiler.mlip",
        "torch",
        "pyscf",
        "cupy",
    }
)


def _check_common_imports() -> list[str]:
    errors: list[str] = []
    for path in sorted(COMMON_DIR.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.level == 0:
                    targets = [node.module]
                elif node.level == 2:
                    # Relative import reaching sibling subpackage of generative_compiler
                    targets = [f"generative_compiler.{node.module}"]
            for target in targets:
                for forbidden in FORBIDDEN_COMMON_IMPORTS:
                    if target == forbidden or target.startswith(f"{forbidden}."):
                        errors.append(
                            f"{rel}:{node.lineno}: common must not import {target!r}"
                        )
    return errors


def _check_lightweight_import() -> list[str]:
    code = (
        "import sys\n"
        "import generative_compiler\n"
        "import generative_compiler.rules\n"
        "bad = [m for m in ('torch', 'pyscf', 'cupy') if m in sys.modules]\n"
        "assert not bad, f'unexpected heavy imports on package import: {bad}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={"PYTHONPATH": str(ROOT / "python")},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0:
        return [f"lightweight import check failed: {proc.stderr.strip()}"]
    return []


def _check_markdown_policy() -> list[str]:
    out = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    tracked = [entry.decode("utf-8") for entry in out.split(b"\x00") if entry]
    extra_md = [p for p in tracked if p.lower().endswith(".md") and p != "README.md"]
    if extra_md:
        return [
            f"unexpected Markdown file outside README.md: {p}" for p in sorted(extra_md)
        ]
    return []


def main() -> int:
    errors = [
        *_check_common_imports(),
        *_check_lightweight_import(),
        *_check_markdown_policy(),
    ]
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
