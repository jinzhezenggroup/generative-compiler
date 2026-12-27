#!/usr/bin/env python3
"""Verify wheel JIT asset completeness and transitive local header closure.

Checks ``[tool.hatch.build.targets.wheel.force-include]`` in ``pyproject.toml``
so that every packaged native directory or file exists, maps to its canonical
``generative_compiler/assets/...`` destination, and includes the complete
transitive closure of local ``#include "..."`` headers across ``include/`` and
``src/``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)
NATIVE_SUFFIXES = (".h", ".hpp", ".hh", ".hxx", ".cuh", ".cu", ".c", ".cc", ".cpp")


def _covered_files(root: Path, force_include: dict[str, str]) -> set[Path]:
    covered: set[Path] = set()
    for src_rel in force_include:
        src_path = (root / src_rel).resolve()
        if src_path.is_file():
            covered.add(src_path)
        elif src_path.is_dir():
            for item in src_path.rglob("*"):
                if item.is_file():
                    covered.add(item.resolve())
    return covered


def audit_wheel_jit_assets(root: Path = ROOT) -> dict[str, object]:
    """Validate all wheel force-include entries and their local header closure."""
    pyproject = root / "pyproject.toml"
    config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    force_include: dict[str, str] = dict(
        config["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    )

    errors: list[str] = []
    include_roots = (root / "src", root / "include")

    for src_rel, dst_rel in force_include.items():
        src_path = root / src_rel
        if not src_path.exists():
            errors.append(f"missing source path in force-include: {src_rel}")
            continue
        expected_dst = f"generative_compiler/assets/{src_rel}"
        if dst_rel != expected_dst:
            errors.append(
                f"non-canonical wheel destination for {src_rel}: "
                f"got {dst_rel!r}, expected {expected_dst!r}"
            )

    covered = _covered_files(root, force_include)
    pending = sorted(p for p in covered if p.suffix in NATIVE_SUFFIXES)
    seen: set[Path] = set()
    checked_native_files = 0

    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        checked_native_files += 1
        current_rel = current.relative_to(root).as_posix()
        text = current.read_text(encoding="utf-8", errors="replace")
        for include_name in INCLUDE_RE.findall(text):
            resolved: Path | None = None
            for base in (current.parent, *include_roots):
                candidate = (base / include_name).resolve()
                if candidate.is_file():
                    try:
                        candidate.relative_to(root)
                    except ValueError:
                        continue
                    resolved = candidate
                    break
            if resolved is None:
                continue
            if resolved not in covered:
                resolved_rel = resolved.relative_to(root).as_posix()
                errors.append(
                    f"missing transitive wheel header: {current_rel} includes "
                    f"{resolved_rel}, which is not covered by wheel force-include"
                )
            elif resolved not in seen:
                pending.append(resolved)

    return {
        "force_include_entries": len(force_include),
        "covered_files": len(covered),
        "checked_native_files": checked_native_files,
        "errors": errors,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print JSON summary")
    args = parser.parse_args(argv)
    report = audit_wheel_jit_assets(ROOT)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    errors = report["errors"]
    assert isinstance(errors, list)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
