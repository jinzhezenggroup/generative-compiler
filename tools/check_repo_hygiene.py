#!/usr/bin/env python3
"""Check tracked repository files for machine-local paths and raw GPU UUIDs.

Adapted from GenerativeQC's repository-hygiene gate to keep tracked source
files, tests, documentation, manifests, and archives environment-neutral:

1. Rejects machine-local home directory paths (``/home/<user>/``,
   ``/Users/<user>/``, and ``<Drive>:\\Users\\<user>\\``) unless using a
   generic documentation placeholder username.
2. Rejects raw NVIDIA GPU hardware UUIDs (``GPU-<hex>-...``) other than
   synthetic zero-prefix test placeholders (``GPU-00000000-0000-0000-0000-...``).
"""

from __future__ import annotations

import argparse
import gzip
import lzma
import re
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]

PLACEHOLDER_USERS = frozenset(
    {
        "alice",
        "bob",
        "ci",
        "dev",
        "example",
        "name",
        "owner",
        "private",
        "runner",
        "someone",
        "test",
        "user",
        "username",
        "you",
        "yourname",
    }
)

MAX_DECOMPRESSED_BYTES = 32 * 1024 * 1024

POSIX_HOME_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:home|Users)/([A-Za-z0-9._-]+)/")
WINDOWS_HOME_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:\\{1,2}Users\\{1,2}([A-Za-z0-9._-]+)\\{1,2}"
)
RAW_GPU_UUID_RE = re.compile(
    r"\bGPU-(?!00000000-0000-0000-0000-)"
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)


@dataclass(frozen=True)
class Finding:
    """Single repository-hygiene violation in a tracked file or archive member."""

    location: str
    line: int
    rule: str
    match: str


def _scan_text(location: str, text: str) -> list[Finding]:
    findings: list[Finding] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for regex, rule in (
            (POSIX_HOME_RE, "local-home-path"),
            (WINDOWS_HOME_RE, "local-home-path"),
        ):
            for hit in regex.finditer(line):
                user = hit.group(1).lower()
                if user in PLACEHOLDER_USERS:
                    continue
                findings.append(Finding(location, line_no, rule, hit.group(0)))
        for hit in RAW_GPU_UUID_RE.finditer(line):
            findings.append(Finding(location, line_no, "raw-gpu-uuid", hit.group(0)))
    return findings


def _scan_bytes(location: str, data: bytes) -> list[Finding]:
    if b"\x00" in data[:8192]:
        return []
    return _scan_text(location, data.decode("utf-8", errors="replace"))


def _scan_path(rel_path: str, full_path: Path) -> list[Finding]:
    if not full_path.is_file():
        return []
    lower = rel_path.lower()
    if lower.endswith((".tar.gz", ".tgz", ".tar.xz")):
        findings: list[Finding] = []
        mode = "r:xz" if lower.endswith(".tar.xz") else "r:gz"
        with tarfile.open(full_path, mode) as tf:
            for member in tf.getmembers():
                if not member.isfile() or member.size > MAX_DECOMPRESSED_BYTES:
                    continue
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                findings.extend(
                    _scan_bytes(
                        f"{rel_path}:{member.name}",
                        extracted.read(MAX_DECOMPRESSED_BYTES),
                    )
                )
        return findings
    if lower.endswith(".gz"):
        with gzip.open(full_path, "rb") as fh:
            return _scan_bytes(rel_path, fh.read(MAX_DECOMPRESSED_BYTES))
    if lower.endswith(".xz"):
        with lzma.open(full_path, "rb") as fh:
            return _scan_bytes(rel_path, fh.read(MAX_DECOMPRESSED_BYTES))
    with open(full_path, "rb") as fh:
        return _scan_bytes(rel_path, fh.read())


def _git_tracked_files(root: Path) -> list[str]:
    out = subprocess.check_output(
        ["git", "ls-files", "-z"],
        cwd=root,
    )
    return [entry.decode("utf-8") for entry in out.split(b"\x00") if entry]


def check_files(paths: Iterable[str], root: Path = ROOT) -> list[Finding]:
    """Scan all specified relative paths for hygiene violations."""
    findings: list[Finding] = []
    for rel in paths:
        norm = Path(rel).as_posix()
        findings.extend(_scan_path(norm, root / norm))
    return findings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Relative file paths to inspect")
    args = parser.parse_args(argv)
    targets = args.paths if args.paths else _git_tracked_files(ROOT)
    findings = check_files(targets, ROOT)
    if findings:
        for f in findings:
            print(f"{f.location}:{f.line}: [{f.rule}] {f.match}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
