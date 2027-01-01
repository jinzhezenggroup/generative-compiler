"""Canonical hashes and atomic publication shared with local profiles (#136).

These are the original profile helpers: moving ownership does not change the
JSON encoding, durability guarantees, or toolchain/cache compatibility policy.
"""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import typing
from pathlib import Path


def canonical_hash(value: typing.Any) -> str:
    """Hash portable JSON with no non-finite numbers or path-dependent encoding."""
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


_HEX_LOWER = frozenset("0123456789abcdef")


def is_sha256_digest(value: typing.Any) -> bool:
    """Return True when ``value`` is a lowercase 64-hex-character SHA-256 digest."""
    return (
        type(value) is str and len(value) == 64 and all(c in _HEX_LOWER for c in value)
    )


def validate_sha256_digest(
    value: typing.Any,
    label: str,
    *,
    optional: bool = False,
    suffix: str = "",
) -> str | None:
    """Validate that ``value`` is a lowercase SHA-256 hex digest (or None when optional)."""
    if value is None and optional:
        return None
    if not is_sha256_digest(value):
        raise ValueError(f"{label} must be a SHA-256 digest{suffix}")
    return value


# Process-local stat-validated SHA-256 cache avoids re-hashing unchanged files
# across multi-hundred-profile code generation while immediately invalidating
# on any write, truncation, or atomic replacement.
_FILE_HASH_CACHE: dict[Path, tuple[tuple[int, int, int, int, int], str]] = {}


# Files modified within this window may share a coarse kernel filesystem
# timestamp tick (e.g. 4 ms on Linux ext4/tmpfs) with a subsequent same-size
# overwrite; never serve a cached digest for racily recent files.
_RACY_STAT_WINDOW_NS = 100_000_000  # 100 ms


def file_hash(path: Path) -> str:
    """Stream binary hashes without retaining a complete CUDA library in RAM."""
    resolved = path if isinstance(path, Path) else Path(path)
    st = os.stat(resolved)
    signature = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    latest_ns = max(st.st_mtime_ns, st.st_ctime_ns)
    racy = abs(time.time_ns() - latest_ns) < _RACY_STAT_WINDOW_NS
    if not racy:
        cached = _FILE_HASH_CACHE.get(resolved)
        if cached is not None and cached[0] == signature:
            return cached[1]
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    result = digest.hexdigest()
    if not racy:
        _FILE_HASH_CACHE[resolved] = (signature, result)
    else:
        _FILE_HASH_CACHE.pop(resolved, None)
    return result


def find_nvcc() -> Path | None:
    """Find a requested toolkit without guessing a different compiler version."""
    # An explicit but unavailable compiler/root must not silently select a
    # different toolkit from PATH. Root aliases support non-system installs.
    candidates = [
        os.environ.get("GENERATIVE_COMPILER_NVCC"),
        os.environ.get("GENERATIVEQC_NVCC"),
        os.environ.get("CUDACXX"),
    ]
    candidates.extend(
        str(Path(root).expanduser() / "bin/nvcc") if root else None
        for root in (
            os.environ.get("CUDAToolkit_ROOT"),
            os.environ.get("CUDA_PATH"),
            os.environ.get("CUDA_HOME"),
        )
    )
    candidates.append("nvcc")
    for candidate in candidates:
        if candidate:
            resolved = shutil.which(str(Path(candidate).expanduser()))
            return Path(resolved).resolve() if resolved else None
    return None


def toolchain_identity(nvcc: Path) -> dict:
    """Record the exact compiler/assembler versions that generated the binary."""
    result = {}
    for name in ("nvcc", "ptxas"):
        output = subprocess.run(
            [str(nvcc.with_name(name)), "--version"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        result[name] = (output.stdout + output.stderr).strip()
    return result


def atomic_json(path: Path, payload: dict) -> None:
    """Publish a complete file with same-filesystem replacement and fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
