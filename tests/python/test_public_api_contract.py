"""Public API SemVer contract tests and ``tensor/`` shim deprecation checks.

This suite protects downstream consumers against accidental breaking changes
across the 8 canonical public packages:

- ``generative_compiler``
- ``generative_compiler.ir``
- ``generative_compiler.ad``
- ``generative_compiler.opt``
- ``generative_compiler.low_ir``
- ``generative_compiler.backends``
- ``generative_compiler.rules``
- ``generative_compiler.array_api``

Contract guarantees:
1. Every symbol snapshotted in ``tests/python/public_api_snapshot.json`` must
   remain exported in the package's ``__all__`` and resolvable/importable.
   Additive exports (new symbols added to ``__all__`` in minor releases) are
   explicitly allowed so parallel PRs never collide with this snapshot.
2. Every snapshotted callable signature must remain SemVer backwards-compatible:
   no previously existing parameter may be removed or renamed (unless absorbed
   by ``**kwargs``), no previously optional parameter may become required, and
   any newly added parameter must provide a default or be ``*args``/``**kwargs``.
3. Every entry in ``LEGACY_TENSOR_SHIM_REDIRECTS`` must correspond to an
   existing shim file with an importable canonical target, and
   ``warn_legacy_tensor_shim`` must remain silent by default while warning when
   ``GENERATIVE_COMPILER_WARN_DEPRECATED=1`` or ``force=True``.

How to intentionally regenerate ``tests/python/public_api_snapshot.json`` on a
minor or major version bump::

    PYTHONPATH=python python3 tests/python/test_public_api_contract.py --update
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import subprocess
import sys
import typing
import warnings
from pathlib import Path
from typing import Any

import pytest
from generative_compiler.tensor._shim_deprecation import (
    LEGACY_TENSOR_SHIM_REDIRECTS,
    SHIM_DEPRECATION_ENV_VAR,
    SHIM_DEPRECATION_VERSION,
    SHIM_REMOVAL_VERSION,
    warn_legacy_tensor_shim,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
SNAPSHOT_PATH = Path(__file__).resolve().with_name("public_api_snapshot.json")
SNAPSHOT_SCHEMA_VERSION = 1

CANONICAL_PUBLIC_PACKAGES: tuple[str, ...] = (
    "generative_compiler",
    "generative_compiler.ir",
    "generative_compiler.ad",
    "generative_compiler.opt",
    "generative_compiler.low_ir",
    "generative_compiler.backends",
    "generative_compiler.rules",
    "generative_compiler.array_api",
)

_CANONICAL_LAYER_PREFIXES: tuple[str, ...] = (
    "generative_compiler.ir.",
    "generative_compiler.ad.",
    "generative_compiler.opt.",
    "generative_compiler.low_ir.",
    "generative_compiler.backends.",
)

_POSITIONAL_KINDS = frozenset({"POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD"})
_KEYWORD_KINDS = frozenset({"POSITIONAL_OR_KEYWORD", "KEYWORD_ONLY"})
_VAR_KINDS = frozenset({"VAR_POSITIONAL", "VAR_KEYWORD"})


def _resolve_exported_symbol(pkg_mod: Any, pkg_name: str, symbol: str) -> Any:
    """Resolve an ``__all__`` symbol, falling back to submodule import if lazy."""
    try:
        return getattr(pkg_mod, symbol)
    except AttributeError:
        return importlib.import_module(f"{pkg_name}.{symbol}")


def _extract_signature_params(obj: object) -> list[dict[str, Any]] | None:
    """Return serializable parameter descriptors for an inspectable callable.

    Excludes non-callable constants, typing aliases (such as ``Literal[...]``),
    and builtin types without inspectable signatures (such as plain
    ``ValueError`` subclasses).
    """
    if not callable(obj) or typing.get_origin(obj) is not None:
        return None
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    return [
        {
            "name": param.name,
            "kind": param.kind.name,
            "has_default": param.default is not inspect.Parameter.empty,
        }
        for param in sig.parameters.values()
    ]


def build_public_api_snapshot() -> dict[str, Any]:
    """Inspect all canonical public packages and build a fresh snapshot dict."""
    packages_data: dict[str, Any] = {}
    for pkg_name in CANONICAL_PUBLIC_PACKAGES:
        mod = importlib.import_module(pkg_name)
        exports = sorted(set(getattr(mod, "__all__", ())))
        signatures: dict[str, list[dict[str, Any]]] = {}
        for symbol in exports:
            obj = _resolve_exported_symbol(mod, pkg_name, symbol)
            params = _extract_signature_params(obj)
            if params is not None:
                signatures[symbol] = params
        packages_data[pkg_name] = {
            "exports": exports,
            "signatures": signatures,
        }
    return {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "packages": packages_data,
    }


def write_public_api_snapshot(path: Path = SNAPSHOT_PATH) -> dict[str, Any]:
    """Regenerate ``public_api_snapshot.json`` on disk (use on version bumps)."""
    snapshot = build_public_api_snapshot()
    path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    return snapshot


def _load_snapshot() -> dict[str, Any]:
    assert SNAPSHOT_PATH.is_file(), (
        f"Missing API snapshot at {SNAPSHOT_PATH}. "
        "Regenerate with: PYTHONPATH=python python3 "
        "tests/python/test_public_api_contract.py --update"
    )
    return json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))


def _check_signature_compat(
    qualname: str,
    old_params: list[dict[str, Any]],
    new_params: list[dict[str, Any]],
) -> list[str]:
    """Return a list of SemVer-breaking signature violations, if any."""
    violations: list[str] = []

    old_by_name = {p["name"]: p for p in old_params}
    new_by_name = {p["name"]: p for p in new_params}
    old_pos = [p for p in old_params if p["kind"] in _POSITIONAL_KINDS]
    new_pos = [p for p in new_params if p["kind"] in _POSITIONAL_KINDS]

    old_has_var_pos = any(p["kind"] == "VAR_POSITIONAL" for p in old_params)
    new_has_var_pos = any(p["kind"] == "VAR_POSITIONAL" for p in new_params)
    old_has_var_kw = any(p["kind"] == "VAR_KEYWORD" for p in old_params)
    new_has_var_kw = any(p["kind"] == "VAR_KEYWORD" for p in new_params)

    # 1. Variadic capabilities cannot be dropped.
    if old_has_var_pos and not new_has_var_pos:
        violations.append(f"{qualname}: removed *args (VAR_POSITIONAL) parameter")
    if old_has_var_kw and not new_has_var_kw:
        violations.append(f"{qualname}: removed **kwargs (VAR_KEYWORD) parameter")

    # 2. Positional callers must remain valid at every previously accepted slot.
    for idx, old_p in enumerate(old_pos):
        if idx < len(new_pos):
            new_p = new_pos[idx]
            if (
                old_p["kind"] == "POSITIONAL_OR_KEYWORD"
                and new_p["name"] != old_p["name"]
                and not new_has_var_kw
            ):
                violations.append(
                    f"{qualname}: positional parameter #{idx} renamed from "
                    f"{old_p['name']!r} to {new_p['name']!r}"
                )
            if old_p["has_default"] and not new_p["has_default"]:
                violations.append(
                    f"{qualname}: optional positional parameter {old_p['name']!r} "
                    f"(slot #{idx}) became required"
                )
        elif not new_has_var_pos:
            violations.append(
                f"{qualname}: positional parameter #{idx} ({old_p['name']!r}) "
                "was removed without *args"
            )

    # 3. Keyword callers must remain valid for every previously named parameter.
    for old_p in old_params:
        if old_p["kind"] not in _KEYWORD_KINDS:
            continue
        name = old_p["name"]
        if name not in new_by_name:
            if not new_has_var_kw:
                violations.append(
                    f"{qualname}: parameter {name!r} was removed or renamed "
                    "without **kwargs"
                )
            continue
        new_p = new_by_name[name]
        if new_p["kind"] == "POSITIONAL_ONLY" and not new_has_var_kw:
            violations.append(
                f"{qualname}: keyword-accepting parameter {name!r} became "
                "POSITIONAL_ONLY without **kwargs"
            )
        if (
            old_p["kind"] == "POSITIONAL_OR_KEYWORD"
            and new_p["kind"] == "KEYWORD_ONLY"
            and not new_has_var_pos
        ):
            violations.append(
                f"{qualname}: positional parameter {name!r} became "
                "KEYWORD_ONLY without *args"
            )
        if old_p["has_default"] and not new_p["has_default"]:
            violations.append(
                f"{qualname}: optional parameter {name!r} became required"
            )

    # 4. Any newly added parameter must be optional or variadic.
    for new_p in new_params:
        if new_p["name"] in old_by_name:
            continue
        if new_p["kind"] in _VAR_KINDS:
            continue
        if not new_p["has_default"]:
            violations.append(
                f"{qualname}: newly added parameter {new_p['name']!r} "
                f"({new_p['kind']}) must have a default value"
            )

    return violations


def test_snapshot_covers_all_canonical_packages() -> None:
    snapshot = _load_snapshot()
    assert snapshot.get("schema_version") == SNAPSHOT_SCHEMA_VERSION
    packages = snapshot.get("packages")
    assert isinstance(packages, dict)
    assert set(CANONICAL_PUBLIC_PACKAGES).issubset(set(packages))


@pytest.mark.parametrize("pkg_name", CANONICAL_PUBLIC_PACKAGES)
def test_public_exports_are_backwards_compatible(pkg_name: str) -> None:
    snapshot = _load_snapshot()
    snap_exports: list[str] = snapshot["packages"][pkg_name]["exports"]

    mod = importlib.import_module(pkg_name)
    live_exports = set(getattr(mod, "__all__", ()))
    snap_set = set(snap_exports)

    # SemVer minor allows additive exports; only removals/renames are breaking.
    missing_from_all = sorted(snap_set - live_exports)
    assert not missing_from_all, (
        f"{pkg_name}.__all__ is missing snapshotted public symbols: {missing_from_all}"
    )

    for symbol in snap_exports:
        resolved = _resolve_exported_symbol(mod, pkg_name, symbol)
        assert resolved is not None or hasattr(mod, symbol)


@pytest.mark.parametrize("pkg_name", CANONICAL_PUBLIC_PACKAGES)
def test_public_callable_signatures_are_semver_compatible(pkg_name: str) -> None:
    snapshot = _load_snapshot()
    snap_signatures: dict[str, list[dict[str, Any]]] = snapshot["packages"][pkg_name][
        "signatures"
    ]
    mod = importlib.import_module(pkg_name)

    violations: list[str] = []
    for symbol, old_params in snap_signatures.items():
        qualname = f"{pkg_name}.{symbol}"
        obj = _resolve_exported_symbol(mod, pkg_name, symbol)
        new_params = _extract_signature_params(obj)
        if new_params is None:
            violations.append(
                f"{qualname}: previously inspectable callable no longer has an "
                "inspectable signature"
            )
            continue
        violations.extend(_check_signature_compat(qualname, old_params, new_params))

    assert not violations, "SemVer signature compatibility violations:\n" + "\n".join(
        violations
    )


def test_signature_compatibility_checker_rules() -> None:
    base = [
        {"name": "a", "kind": "POSITIONAL_OR_KEYWORD", "has_default": False},
        {"name": "b", "kind": "POSITIONAL_OR_KEYWORD", "has_default": True},
        {"name": "flag", "kind": "KEYWORD_ONLY", "has_default": True},
    ]

    # Compatible: adding optional kwarg, adding *args/**kwargs, relaxing required -> optional.
    compat = [
        {"name": "a", "kind": "POSITIONAL_OR_KEYWORD", "has_default": True},
        {"name": "b", "kind": "POSITIONAL_OR_KEYWORD", "has_default": True},
        {"name": "args", "kind": "VAR_POSITIONAL", "has_default": False},
        {"name": "flag", "kind": "KEYWORD_ONLY", "has_default": True},
        {"name": "extra", "kind": "KEYWORD_ONLY", "has_default": True},
        {"name": "kwargs", "kind": "VAR_KEYWORD", "has_default": False},
    ]
    assert _check_signature_compat("demo.fn", base, compat) == []

    # Compatible: removing a keyword-only parameter when **kwargs absorbs it.
    compat_var_kw = [
        {"name": "a", "kind": "POSITIONAL_OR_KEYWORD", "has_default": False},
        {"name": "b", "kind": "POSITIONAL_OR_KEYWORD", "has_default": True},
        {"name": "kwargs", "kind": "VAR_KEYWORD", "has_default": False},
    ]
    assert _check_signature_compat("demo.fn", base, compat_var_kw) == []

    # Breaking: removed parameter without **kwargs.
    removed = base[:-1]
    assert _check_signature_compat("demo.fn", base, removed)

    # Breaking: renamed positional-or-keyword parameter without **kwargs.
    renamed = [
        {"name": "x", "kind": "POSITIONAL_OR_KEYWORD", "has_default": False},
        base[1],
        base[2],
    ]
    assert _check_signature_compat("demo.fn", base, renamed)

    # Breaking: previously optional parameter became required.
    made_required = [
        base[0],
        {"name": "b", "kind": "POSITIONAL_OR_KEYWORD", "has_default": False},
        base[2],
    ]
    assert _check_signature_compat("demo.fn", base, made_required)

    # Breaking: newly added required parameter.
    added_required = [
        *base,
        {"name": "must_pass", "kind": "KEYWORD_ONLY", "has_default": False},
    ]
    assert _check_signature_compat("demo.fn", base, added_required)

    # Breaking: positional-or-keyword narrowed to keyword-only without *args.
    narrowed_kw_only = [
        base[0],
        {"name": "b", "kind": "KEYWORD_ONLY", "has_default": True},
        base[2],
    ]
    assert _check_signature_compat("demo.fn", base, narrowed_kw_only)


def test_legacy_tensor_shim_redirects_exist_and_are_importable() -> None:
    assert SHIM_DEPRECATION_VERSION == "0.2.0"
    assert SHIM_REMOVAL_VERSION == "0.4.0"
    assert LEGACY_TENSOR_SHIM_REDIRECTS

    tensor_dir = PYTHON_ROOT / "generative_compiler" / "tensor"
    on_disk_shims = {
        f"generative_compiler.tensor.{path.stem}"
        for path in tensor_dir.glob("*.py")
        if not path.name.startswith("__")
        and "Backwards-compatibility shim" in path.read_text(encoding="utf-8")
    }
    assert set(LEGACY_TENSOR_SHIM_REDIRECTS) == on_disk_shims

    for legacy_mod, canonical_mod in LEGACY_TENSOR_SHIM_REDIRECTS.items():
        assert legacy_mod.startswith("generative_compiler.tensor.")
        assert canonical_mod.startswith(_CANONICAL_LAYER_PREFIXES), (
            f"Unexpected canonical target for {legacy_mod}: {canonical_mod}"
        )
        shim_file = tensor_dir / f"{legacy_mod.rsplit('.', 1)[-1]}.py"
        assert shim_file.is_file(), f"Missing legacy shim file: {shim_file}"
        assert importlib.import_module(canonical_mod) is not None
        assert importlib.import_module(legacy_mod) is not None


def test_warn_legacy_tensor_shim_default_silent_and_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy = "generative_compiler.tensor.program"
    canonical = "generative_compiler.ir.program"

    # Default (env var unset): silent so -Werror callers experience zero breakage.
    monkeypatch.delenv(SHIM_DEPRECATION_ENV_VAR, raising=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_legacy_tensor_shim(legacy, canonical)
    assert caught == []

    # Explicit opt-out ("0"): also silent.
    monkeypatch.setenv(SHIM_DEPRECATION_ENV_VAR, "0")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_legacy_tensor_shim(legacy, canonical)
    assert caught == []

    # Opt-in via environment variable: emits DeprecationWarning with versions.
    monkeypatch.setenv(SHIM_DEPRECATION_ENV_VAR, "1")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_legacy_tensor_shim(legacy, canonical)
    assert len(caught) == 1
    assert issubclass(caught[0].category, DeprecationWarning)
    msg = str(caught[0].message)
    assert legacy in msg
    assert canonical in msg
    assert SHIM_DEPRECATION_VERSION in msg
    assert SHIM_REMOVAL_VERSION in msg

    # Explicit force=True warns even when the env var is unset.
    monkeypatch.delenv(SHIM_DEPRECATION_ENV_VAR, raising=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_legacy_tensor_shim(legacy, canonical, force=True)
    assert len(caught) == 1
    assert issubclass(caught[0].category, DeprecationWarning)
    assert SHIM_REMOVAL_VERSION in str(caught[0].message)


def test_shim_deprecation_module_is_stdlib_only() -> None:
    code = (
        "import sys\n"
        "sys.modules['numpy'] = None\n"
        "from generative_compiler.tensor._shim_deprecation import (\n"
        "    LEGACY_TENSOR_SHIM_REDIRECTS,\n"
        "    SHIM_DEPRECATION_VERSION,\n"
        "    SHIM_REMOVAL_VERSION,\n"
        "    warn_legacy_tensor_shim,\n"
        ")\n"
        "assert SHIM_DEPRECATION_VERSION == '0.2.0'\n"
        "assert SHIM_REMOVAL_VERSION == '0.4.0'\n"
        "assert len(LEGACY_TENSOR_SHIM_REDIRECTS) > 0\n"
        "warn_legacy_tensor_shim('a', 'b')\n"
    )
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{PYTHON_ROOT}{os.pathsep}{existing}" if existing else str(PYTHON_ROOT)
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect or regenerate tests/python/public_api_snapshot.json."
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Regenerate public_api_snapshot.json from the live public packages.",
    )
    args = parser.parse_args(argv)
    if args.update:
        snap = write_public_api_snapshot()
        counts = {pkg: len(info["exports"]) for pkg, info in snap["packages"].items()}
        print(f"Updated {SNAPSHOT_PATH}: {counts}")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
