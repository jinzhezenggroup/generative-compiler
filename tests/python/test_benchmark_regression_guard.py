"""Guardrail tests for Codecov configuration and benchmark regression checks.

Validates:
1. ``codecov.yml`` syntax, enforced >=85% patch coverage target, CI flag
   alignment (including ``python-macos-metal``), and component management paths.
2. ``benchmarks/baselines/cpu_baseline.json`` schema integrity and deterministic
   structural parity against a fresh ``--quick`` benchmark run using
   ``--compare-baseline ... --check-structural-only``.
3. Failure detection when synthetic reports regress ``ir_node_count_opt``,
   ``low_ir_total_loads``, ``low_ir_total_stores``,
   ``dynamic_arena_bytes_estimate``, ``max_abs_err``, or
   ``max_regression_ratio``.
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CODECOV_YML = REPO_ROOT / "codecov.yml"
BENCH_SCRIPT = REPO_ROOT / "benchmarks" / "reproducible_compiler_bench.py"
CPU_BASELINE = REPO_ROOT / "benchmarks" / "baselines" / "cpu_baseline.json"


def _load_bench_module() -> Any:
    """Dynamically load ``benchmarks/reproducible_compiler_bench.py``."""
    spec = importlib.util.spec_from_file_location(
        "reproducible_compiler_bench", BENCH_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_yaml_scalar(raw: str) -> Any:
    """Parse a YAML scalar token without external dependencies."""
    val = raw.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    lower = val.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in ("null", "~"):
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Minimal strict YAML subset parser for ``codecov.yml`` when PyYAML is absent.

    Supports indentation-nested mappings, block sequences (including sequences of
    mappings), comments, and standard scalars.
    """
    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if "\t" in raw_line[:indent]:
            raise ValueError(f"Tab indentation not allowed in YAML: {raw_line!r}")
        lines.append((indent, stripped))

    def _parse_block(idx: int, expected_indent: int) -> tuple[Any, int]:
        if idx >= len(lines):
            return {}, idx
        _, first = lines[idx]
        if first.startswith("- "):
            items: list[Any] = []
            while idx < len(lines):
                ind, content = lines[idx]
                if ind < expected_indent or not content.startswith("- "):
                    break
                if ind != expected_indent:
                    raise ValueError(f"Unexpected list indentation at {content!r}")
                rest = content[2:].strip()
                idx += 1
                if ":" in rest and not (
                    rest.startswith(("'", '"')) and rest.endswith(("'", '"'))
                ):
                    key, _, val = rest.partition(":")
                    entry: dict[str, Any] = {}
                    val = val.strip()
                    if val:
                        entry[key.strip()] = _parse_yaml_scalar(val)
                    elif idx < len(lines) and lines[idx][0] > ind:
                        child, idx = _parse_block(idx, lines[idx][0])
                        entry[key.strip()] = child
                    else:
                        entry[key.strip()] = None
                    # Consume sibling keys belonging to the same list-item mapping.
                    if idx < len(lines) and lines[idx][0] > ind:
                        extra, idx = _parse_block(idx, lines[idx][0])
                        if not isinstance(extra, dict):
                            raise ValueError(
                                f"Expected mapping continuation under {rest!r}"
                            )
                        entry.update(extra)
                    items.append(entry)
                elif rest:
                    items.append(_parse_yaml_scalar(rest))
                elif idx < len(lines) and lines[idx][0] > ind:
                    child, idx = _parse_block(idx, lines[idx][0])
                    items.append(child)
                else:
                    items.append(None)
            return items, idx

        mapping: dict[str, Any] = {}
        while idx < len(lines):
            ind, content = lines[idx]
            if ind < expected_indent:
                break
            if ind != expected_indent:
                raise ValueError(f"Unexpected mapping indentation at {content!r}")
            if content.startswith("- "):
                break
            if ":" not in content:
                raise ValueError(f"Invalid YAML mapping line: {content!r}")
            key, _, val = content.partition(":")
            key = key.strip()
            val = val.strip()
            idx += 1
            if val:
                mapping[key] = _parse_yaml_scalar(val)
            elif idx < len(lines) and lines[idx][0] > ind:
                child, idx = _parse_block(idx, lines[idx][0])
                mapping[key] = child
            else:
                mapping[key] = None
        return mapping, idx

    parsed, end_idx = _parse_block(0, lines[0][0] if lines else 0)
    assert end_idx == len(lines), f"Unparsed trailing YAML at line index {end_idx}"
    assert isinstance(parsed, dict)
    return parsed


def _load_codecov_config() -> dict[str, Any]:
    """Load ``codecov.yml`` and cross-check with PyYAML when available."""
    raw = CODECOV_YML.read_text(encoding="utf-8")
    parsed = _parse_simple_yaml(raw)
    try:
        yaml_mod = importlib.import_module("yaml")
    except ImportError:
        return parsed
    pyyaml_parsed = yaml_mod.safe_load(raw)
    assert isinstance(pyyaml_parsed, dict)
    assert parsed == pyyaml_parsed, (
        "Fallback YAML parser diverged from PyYAML on codecov.yml"
    )
    return pyyaml_parsed


def test_codecov_yml_guardrails_and_components() -> None:
    """Verify codecov.yml enforces >=85% patch coverage, CI flags, and components."""
    assert CODECOV_YML.is_file(), "codecov.yml must exist at repository root"
    cfg = _load_codecov_config()

    status = cfg["coverage"]["status"]
    project_default = status["project"]["default"]
    assert project_default["informational"] is True

    patch_default = status["patch"]["default"]
    assert patch_default["target"] == "85%"
    assert patch_default["threshold"] == "3%"
    assert patch_default["informational"] is False

    flags = cfg["flags"]
    for flag_name in ("python-core", "python-frontend", "python-macos-metal"):
        assert flag_name in flags, f"Missing Codecov flag {flag_name!r}"
        assert "python/generative_compiler/" in flags[flag_name]["paths"]
        assert flags[flag_name]["carryforward"] is True

    comp_mgmt = cfg["component_management"]
    components = {c["component_id"]: c for c in comp_mgmt["individual_components"]}
    expected_components = {
        "core_compiler": [
            "python/generative_compiler/ir/**",
            "python/generative_compiler/ad/**",
            "python/generative_compiler/opt/**",
            "python/generative_compiler/low_ir/**",
            "python/generative_compiler/common/**",
            "python/generative_compiler/rules.py",
        ],
        "backends": ["python/generative_compiler/backends/**"],
        "frontends": [
            "python/generative_compiler/array_api/**",
            "python/generative_compiler/torch_fx/**",
            "python/generative_compiler/jax_jaxpr/**",
            "python/generative_compiler/pt2_export/**",
            "python/generative_compiler/tf_graphdef/**",
            "python/generative_compiler/mlip/**",
        ],
        "legacy_tensor_shims": ["python/generative_compiler/tensor/**"],
    }
    assert set(expected_components).issubset(components.keys())

    # Verify every configured component path maps to an existing file/directory.
    for comp_id, required_paths in expected_components.items():
        comp_paths = components[comp_id]["paths"]
        for req_path in required_paths:
            assert req_path in comp_paths, (
                f"Component {comp_id!r} missing required path {req_path!r}"
            )
            disk_target = REPO_ROOT / req_path.removesuffix("/**")
            assert disk_target.exists(), (
                f"Component {comp_id!r} path {req_path!r} does not exist on disk"
            )


def test_cpu_baseline_schema_and_fresh_quick_structural_guard(tmp_path: Path) -> None:
    """Verify cpu_baseline.json loads cleanly and passes --check-structural-only."""
    assert CPU_BASELINE.is_file(), (
        "Committed baseline benchmarks/baselines/cpu_baseline.json must exist"
    )
    baseline = json.loads(CPU_BASELINE.read_text(encoding="utf-8"))
    assert baseline.get("schema_version", 0) >= 2
    assert baseline.get("mode") == "quick"

    cm = baseline["compiler_metrics"]
    for key in (
        "ir_node_count_raw",
        "ir_node_count_opt",
        "low_ir_kernel_count",
        "low_ir_total_loads",
        "low_ir_total_stores",
        "dynamic_arena_bytes_estimate",
    ):
        assert key in cm, f"cpu_baseline.json missing compiler_metrics.{key}"
        assert isinstance(cm[key], int) and cm[key] > 0, (
            f"compiler_metrics.{key} must be a positive int, got {cm[key]!r}"
        )
    assert cm["ir_node_count_opt"] <= cm["ir_node_count_raw"]

    # Preserve CI contract: benchmarks[1] is dynamic_mlip with torch_compile_check.
    benchmarks = baseline["benchmarks"]
    assert len(benchmarks) >= 2
    assert benchmarks[0]["name"].startswith("qc_df_coulomb_")
    assert benchmarks[1]["name"].startswith("dynamic_mlip_")
    assert "torch_compile_check" in benchmarks[1]

    # Run a fresh --quick benchmark (skipping optional PyTorch/JAX cold imports
    # to keep unit test execution fast) and verify --check-structural-only exits 0.
    out_json = tmp_path / "fresh_quick.json"
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH")
    py_root = str(REPO_ROOT / "python")
    env["PYTHONPATH"] = (
        f"{py_root}{os.pathsep}{existing_pp}" if existing_pp else py_root
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--quick",
            "--skip-optional-frontends",
            "--json-out",
            str(out_json),
            "--compare-baseline",
            str(CPU_BASELINE),
            "--check-structural-only",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"Fresh --quick structural check failed (rc={proc.returncode}):\n{proc.stderr}"
    )
    fresh = json.loads(out_json.read_text(encoding="utf-8"))
    assert fresh["compiler_metrics"] == cm
    assert "torch_compile_check" in fresh["benchmarks"][1]


@pytest.mark.parametrize(
    ("metric_key", "delta", "expected_substr"),
    [
        ("ir_node_count_opt", 1, "ir_node_count_opt"),
        ("low_ir_total_loads", 2, "low_ir_total_loads"),
        ("low_ir_total_stores", 1, "low_ir_total_stores"),
        ("low_ir_kernel_count", 1, "low_ir_kernel_count"),
        ("dynamic_arena_bytes_estimate", 4096, "dynamic_arena_bytes_estimate"),
    ],
)
def test_compare_baseline_fails_on_structural_regressions(
    metric_key: str,
    delta: int,
    expected_substr: str,
) -> None:
    """Ensure --compare-baseline catches structural compiler regressions."""
    bench = _load_bench_module()
    baseline = json.loads(CPU_BASELINE.read_text(encoding="utf-8"))
    regressed = copy.deepcopy(baseline)
    regressed["compiler_metrics"][metric_key] += delta

    # Must fail in both full and --check-structural-only modes.
    for structural_only in (False, True):
        failures = bench._check_against_baseline(
            regressed,
            CPU_BASELINE,
            max_ratio=2.0,
            check_structural_only=structural_only,
        )
        assert failures, (
            f"Expected regression failure for {metric_key} "
            f"(structural_only={structural_only})"
        )
        assert any(expected_substr in msg for msg in failures), failures


def test_compare_baseline_fails_on_accuracy_and_latency_regressions() -> None:
    """Ensure --compare-baseline catches accuracy drift and throughput regressions."""
    bench = _load_bench_module()
    baseline = json.loads(CPU_BASELINE.read_text(encoding="utf-8"))

    # 1. Exact baseline passes both full and structural-only comparisons.
    assert (
        bench._check_against_baseline(
            baseline, CPU_BASELINE, max_ratio=2.0, check_structural_only=False
        )
        == []
    )
    assert (
        bench._check_against_baseline(
            baseline, CPU_BASELINE, max_ratio=2.0, check_structural_only=True
        )
        == []
    )

    # 2. Exceeding max_abs_err fails even in structural-only mode.
    bad_err = copy.deepcopy(baseline)
    bad_err["benchmarks"][0]["max_abs_err"] = 5e-2
    err_failures = bench._check_against_baseline(
        bad_err, CPU_BASELINE, max_ratio=2.0, check_structural_only=True
    )
    assert any("max_abs_err" in msg for msg in err_failures), err_failures

    # 3. Exceeding per-benchmark ir_node_count_opt fails.
    bad_bench_opt = copy.deepcopy(baseline)
    bad_bench_opt["benchmarks"][1]["ir_node_count_opt"] += 3
    opt_failures = bench._check_against_baseline(
        bad_bench_opt, CPU_BASELINE, max_ratio=2.0, check_structural_only=True
    )
    assert any("ir_node_count_opt" in msg for msg in opt_failures), opt_failures

    # 4. Exceeding max_regression_ratio fails in normal mode, but is skipped
    #    when --check-structural-only is active.
    slow = copy.deepcopy(baseline)
    slow["benchmarks"][0]["native_cpu"]["median_ms"] *= 5.0
    lat_failures = bench._check_against_baseline(
        slow, CPU_BASELINE, max_ratio=2.0, check_structural_only=False
    )
    assert any("native_cpu median regressed" in msg for msg in lat_failures), (
        lat_failures
    )
    assert (
        bench._check_against_baseline(
            slow, CPU_BASELINE, max_ratio=2.0, check_structural_only=True
        )
        == []
    )
