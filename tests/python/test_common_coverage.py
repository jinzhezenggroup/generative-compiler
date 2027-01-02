"""Unit tests for previously uncovered utility modules in ``generative_compiler.common``."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from typing import TYPE_CHECKING

import pytest
from generative_compiler.common.compiler_work import (
    CompilerWorkCounter,
    CompilerWorkLimit,
    charge_symbolic_intern,
    compiler_work_budget,
)
from generative_compiler.common.exact import require_fraction
from generative_compiler.common.fp64_expansion import emit_fp64_expansion
from generative_compiler.common.host_device_math import emit_host_device_math_cpp
from generative_compiler.common.library import LibraryRequest
from generative_compiler.common.reference_sources import reference_source_matches
from generative_compiler.common.solver_lowering import (
    ordinary_eigh_header,
    ordinary_eigh_portfolio,
    symmetric_eigh_request,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_compiler_work_budget_nesting_and_limits() -> None:
    """Exercise compiler_work_budget, charge_symbolic_intern, None passthrough, and errors."""
    # Outside any budget, charging is a no-op.
    charge_symbolic_intern()

    with compiler_work_budget(None) as c_none:
        assert c_none is None
        charge_symbolic_intern()

    for bad in (0, -3, True, 1.5):
        with (
            pytest.raises(ValueError, match="positive integer or None"),
            compiler_work_budget(bad),  # type: ignore[arg-type]
        ):
            pass

    with compiler_work_budget(3) as outer:
        assert isinstance(outer, CompilerWorkCounter)
        assert outer.limit == 3 and outer.used == 0
        charge_symbolic_intern()
        assert outer.used == 1

        # Nested None does NOT disable the enclosing budget.
        with compiler_work_budget(None) as inner_none:
            assert inner_none is None
            charge_symbolic_intern()
        assert outer.used == 2

        # Nested tighter budget charges both scopes atomically and raises on exhaustion.
        with compiler_work_budget(1) as inner:
            assert inner is not None
            charge_symbolic_intern()
            assert inner.used == 1 and outer.used == 3
            with pytest.raises(CompilerWorkLimit, match="budget exhausted"):
                charge_symbolic_intern()
            # Failed charge must not over-increment either counter.
            assert inner.used == 1 and outer.used == 3

    # ContextVar is cleanly restored after exit.
    charge_symbolic_intern()


def test_require_fraction_validation() -> None:
    """Verify exact Fraction enforcement and custom error type preservation."""
    val = require_fraction(Fraction(3, 4), "alpha", TypeError, role="weight")
    assert val == Fraction(3, 4)

    with pytest.raises(KeyError, match="beta requires an exact Fraction exponent"):
        require_fraction(0.75, "beta", KeyError, role="exponent")


def test_emit_fp64_expansion_and_host_device_math_cpp() -> None:
    """Verify emitted C++/CUDA math snippets contain expected guarded helpers."""
    exp_src = emit_fp64_expansion()
    assert "namespace fp64_expansion" in exp_src
    assert "__dadd_rn" in exp_src
    assert "__dmul_rn" in exp_src
    assert "struct Wide" in exp_src
    assert "Wide erf(Wide x)" in exp_src

    math_src = emit_host_device_math_cpp()
    assert "GENERATIVEQC_GENERATED_HOST_DEVICE_MATH" in math_src
    assert "namespace generativeqc::generated_math" in math_src
    for fn in ("cbrt", "exp", "fabs", "fmax", "isfinite", "log", "pow", "sqrt"):
        assert f"using ::{fn};" in math_src
        assert f"using std::{fn};" in math_src


def test_library_request_validation() -> None:
    """Verify all LibraryRequest invariants and rejection diagnostics."""
    gemm = LibraryRequest("gemm", (4, 8, 6))
    assert gemm.layout == "row_major" and gemm.residual_policy == "runtime"

    eigh = LibraryRequest(
        "symmetric_eigh",
        (16,),
        layout="column_major",
        workspace_limit_bytes=4096,
        residual_tolerance=1e-12,
        residual_policy="qualification",
    )
    assert eigh.shape == (16,)

    chol = LibraryRequest("cholesky", (8,))
    assert chol.operation == "cholesky"

    with pytest.raises(ValueError, match="unknown residual policy"):
        LibraryRequest("cholesky", (4,), residual_policy="best_effort")
    with pytest.raises(ValueError, match="unknown library operation"):
        LibraryRequest("lu_factor", (4,))
    with pytest.raises(ValueError, match="invalid library operation dimensions"):
        LibraryRequest("gemm", (4, 8))
    with pytest.raises(ValueError, match="invalid library operation dimensions"):
        LibraryRequest("cholesky", (0,))
    with pytest.raises(ValueError, match="invalid library operation dimensions"):
        LibraryRequest("cholesky", (True,))
    with pytest.raises(ValueError, match="explicit supported layout and FP64 dtype"):
        LibraryRequest("cholesky", (4,), layout="strided")
    with pytest.raises(ValueError, match="explicit supported layout and FP64 dtype"):
        LibraryRequest("cholesky", (4,), dtype="fp32")
    with pytest.raises(ValueError, match="workspace limit must be nonnegative"):
        LibraryRequest("cholesky", (4,), workspace_limit_bytes=-1)
    with pytest.raises(ValueError, match="workspace limit must be nonnegative"):
        LibraryRequest("cholesky", (4,), workspace_limit_bytes=True)
    with pytest.raises(ValueError, match="positive finite residual tolerance"):
        LibraryRequest("cholesky", (4,), residual_tolerance=0.0)
    with pytest.raises(ValueError, match="positive finite residual tolerance"):
        LibraryRequest("cholesky", (4,), residual_tolerance=float("nan"))


def test_reference_source_matches_direct_and_audited_receipts(tmp_path: Path) -> None:
    """Verify exact hash match, traversal guards, malformed receipts, and audited migrations."""
    target = tmp_path / "src" / "mod.py"
    target.parent.mkdir(parents=True)
    content = b"x = 1\n"
    target.write_bytes(content)
    actual_sha = hashlib.sha256(content).hexdigest()
    old_sha = hashlib.sha256(b"x = 0\n").hexdigest()

    # Exact current hash matches without any receipt file.
    assert reference_source_matches(tmp_path, "src/mod.py", actual_sha) is True
    # Path traversal and absolute paths are rejected.
    assert reference_source_matches(tmp_path, "/etc/passwd", actual_sha) is False
    assert reference_source_matches(tmp_path, "../escape.py", actual_sha) is False
    # Missing target file returns False.
    assert reference_source_matches(tmp_path, "src/missing.py", actual_sha) is False
    # Mismatched hash with missing receipt returns False.
    assert reference_source_matches(tmp_path, "src/mod.py", old_sha) is False

    receipt = (
        tmp_path
        / "tests"
        / "reference_data"
        / "reference_source_import_migrations.json"
    )
    receipt.parent.mkdir(parents=True)

    # Corrupt JSON -> False
    receipt.write_text("{not-json", encoding="utf-8")
    assert reference_source_matches(tmp_path, "src/mod.py", old_sha) is False

    # Wrong schema -> False
    receipt.write_text(
        json.dumps({"schema": "wrong.v1", "sources": []}), encoding="utf-8"
    )
    assert reference_source_matches(tmp_path, "src/mod.py", old_sha) is False

    # Non-list sources -> False
    receipt.write_text(
        json.dumps(
            {
                "schema": "generativeqc.reference-source-import-migrations.v1",
                "sources": {},
            }
        ),
        encoding="utf-8",
    )
    assert reference_source_matches(tmp_path, "src/mod.py", old_sha) is False

    # Valid audited receipt matches historical->current pair, rejects unrecorded hash.
    receipt.write_text(
        json.dumps(
            {
                "schema": "generativeqc.reference-source-import-migrations.v1",
                "sources": [
                    {
                        "path": "src/mod.py",
                        "historical_sha256": old_sha,
                        "current_sha256": actual_sha,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert reference_source_matches(tmp_path, "src/mod.py", old_sha) is True
    assert reference_source_matches(tmp_path, "src/mod.py", "0" * 64) is False


def test_solver_lowering_symmetric_eigh_portfolio_and_header() -> None:
    """Verify symmetric_eigh_request, ordinary_eigh_portfolio, and ordinary_eigh_header."""
    bad_op = LibraryRequest(
        "cholesky", (8,), layout="column_major", residual_policy="qualification"
    )
    with pytest.raises(ValueError, match="qualified column-major symmetric_eigh"):
        symmetric_eigh_request(bad_op, backend="cuda")

    bad_layout = LibraryRequest(
        "symmetric_eigh", (8,), layout="row_major", residual_policy="qualification"
    )
    with pytest.raises(ValueError, match="qualified column-major symmetric_eigh"):
        symmetric_eigh_request(bad_layout, backend="cuda")

    bad_policy = LibraryRequest(
        "symmetric_eigh", (8,), layout="column_major", residual_policy="runtime"
    )
    with pytest.raises(ValueError, match="qualified column-major symmetric_eigh"):
        symmetric_eigh_request(bad_policy, backend="cuda")

    src_sha = hashlib.sha256(b"ordinary-eigh-source").hexdigest()
    req, cands, target, comp = ordinary_eigh_portfolio(src_sha)
    assert req.operation == "symmetric_eigh"
    assert req.backend == "cuda"
    assert len(cands) == 2
    assert cands[0].providers[0].name == "native.cuda"
    assert cands[1].providers[0].name == "cusolver"
    assert target.target.backend == "cuda"
    assert comp.compiler_hash == src_sha

    hdr = ordinary_eigh_header(src_sha)
    assert "#pragma once" in hdr
    assert "namespace generativeqc::scf::cuda_execution" in hdr
    assert "ordinary_eigh" in hdr
    assert "small-symmetric-eigh" in hdr
    assert "xsyevd" in hdr
