"""The public TensorIR callable namespace must not depend on import order."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "first_import",
    (
        "from generative_compiler.tensor import PASSES",
        "from generative_compiler.tensor import rewrite",
        "from generative_compiler.tensor.optimize import PASSES",
        "from generative_compiler.tensor import *",
    ),
)
def test_public_optimize_remains_callable(first_import: str) -> None:
    root = Path(__file__).resolve().parents[2]
    code = f"""{first_import}
from generative_compiler.tensor import optimize, rewrite
from generative_compiler.tensor.optimize import optimize as canonical
assert callable(optimize)
assert optimize is canonical
assert callable(rewrite)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root / "python")},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_codegen_imports_avoid_runtime_dependencies() -> None:
    """Importing TensorIR codegen modules must not pull in NumPy or ML frameworks."""
    root = Path(__file__).resolve().parents[2]
    code = """
import importlib.abc
import sys

class BlockRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"numpy", "scipy", "torch", "jax", "cupy"}:
            raise ImportError(f"blocked runtime dependency: {fullname}")
        return None

sys.meta_path.insert(0, BlockRuntime())
sys.path.insert(0, sys.argv[1])

import generative_compiler
import generative_compiler.common
import generative_compiler.rules
import generative_compiler.tensor
import generative_compiler.tensor.cpu_emit
import generative_compiler.tensor.cuda_emit
import generative_compiler.tensor.cuda_plan
import generative_compiler.tensor.optimize
from generative_compiler.tensor import build_woodbury_solve_program

prog = build_woodbury_solve_program(4, 2, 1, symmetric_unit_coupling=True)
assert "X" in prog.outputs
"""
    result = subprocess.run(
        [sys.executable, "-S", "-c", code, str(root / "python")],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
