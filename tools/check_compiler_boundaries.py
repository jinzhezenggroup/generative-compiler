#!/usr/bin/env python3
"""Verify compiler package dependency directions and repository invariants.

Enforces three structural contracts adapted from GenerativeQC's compiler
boundary audits:

1. ``generative_compiler.common`` must stay strictly layer-0 (no imports from
   ``tensor``, ``array_api``, ``torch_fx``, ``jax_jaxpr``, ``mlip``, ``torch``,
   ``jax``, ``pyscf``, or ``cupy``).
2. Importing ``generative_compiler`` and ``generative_compiler.rules`` must
   remain lightweight (no eager imports of ``numpy``, ``torch``, ``jax``,
   ``pyscf``, or ``cupy``), and core IR / AD / optimizer / AOT dynamic codegen
   (CPU, CUDA, WebGPU) must succeed without ``numpy`` installed.
3. No extra tracked Markdown documentation exists outside ``README.md`` (Sphinx
   documentation uses pure reStructuredText ``.rst``).
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = ROOT / "python"
COMMON_DIR = PYTHON_ROOT / "generative_compiler" / "common"
FORBIDDEN_COMMON_IMPORTS = frozenset(
    {
        "generative_compiler.ir",
        "generative_compiler.ad",
        "generative_compiler.opt",
        "generative_compiler.low_ir",
        "generative_compiler.backends",
        "generative_compiler.tensor",
        "generative_compiler.array_api",
        "generative_compiler.torch_fx",
        "generative_compiler.jax_jaxpr",
        "generative_compiler.pt2_export",
        "generative_compiler.tf_graphdef",
        "generative_compiler.mlip",
        "torch",
        "jax",
        "tensorflow",
        "pyscf",
        "cupy",
    }
)

_FRAMEWORKS_AND_DOMAINS = frozenset(
    {
        "generative_compiler.mlip",
        "generative_compiler.array_api",
        "generative_compiler.torch_fx",
        "generative_compiler.jax_jaxpr",
        "generative_compiler.pt2_export",
        "generative_compiler.tf_graphdef",
        "torch",
        "jax",
        "tensorflow",
        "pyscf",
        "cupy",
    }
)

_CUDA_FORBIDDEN = frozenset(
    {
        "generative_compiler.backends.cuda",
        "generative_compiler.low_ir.emit_cuda",
        "generative_compiler.tensor.cuda_dtype",
        "generative_compiler.tensor.cuda_emit",
        "generative_compiler.tensor.cuda_execute",
        "generative_compiler.tensor.cuda_gemm",
        "generative_compiler.tensor.cuda_plan",
        "generative_compiler.tensor.cuda_dag_schedule",
        "generative_compiler.tensor.cuda_resident_dynamic_emit",
        "generative_compiler.tensor.cuda_workspace_budget",
        "generative_compiler.tensor._cuda_dynamic",
    }
)

# Strict 7-layer DAG boundary rules for the canonical layered packages:
#   Layer 0: common
#   Layer 1: ir
#   Layer 2: ad
#   Layer 3: opt
#   Layer 4: low_ir
#   Layer 5: backends.{cpu, cuda, wasm, webgpu}  (non-CUDA targets isolated from CUDA)
#   Layer 6: frontends (array_api, torch_fx, jax_jaxpr, pt2_export, tf_graphdef)
LAYER_FORBIDDEN_IMPORTS: dict[str, frozenset[str]] = {
    "ir": _FRAMEWORKS_AND_DOMAINS
    | _CUDA_FORBIDDEN
    | frozenset(
        {
            "generative_compiler.ad",
            "generative_compiler.opt",
            "generative_compiler.low_ir",
            "generative_compiler.backends",
            "generative_compiler.tensor.ad_program",
            "generative_compiler.tensor.autodiff",
            "generative_compiler.tensor.special_ad",
            "generative_compiler.tensor.implicit_ad",
            "generative_compiler.tensor.dynamic_remat",
            "generative_compiler.tensor.optimize",
            "generative_compiler.tensor.precision",
            "generative_compiler.tensor.dynamic_compile",
            "generative_compiler.tensor.export",
            "generative_compiler.tensor.native_jit",
            "generative_compiler.tensor.cpu_resident_emit",
            "generative_compiler.tensor.cpu_resident_dynamic_emit",
            "generative_compiler.tensor.webgpu_emit",
        }
    ),
    "ad": _FRAMEWORKS_AND_DOMAINS
    | _CUDA_FORBIDDEN
    | frozenset(
        {
            "generative_compiler.opt",
            "generative_compiler.low_ir",
            "generative_compiler.backends",
            "generative_compiler.tensor.optimize",
            "generative_compiler.tensor.precision",
            "generative_compiler.tensor.dynamic_compile",
            "generative_compiler.tensor.export",
            "generative_compiler.tensor.native_jit",
            "generative_compiler.tensor.cpu_resident_emit",
            "generative_compiler.tensor.cpu_resident_dynamic_emit",
            "generative_compiler.tensor.webgpu_emit",
        }
    ),
    "opt": _FRAMEWORKS_AND_DOMAINS
    | _CUDA_FORBIDDEN
    | frozenset(
        {
            "generative_compiler.low_ir",
            "generative_compiler.backends",
            "generative_compiler.tensor.dynamic_compile",
            "generative_compiler.tensor.export",
            "generative_compiler.tensor.native_jit",
            "generative_compiler.tensor.cpu_resident_emit",
            "generative_compiler.tensor.cpu_resident_dynamic_emit",
            "generative_compiler.tensor.webgpu_emit",
        }
    ),
    "low_ir": _FRAMEWORKS_AND_DOMAINS
    | frozenset(
        {
            "generative_compiler.backends",
        }
    ),
    "backends/cpu": _FRAMEWORKS_AND_DOMAINS | _CUDA_FORBIDDEN,
    "backends/wasm": _FRAMEWORKS_AND_DOMAINS | _CUDA_FORBIDDEN,
    "backends/webgpu": _FRAMEWORKS_AND_DOMAINS | _CUDA_FORBIDDEN,
    "backends/cuda": _FRAMEWORKS_AND_DOMAINS,
}


def _resolve_import_from_targets(
    module_pkg_parts: tuple[str, ...],
    node: ast.ImportFrom,
) -> list[str]:
    """Resolve absolute and relative ``from ... import ...`` targets.

    Handles both ``from ..tensor import x`` (``node.module`` set) and
    ``from .. import tensor`` / ``from generative_compiler import tensor``
    (where the forbidden package appears in ``node.names``).
    """
    if node.level == 0:
        base = node.module or ""
    else:
        up = node.level - 1
        if up > len(module_pkg_parts):
            return []
        prefix_parts = module_pkg_parts[: len(module_pkg_parts) - up]
        if node.module:
            base = ".".join((*prefix_parts, node.module))
        else:
            base = ".".join(prefix_parts)
    targets: list[str] = []
    if base:
        targets.append(base)
    for alias in node.names:
        if alias.name == "*":
            continue
        targets.append(f"{base}.{alias.name}" if base else alias.name)
    return targets


def _check_common_imports() -> list[str]:
    errors: list[str] = []
    for path in sorted(COMMON_DIR.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        rel_py = path.relative_to(PYTHON_ROOT)
        pkg_parts = rel_py.parent.parts
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
                lineno = node.lineno
            elif isinstance(node, ast.ImportFrom):
                targets = _resolve_import_from_targets(pkg_parts, node)
                lineno = node.lineno
            else:
                continue
            for target in targets:
                for forbidden in FORBIDDEN_COMMON_IMPORTS:
                    if target == forbidden or target.startswith(f"{forbidden}."):
                        errors.append(
                            f"{rel}:{lineno}: common must not import {target!r}"
                        )
    return errors


def _check_layer_dag_imports() -> list[str]:
    """Enforce strict 7-layer DAG and backend target-isolation rules."""
    errors: list[str] = []
    gc_root = PYTHON_ROOT / "generative_compiler"
    for layer_rel, forbidden_set in LAYER_FORBIDDEN_IMPORTS.items():
        layer_dir = gc_root / layer_rel
        if not layer_dir.is_dir():
            continue
        for path in sorted(layer_dir.rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            rel_py = path.relative_to(PYTHON_ROOT)
            pkg_parts = rel_py.parent.parts
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    targets = [alias.name for alias in node.names]
                    lineno = node.lineno
                elif isinstance(node, ast.ImportFrom):
                    targets = _resolve_import_from_targets(pkg_parts, node)
                    lineno = node.lineno
                else:
                    continue
                for target in targets:
                    matched_forbidden = False
                    for forbidden in forbidden_set:
                        if target == forbidden or target.startswith(f"{forbidden}."):
                            errors.append(
                                f"{rel}:{lineno}: layer {layer_rel!r} must not import {target!r}"
                            )
                            matched_forbidden = True
                            break
                    # Reject any legacy ``generative_compiler.tensor.cuda_*`` shim
                    # import in layers that forbid ``backends.cuda``.
                    if (
                        not matched_forbidden
                        and "generative_compiler.backends.cuda" in forbidden_set
                        and target.startswith("generative_compiler.tensor.cuda_")
                    ):
                        errors.append(
                            f"{rel}:{lineno}: layer {layer_rel!r} must not import {target!r}"
                        )
    return errors


def _check_lightweight_import() -> list[str]:
    code = (
        "import sys\n"
        "import generative_compiler\n"
        "import generative_compiler.ad\n"
        "import generative_compiler.backends\n"
        "import generative_compiler.backends.cpu\n"
        "import generative_compiler.backends.cuda\n"
        "import generative_compiler.backends.wasm\n"
        "import generative_compiler.backends.webgpu\n"
        "import generative_compiler.ir\n"
        "import generative_compiler.low_ir\n"
        "import generative_compiler.opt\n"
        "import generative_compiler.rules\n"
        "bad = [m for m in ('numpy', 'torch', 'jax', 'tensorflow', 'pyscf', 'cupy') if m in sys.modules]\n"
        "assert not bad, f'unexpected heavy imports on package import: {bad}'\n"
    )
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{PYTHON_ROOT}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(PYTHON_ROOT)
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0:
        return [f"lightweight import check failed: {proc.stderr.strip()}"]
    return []


def _check_numpy_free_aot_codegen() -> list[str]:
    """Verify pure-IR construction, AD, optimization, and AOT codegen need no NumPy."""
    code = (
        "import sys\n"
        "sys.modules['numpy'] = None\n"
        "from generative_compiler.ad import linearize, transpose_program\n"
        "from generative_compiler.backends import DynamicProgram, compile_dynamic_program, export_program\n"
        "from generative_compiler.ir import Index, IndexSpace, Program, TensorSpec, input_tensor, multiply, reduce_sum\n"
        "from generative_compiler.low_ir import lower_tensor_program\n"
        "from generative_compiler.opt import optimize\n"
        "import tempfile\n"
        "i = Index('i', IndexSpace('N', 'batch', 4))\n"
        "x = input_tensor('x', TensorSpec((i,), 'float32', role='input', differentiable=True))\n"
        "y = multiply(x, x)\n"
        "s = reduce_sum(y, (0,))\n"
        "prog = Program(outputs={'s': s})\n"
        "opt = optimize(prog)\n"
        "_ = linearize(opt, ('x',))\n"
        "bwd = transpose_program(opt, ('s',)).program\n"
        "dyn = {'x': {0: 'N'}}\n"
        "dp = DynamicProgram(bwd, dynamic_axes=dyn, symbol_order=('N',))\n"
        "low = lower_tensor_program(opt, dynamic_axes=dyn, symbol_order=('N',))\n"
        "assert len(low.emit_cuda()) > 100 and len(low.emit_cpp()) > 100 and len(low.emit_wgsl()) >= 1\n"
        "cpu = compile_dynamic_program(dp, backend='cpu')\n"
        "cuda = compile_dynamic_program(dp, backend='cuda')\n"
        "wgpu = compile_dynamic_program(dp, backend='webgpu')\n"
        "assert len(cpu.cpp_source) > 100 and len(cuda.cuda_source) > 100 and len(wgpu.wgsl_source) > 100\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    art = export_program(dp, td, target=('wasm', 'webgpu'), emit_only=True)\n"
        "    assert art.cpp_path and art.cpp_path.is_file() and art.webgpu_wgsl_path and art.webgpu_wgsl_path.is_file()\n"
    )
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{PYTHON_ROOT}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(PYTHON_ROOT)
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0:
        return [f"numpy-free AOT codegen check failed: {proc.stderr.strip()}"]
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


def _check_core_no_mlip_imports() -> list[str]:
    """Ensure core compiler packages and generic frontends never import ``mlip``."""
    errors: list[str] = []
    targets_to_scan: list[Path] = [
        *sorted((PYTHON_ROOT / "generative_compiler" / "ir").rglob("*.py")),
        *sorted((PYTHON_ROOT / "generative_compiler" / "ad").rglob("*.py")),
        *sorted((PYTHON_ROOT / "generative_compiler" / "opt").rglob("*.py")),
        *sorted((PYTHON_ROOT / "generative_compiler" / "low_ir").rglob("*.py")),
        *sorted((PYTHON_ROOT / "generative_compiler" / "backends").rglob("*.py")),
        *sorted((PYTHON_ROOT / "generative_compiler" / "array_api").rglob("*.py")),
        *sorted((PYTHON_ROOT / "generative_compiler" / "tensor").rglob("*.py")),
        PYTHON_ROOT / "generative_compiler" / "torch_fx" / "backend.py",
        PYTHON_ROOT / "generative_compiler" / "jax_jaxpr" / "lower.py",
        PYTHON_ROOT / "generative_compiler" / "tf_graphdef" / "lower.py",
    ]
    for path in targets_to_scan:
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        rel_py = path.relative_to(PYTHON_ROOT)
        pkg_parts = rel_py.parent.parts
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                targets = _resolve_import_from_targets(pkg_parts, node)
            else:
                continue
            for target in targets:
                if target == "generative_compiler.mlip" or target.startswith(
                    "generative_compiler.mlip."
                ):
                    errors.append(
                        f"{rel}:{node.lineno}: core compiler must not import {target!r}"
                    )
    return errors


def main() -> int:
    errors = [
        *_check_common_imports(),
        *_check_layer_dag_imports(),
        *_check_core_no_mlip_imports(),
        *_check_lightweight_import(),
        *_check_numpy_free_aot_codegen(),
        *_check_markdown_policy(),
    ]
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
