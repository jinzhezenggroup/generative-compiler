"""Verify canonical layer ownership, object identity, and shim compatibility for moved core modules."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Sequence

# (module_name, canonical_package, representative_symbol)
MOVED_CORE_MODULES: Sequence[tuple[str, str, str]] = (
    # Layer 1: ir/
    ("complex_lowering", "generative_compiler.ir", "lower_complex_to_real"),
    ("prng", "generative_compiler.ir", "philox4x32_10_u32"),
    ("conv_codegen", "generative_compiler.ir", "conv_nd_output_spatial"),
    ("transpose_lowering", "generative_compiler.ir", "coalesce_transpose"),
    # Layer 3: opt/
    ("math_ir", "generative_compiler.opt", "optimize_tensor_math"),
    ("precision_search", "generative_compiler.opt", "search_per_region_precision"),
    (
        "contraction_egraph",
        "generative_compiler.opt",
        "search_shared_contraction_dags",
    ),
    ("static_support", "generative_compiler.opt", "analyze_plan_static_support"),
    ("affine_passes", "generative_compiler.opt", "plan_affine_schedule"),
    ("graph_macro_tile", "generative_compiler.opt", "plan_and_apply_macro_tile_remat"),
    ("woodbury", "generative_compiler.opt", "build_woodbury_solve_program"),
    ("packed_symmetric", "generative_compiler.opt", "packed_symmetric_size"),
    ("gemm_lowering", "generative_compiler.opt", "match_direct_gemm"),
    ("separable_contraction", "generative_compiler.opt", "separable_hankel_flops"),
    ("batch_schedule", "generative_compiler.opt", "analyze_batch_schedule"),
    # Layer 5 CPU-isolated: backends/cpu/
    ("cpu", "generative_compiler.backends.cpu", "emit_cpu"),
    ("native_dynamic_cpu", "generative_compiler.backends.cpu", "emit_cpu_function"),
    (
        "runtime_aot_cpu",
        "generative_compiler.backends.cpu",
        "emit_runtime_aot_cpu",
    ),
    ("scalar_cpp", "generative_compiler.backends.cpu", "emit_scalar_cpp"),
    ("cpu_emit", "generative_compiler.backends.cpu", "emit_cpu"),
    ("cpu_bundle", "generative_compiler.backends.cpu", "NativeTensorProgramBundle"),
    # Layer 5 WASM-isolated: backends/wasm/
    ("wasm_compile", "generative_compiler.backends.wasm", "export_wasm_program"),
    # Layer 5 multi-target: backends/
    ("native_jit", "generative_compiler.backends", "compile_and_load"),
    ("export", "generative_compiler.backends", "export_program"),
    ("_export_c_abi", "generative_compiler.backends", "emit_cuda_model_abi_shim"),
    ("fused_loop", "generative_compiler.backends", "fuse_loop_stages"),
    ("linalg_codegen", "generative_compiler.backends", "CPU_LINALG_HELPERS"),
    (
        "native_dynamic_common",
        "generative_compiler.backends",
        "plan_symbolic_arena",
    ),
    ("fft_codegen", "generative_compiler.backends", "CPU_FFT_SOURCE_HEADER"),
    ("native_arena", "generative_compiler.backends", "SymbolicArenaPlan"),
    ("ordered_history", "generative_compiler.backends", "OrderedHistoryProgram"),
    ("ordered_history_emit", "generative_compiler.backends", "emit_dot_loop"),
    ("ordered_history_gram", "generative_compiler.backends", "GramBindings"),
    ("weighted_gram", "generative_compiler.backends", "WeightedGram"),
    (
        "weighted_gram_emit",
        "generative_compiler.backends",
        "emit_native_header",
    ),
    (
        "rational_power",
        "generative_compiler.backends",
        "emit_rational_power_statements",
    ),
    ("native_dynamic", "generative_compiler.backends", "emit_cpu_function"),
)

# Modules where the representative symbol is a string constant or re-exported
# function owned by another canonical module rather than defined in that file.
_NON_DEFINING_SYMBOLS = frozenset(
    {
        ("linalg_codegen", "CPU_LINALG_HELPERS"),
        ("fft_codegen", "CPU_FFT_SOURCE_HEADER"),
        ("native_dynamic_common", "plan_symbolic_arena"),
        ("native_dynamic", "emit_cpu_function"),
    }
)


@pytest.mark.parametrize(
    ("mod_name", "canon_pkg", "symbol_name"),
    MOVED_CORE_MODULES,
    ids=[f"{pkg.split('.')[-1]}.{name}" for name, pkg, _ in MOVED_CORE_MODULES],
)
def test_canonical_module_ownership_and_shim_identity(
    mod_name: str, canon_pkg: str, symbol_name: str
) -> None:
    """Each moved core module lives in its canonical layer and aliases its tensor shim."""
    canon_fqn = f"{canon_pkg}.{mod_name}"
    legacy_fqn = f"generative_compiler.tensor.{mod_name}"

    canon_mod = importlib.import_module(canon_fqn)
    legacy_mod = importlib.import_module(legacy_fqn)

    # Shim aliases the exact canonical module object so monkeypatch.setattr
    # against generative_compiler.tensor.<name> patches the canonical module.
    assert legacy_mod is canon_mod
    assert canon_mod.__name__ == canon_fqn

    canon_obj = getattr(canon_mod, symbol_name)
    legacy_obj = getattr(legacy_mod, symbol_name)
    assert legacy_obj is canon_obj

    if (mod_name, symbol_name) not in _NON_DEFINING_SYMBOLS:
        assert canon_obj.__module__ == canon_fqn


def test_package_facade_reexports_preserve_canonical_identity() -> None:
    """Layer __init__ facades re-export exact canonical symbols with canonical __module__."""
    import generative_compiler.backends as gc_backends
    import generative_compiler.backends.cpu as gc_cpu
    import generative_compiler.backends.wasm as gc_wasm
    import generative_compiler.ir as gc_ir
    import generative_compiler.opt as gc_opt
    from generative_compiler.backends import (
        export as canon_export,
    )
    from generative_compiler.backends import (
        fused_loop as canon_fused_loop,
    )
    from generative_compiler.backends import (
        native_dynamic_common as canon_nd_common,
    )
    from generative_compiler.backends import (
        native_jit as canon_native_jit,
    )
    from generative_compiler.backends.cpu import (
        cpu as canon_cpu,
    )
    from generative_compiler.backends.cpu import (
        native_dynamic_cpu as canon_nd_cpu,
    )
    from generative_compiler.backends.cpu import (
        scalar_cpp as canon_scalar_cpp,
    )
    from generative_compiler.backends.wasm import wasm_compile as canon_wasm
    from generative_compiler.ir import complex_lowering as canon_complex
    from generative_compiler.opt import (
        affine_passes as canon_affine,
    )
    from generative_compiler.opt import (
        batch_schedule as canon_batch,
    )
    from generative_compiler.opt import (
        contraction_egraph as canon_egraph,
    )
    from generative_compiler.opt import (
        graph_macro_tile as canon_gmt,
    )
    from generative_compiler.opt import (
        math_ir as canon_math_ir,
    )
    from generative_compiler.opt import (
        precision as canon_precision,
    )
    from generative_compiler.opt import (
        precision_search as canon_prec_search,
    )
    from generative_compiler.opt import (
        static_support as canon_static_support,
    )

    assert gc_ir.lower_complex_to_real is canon_complex.lower_complex_to_real
    assert gc_opt.optimize_tensor_math is canon_math_ir.optimize_tensor_math
    assert (
        gc_opt.search_shared_contraction_dags
        is canon_egraph.search_shared_contraction_dags
    )
    assert gc_opt.plan_affine_schedule is canon_affine.plan_affine_schedule
    assert gc_opt.analyze_batch_schedule is canon_batch.analyze_batch_schedule
    assert (
        gc_opt.analyze_plan_static_support
        is canon_static_support.analyze_plan_static_support
    )
    assert (
        gc_opt.plan_and_apply_macro_tile_remat
        is canon_gmt.plan_and_apply_macro_tile_remat
    )
    assert (
        gc_opt.search_per_region_precision
        is canon_prec_search.search_per_region_precision
    )
    assert (
        gc_opt.validate_dynamic_precision_schedule
        is canon_precision.validate_dynamic_precision_schedule
    )
    assert (
        canon_nd_common.validate_dynamic_precision_schedule
        is canon_precision.validate_dynamic_precision_schedule
    )

    assert gc_backends.export_program is canon_export.export_program
    assert gc_backends.compile_and_load is canon_native_jit.compile_and_load
    assert gc_backends.fuse_loop_stages is canon_fused_loop.fuse_loop_stages
    assert gc_cpu.emit_cpu is canon_cpu.emit_cpu
    assert gc_cpu.emit_scalar_cpp is canon_scalar_cpp.emit_scalar_cpp
    assert gc_cpu.emit_cpu_function is canon_nd_cpu.emit_cpu_function
    assert gc_cpu.CpuCompileOptions is canon_export.CpuCompileOptions
    assert gc_wasm.export_wasm_program is canon_wasm.export_wasm_program
    assert gc_wasm.WasmCompileOptions is canon_export.WasmCompileOptions


def test_legacy_shim_monkeypatch_propagates_to_canonical_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Monkeypatching a legacy tensor.<name> module mutates the canonical module."""
    import generative_compiler.backends.cpu.cpu as canon_cpu
    import generative_compiler.opt.graph_macro_tile as canon_gmt
    import generative_compiler.tensor.cpu as legacy_cpu
    import generative_compiler.tensor.graph_macro_tile as legacy_gmt

    sentinel_fn = lambda *a, **kw: 123  # noqa: E731
    monkeypatch.setattr(legacy_gmt, "compute_target_band_edge_cap", sentinel_fn)
    assert canon_gmt.compute_target_band_edge_cap is sentinel_fn

    sentinel_prep = lambda *a, **kw: None  # noqa: E731
    monkeypatch.setattr(legacy_cpu, "prepare_for_backend", sentinel_prep)
    assert canon_cpu.prepare_for_backend is sentinel_prep


def test_contraction_egraph_schedule_estimator_hook_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """opt.contraction_egraph works standalone analytically and accepts Layer 5 hooks."""
    import generative_compiler.ir as gc_ir
    from generative_compiler.backends.schedule_estimator import (
        estimate_cuda_contraction_schedule,
    )
    from generative_compiler.opt import contraction_egraph as ce

    i = gc_ir.Index("i", gc_ir.IndexSpace("M", "batch", 8))
    j = gc_ir.Index("j", gc_ir.IndexSpace("K", "component", 8))
    k = gc_ir.Index("k", gc_ir.IndexSpace("N", "component", 8))
    a = gc_ir.input_tensor("A", gc_ir.TensorSpec((i, j), "float32", role="input"))
    b = gc_ir.input_tensor("B", gc_ir.TensorSpec((j, k), "float32", role="input"))
    c = gc_ir.einsum("ij,jk->ik", a, b)
    prog = gc_ir.Program(outputs={"C": c})

    # Unregistered Layer 3 standalone analytical fallback
    monkeypatch.setattr(ce, "_SCHEDULE_ESTIMATOR_HOOK", None)
    est, status, rejections = ce._estimate_with_cuda_search(
        prog, target="cpu", duplicated=False, max_total_bytes=None
    )
    assert status == "analytical_only"
    assert est is not None
    assert est["estimated_registers_per_thread"] == 32
    assert rejections == ()

    # Registered Layer 5 CUDA schedule estimator
    monkeypatch.setattr(
        ce, "_SCHEDULE_ESTIMATOR_HOOK", estimate_cuda_contraction_schedule
    )
    est_cuda, status_cuda, _ = ce._estimate_with_cuda_search(
        prog, target="cpu", duplicated=False, max_total_bytes=None
    )
    assert status_cuda == "ok"
    assert est_cuda is not None
    assert est_cuda["estimated_registers_per_thread"] is not None
