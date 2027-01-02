"""End-to-end tests for production CPU/WASM and WebGPU ``low_ir`` kernel migration.

Verifies that normal production calls to ``compile_dynamic_program(..., backend="cpu")``
and ``compile_dynamic_program(..., backend="webgpu")`` (plus WASM bundle packing)
automatically lower eligible contiguous pointwise/fused chains, inner-axis
reductions, and axis-0 ``runtime_indexed_select`` gathers through verified,
optimized ``generative_compiler.low_ir`` ASTs without importing NumPy or CUDA.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.backends.wasm import (
    pack_cpu_resident_dynamic_bundle as pack_wasm_dynamic_bundle,
)
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    cast,
    compare,
    compile_dynamic_program,
    cos,
    divide,
    erf,
    erfc,
    execute,
    exp,
    expm1,
    input_tensor,
    log,
    log1p,
    multiply,
    reduce_sum,
    runtime_indexed_select,
    sin,
    sqrt,
    tanh,
    where,
)
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda

ROOT = Path(__file__).resolve().parents[2]
RUNTIME_INC = ROOT / "src" / "tensor"


def _idx(name: str, size: int) -> Index:
    return Index(name, IndexSpace(f"_array_extent_{size}", "matrix", size))


def _spec(indices: tuple[Index, ...], dtype: str) -> TensorSpec:
    return TensorSpec(indices, dtype=dtype, role="input")


def _build_cpu_migration_program(n_atoms: int, n_edges: int, dtype: str) -> Program:
    """Build a multi-family dynamic program exercising pointwise, reduce, and gather."""
    n = _idx("N", n_atoms)
    e = _idx("E", n_edges)
    f = _idx("F", 6)

    a = input_tensor("a", _spec((n, f), dtype))
    b = input_tensor("b", _spec((n, f), dtype))
    c = input_tensor("c", _spec((n, f), dtype))
    pos = input_tensor("pos", _spec((n, f), dtype))
    idx_map = input_tensor("idx_map", _spec((e,), "int64"))

    # Fused FMA + transcendental pointwise chain: tanh(exp(a * b + c))
    fma_chain = add(multiply(a, b), c)
    pw_chain = tanh(exp(fma_chain))

    # Unary math + divide + where + cast family
    math_mix = add(
        add(expm1(a), log(pos)),
        add(log1p(pos), sqrt(pos)),
    )
    trig_erf = add(add(sin(a), cos(b)), add(erf(c), erfc(a)))
    ratio = divide(add(pw_chain, trig_erf), add(pos, pos, coefficients=(1, 1)))
    mask = compare("greater", a, b)
    selected = where(mask, math_mix, ratio)
    other_dt = "float64" if dtype == "float32" else "float32"
    casted_back = cast(cast(selected, other_dt), dtype)

    # Contiguous inner-axis reductions (2D -> 1D and dynamic 1D -> scalar)
    row_sum = reduce_sum(pw_chain, (1,))
    total_sum = reduce_sum(row_sum, (0,))

    # Axis-0 runtime_indexed_select gather
    gathered = runtime_indexed_select(pw_chain, ((0, idx_map),), e)

    return Program(
        {
            "pw_chain": pw_chain,
            "selected": selected,
            "casted_back": casted_back,
            "row_sum": row_sum,
            "total_sum": total_sum,
            "gathered": gathered,
        }
    )


def _compile_shared_gxx(src_path: Path, out_so: Path) -> Path:
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ is not available on PATH")
    cmd = [
        gxx,
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wshadow",
        "-I",
        str(RUNTIME_INC),
        str(src_path),
        "-o",
        str(out_so),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"g++ compilation failed:\n{res.stderr}"
    return out_so


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_production_cpu_low_ir_compiled_execution_parity_and_errors(
    tmp_path: Path, dtype: str
) -> None:
    """compile_dynamic_program(..., backend='cpu') emits verified low_ir C++17 kernels with exact parity."""
    prog = _build_cpu_migration_program(n_atoms=5, n_edges=7, dtype=dtype)
    bundle = compile_dynamic_program(
        prog,
        backend="cpu",
        dynamic_axes={
            "a": {0: "N"},
            "b": {0: "N"},
            "c": {0: "N"},
            "pos": {0: "N"},
            "idx_map": {0: "E"},
        },
        symbol_order=("N", "E"),
        prefix="mig_",
    )

    # Manifest records sorted low_ir kernel names and exact count.
    low_ir_kernels = bundle.manifest["low_ir_kernels"]
    assert isinstance(low_ir_kernels, list)
    assert len(low_ir_kernels) >= 5
    assert low_ir_kernels == sorted(low_ir_kernels)
    assert bundle.manifest["low_ir_kernel_count"] == len(low_ir_kernels)
    for kname in low_ir_kernels:
        assert kname.startswith("mig_lowir_step_")
        assert f"static void {kname}(" in bundle.cpp_source

    # Verify low_ir FMA optimization genuinely fired in emitted C++17.
    assert "std::fma(" in bundle.cpp_source

    src_path = tmp_path / f"model_{dtype}.cpp"
    so_path = tmp_path / f"model_{dtype}.so"
    src_path.write_text(bundle.cpp_source, encoding="utf-8")
    _compile_shared_gxx(src_path, so_path)

    lib = ctypes.CDLL(str(so_path))
    lib.mig_model_create.restype = ctypes.c_void_p
    lib.mig_model_destroy.argtypes = [ctypes.c_void_p]
    lib.mig_model_load_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.mig_model_load_weights.restype = ctypes.c_int
    lib.mig_model_prepare.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.mig_model_prepare.restype = ctypes.c_int
    lib.mig_model_slot_ptr.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.mig_model_slot_ptr.restype = ctypes.c_void_p
    lib.mig_model_slot_bytes.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.mig_model_slot_bytes.restype = ctypes.c_size_t
    lib.mig_model_run.argtypes = [ctypes.c_void_p]
    lib.mig_model_run.restype = ctypes.c_int

    tol = 1e-5 if dtype == "float32" else 1e-12
    np_dt = np.float32 if dtype == "float32" else np.float64
    rng = np.random.default_rng(2027)
    dyn_in = bundle.manifest["dynamic_inputs"]
    out_meta = bundle.manifest["outputs"]

    ctx = lib.mig_model_create()
    try:
        if bundle.weights_blob:
            blob_buf = (ctypes.c_ubyte * len(bundle.weights_blob)).from_buffer_copy(
                bundle.weights_blob
            )
            assert (
                lib.mig_model_load_weights(ctx, blob_buf, len(bundle.weights_blob)) == 0
            )

        for n_atoms, n_edges in ((3, 5), (19, 29), (65, 97)):
            syms = (ctypes.c_int32 * 2)(n_atoms, n_edges)
            assert lib.mig_model_prepare(ctx, syms, 2) == 0
            feeds = {
                "a": rng.uniform(-0.8, 0.8, size=(n_atoms, 6)).astype(np_dt),
                "b": rng.uniform(-0.8, 0.8, size=(n_atoms, 6)).astype(np_dt),
                "c": rng.uniform(-0.5, 0.5, size=(n_atoms, 6)).astype(np_dt),
                "pos": rng.uniform(0.25, 2.5, size=(n_atoms, 6)).astype(np_dt),
                "idx_map": rng.integers(0, n_atoms, size=(n_edges,), dtype=np.int64),
            }
            for name, arr in feeds.items():
                slot = dyn_in[name]["slot"]
                raw = np.ascontiguousarray(arr).tobytes()
                assert lib.mig_model_slot_bytes(ctx, slot) == len(raw)
                ctypes.memmove(lib.mig_model_slot_ptr(ctx, slot), raw, len(raw))

            assert lib.mig_model_run(ctx) == 0

            ref_prog = _build_cpu_migration_program(n_atoms, n_edges, dtype)
            ref = execute(ref_prog, feeds).outputs
            for name, exp_val in ref.items():
                slot = out_meta[name]["slot"]
                nb = lib.mig_model_slot_bytes(ctx, slot)
                buf = (ctypes.c_ubyte * nb)()
                ctypes.memmove(buf, lib.mig_model_slot_ptr(ctx, slot), nb)
                got = np.frombuffer(buf, dtype=np_dt).reshape(exp_val.shape)
                np.testing.assert_allclose(got, exp_val, rtol=tol, atol=tol)

        # Out-of-bounds gather index must fail closed with negative error code.
        syms_oob = (ctypes.c_int32 * 2)(4, 3)
        assert lib.mig_model_prepare(ctx, syms_oob, 2) == 0
        oob_feeds = {
            "a": np.ones((4, 6), dtype=np_dt) * np_dt(0.2),
            "b": np.ones((4, 6), dtype=np_dt) * np_dt(0.3),
            "c": np.ones((4, 6), dtype=np_dt) * np_dt(0.1),
            "pos": np.ones((4, 6), dtype=np_dt),
            "idx_map": np.array([0, 4, 1], dtype=np.int64),
        }
        for name, arr in oob_feeds.items():
            slot = dyn_in[name]["slot"]
            raw = np.ascontiguousarray(arr).tobytes()
            ctypes.memmove(lib.mig_model_slot_ptr(ctx, slot), raw, len(raw))
        assert lib.mig_model_run(ctx) < 0

        # Domain error (log of negative value) must also fail closed.
        bad_pos = oob_feeds["pos"].copy()
        bad_pos[1, 2] = np_dt(-1.0)
        dom_feeds = {
            **oob_feeds,
            "pos": bad_pos,
            "idx_map": np.array([0, 1, 2], dtype=np.int64),
        }
        for name, arr in dom_feeds.items():
            slot = dyn_in[name]["slot"]
            raw = np.ascontiguousarray(arr).tobytes()
            ctypes.memmove(lib.mig_model_slot_ptr(ctx, slot), raw, len(raw))
        assert lib.mig_model_run(ctx) < 0

        # Divide-by-zero must fail closed with negative error code.
        zero_pos = oob_feeds["pos"].copy()
        zero_pos[0, 0] = np_dt(0.0)
        div0_feeds = {
            **oob_feeds,
            "pos": zero_pos,
            "idx_map": np.array([0, 1, 2], dtype=np.int64),
        }
        for name, arr in div0_feeds.items():
            slot = dyn_in[name]["slot"]
            raw = np.ascontiguousarray(arr).tobytes()
            ctypes.memmove(lib.mig_model_slot_ptr(ctx, slot), raw, len(raw))
        assert lib.mig_model_run(ctx) < 0
    finally:
        lib.mig_model_destroy(ctx)


def test_low_ir_optimization_passes_contract_fma_in_cpu_and_webgpu() -> None:
    """Directly verify low_ir optimize_kernel reports FMA contraction for both CPU and WebGPU."""
    from generative_compiler.backends.cpu._low_ir_cpu_kernels import (
        try_emit_low_ir_cpu_step,
    )
    from generative_compiler.backends.webgpu._low_ir_wgsl_kernels import (
        try_emit_low_ir_wgsl_step,
    )
    from generative_compiler.ir.dynamic_symbolic import propagate_symbolic_shapes

    n = _idx("N", 4)
    f = _idx("F", 8)
    a = input_tensor("a", _spec((n, f), "float32"))
    b = input_tensor("b", _spec((n, f), "float32"))
    c = input_tensor("c", _spec((n, f), "float32"))
    y = tanh(add(multiply(a, b), c))
    prog = Program({"y": y})
    plan = plan_cuda(
        prog,
        cuda_target_info("sm_80"),
        schedule=TensorSchedule(views=True, fuse=True, direct_gemm=True),
    )
    sym_shapes, _ = propagate_symbolic_shapes(
        plan,
        {"a": {0: "N"}, "b": {0: "N"}, "c": {0: "N"}},
        ("N",),
    )
    out_step = dict(plan.outputs)["y"]

    cpu_k = try_emit_low_ir_cpu_step(
        plan,
        out_step,
        sym_shapes=sym_shapes,
        sym_ids={"N": 0},
        uniform_constants={},
        step_arena_and_offset=lambda idx: (
            "ctx->dynamic_arena",
            f"ctx->dyn_offsets[{idx}]",
        ),
        prefix="opt_",
    )
    assert cpu_k is not None
    assert cpu_k.pass_report.fmas_contracted >= 1
    assert "std::fma(" in cpu_k.cpp_source

    wgsl_k = try_emit_low_ir_wgsl_step(
        plan,
        out_step,
        sym_shapes=sym_shapes,
        sym_ids={"N": 0},
        uniform_constants={},
        out_meta_idx=4,
    )
    assert wgsl_k is not None
    assert wgsl_k.pass_report.fmas_contracted >= 1
    assert "fma(" in wgsl_k.wgsl_source


def test_production_webgpu_low_ir_shaders_fma_and_dispatch_bindings() -> None:
    """compile_dynamic_program(..., backend='webgpu') emits verified low_ir WGSL shaders with fma()."""
    n = _idx("N", 8)
    f = _idx("F", 6)
    a = input_tensor("a", _spec((n, f), "float32"))
    b = input_tensor("b", _spec((n, f), "float32"))
    c = input_tensor("c", _spec((n, f), "float32"))
    pos = input_tensor("pos", _spec((n, f), "float32"))

    # Fused FMA chain + unary/binary pointwise + where + inner-axis reductions.
    fma_out = tanh(add(multiply(a, b), c))
    div_out = divide(exp(fma_out), sqrt(pos))
    cond = compare("greater", a, b)
    sel_out = where(cond, fma_out, div_out)
    row_sum = reduce_sum(sel_out, (1,))
    total_sum = reduce_sum(row_sum, (0,))

    prog = Program(
        {
            "fma_out": fma_out,
            "sel_out": sel_out,
            "row_sum": row_sum,
            "total_sum": total_sum,
        }
    )
    bundle = compile_dynamic_program(
        prog,
        backend="webgpu",
        dynamic_axes={"a": {0: "N"}, "b": {0: "N"}, "c": {0: "N"}, "pos": {0: "N"}},
        symbol_order=("N",),
    )

    plan_json = bundle.plan_json
    wgsl = bundle.wgsl_source

    low_ir_kernels = plan_json["low_ir_kernels"]
    assert isinstance(low_ir_kernels, list)
    assert len(low_ir_kernels) >= 4
    assert low_ir_kernels == sorted(low_ir_kernels)
    assert plan_json["low_ir_kernel_count"] == len(low_ir_kernels)

    # Verify low_ir FMA optimization genuinely fired in emitted WGSL.
    assert "fma(" in wgsl

    # Verify WebGPU 1.0 bindings, balanced syntax, and zero leaked placeholders.
    assert "@group(0) @binding(0) var<uniform> params: StepParams;" in wgsl
    assert "@group(0) @binding(1) var<storage, read> weights_arena: array<u32>;" in wgsl
    assert (
        "@group(0) @binding(2) var<storage, read_write> work_arena: array<u32>;" in wgsl
    )
    assert "@group(0) @binding(3) var<storage, read> slot_meta: array<u32>;" in wgsl
    assert plan_json["max_storage_buffers"] == 3
    assert "enable subgroups;" not in wgsl
    assert "enable f16;" not in wgsl
    assert "__gqc_in_" not in wgsl
    assert "__gqc_out_" not in wgsl
    assert "_params." not in wgsl
    assert wgsl.count("{") == wgsl.count("}")
    assert wgsl.count("(") == wgsl.count(")")

    # Every migrated low_ir kernel matches an @compute entry point and a plan_json dispatch.
    dispatches_by_ep = {d["entry_point"]: d for d in plan_json["dispatches"]}
    for kname in low_ir_kernels:
        assert f"@compute @workgroup_size(128, 1, 1)\nfn {kname}(" in wgsl
        assert kname in dispatches_by_ep
        disp = dispatches_by_ep[kname]
        assert disp["module"] == "main"
        assert disp["workgroup_size"] == 128


def test_wasm_bundle_emits_low_ir_kernels_without_cuda() -> None:
    """WASM dynamic packing shares the verified low_ir CPU C++17 kernel path."""
    n = _idx("N", 4)
    f = _idx("F", 4)
    a = input_tensor("a", _spec((n, f), "float32"))
    b = input_tensor("b", _spec((n, f), "float32"))
    c = input_tensor("c", _spec((n, f), "float32"))
    y = reduce_sum(tanh(add(multiply(a, b), c)), (1,))
    prog = Program({"y": y})
    plan = plan_cuda(
        prog,
        cuda_target_info("sm_80"),
        schedule=TensorSchedule(views=True, fuse=True, direct_gemm=True),
    )
    bundle = pack_wasm_dynamic_bundle(
        plan,
        dynamic_axes={"a": {0: "N"}, "b": {0: "N"}, "c": {0: "N"}},
        symbol_order=("N",),
        prefix="wasm_",
    )
    assert bundle.manifest["low_ir_kernel_count"] >= 1
    assert all(
        k.startswith("wasm_lowir_step_") for k in bundle.manifest["low_ir_kernels"]
    )
    assert "std::fma(" in bundle.cpp_source
    assert "__global__" not in bundle.cpp_source


def test_numpy_free_aot_codegen_for_cpu_and_webgpu_low_ir() -> None:
    """Production CPU and WebGPU low_ir AOT emission must succeed with sys.modules['numpy'] = None."""
    script = """
import sys
sys.modules["numpy"] = None

from generative_compiler.ir import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    exp,
    input_tensor,
    multiply,
    reduce_sum,
    runtime_indexed_select,
    tanh,
)
from generative_compiler.backends import compile_dynamic_program

n = Index("n", IndexSpace("_array_extent_4", "matrix", 4))
e = Index("e", IndexSpace("_array_extent_6", "matrix", 6))
f = Index("f", IndexSpace("_array_extent_5", "matrix", 5))
a = input_tensor("a", TensorSpec((n, f), dtype="float32", role="input"))
b = input_tensor("b", TensorSpec((n, f), dtype="float32", role="input"))
c = input_tensor("c", TensorSpec((n, f), dtype="float32", role="input"))
idx = input_tensor("idx", TensorSpec((e,), dtype="int64", role="input"))

y = tanh(exp(add(multiply(a, b), c)))
r = reduce_sum(y, (1,))
g = runtime_indexed_select(y, ((0, idx),), e)
prog = Program({"y": y, "r": r, "g": g})

cpu_b = compile_dynamic_program(
    prog,
    backend="cpu",
    dynamic_axes={"a": {0: "N"}, "b": {0: "N"}, "c": {0: "N"}, "idx": {0: "E"}},
    symbol_order=("N", "E"),
)
assert cpu_b.manifest["low_ir_kernel_count"] >= 3
assert "std::fma(" in cpu_b.cpp_source

wgpu_b = compile_dynamic_program(
    Program({"y": y, "r": r}),
    backend="webgpu",
    dynamic_axes={"a": {0: "N"}, "b": {0: "N"}, "c": {0: "N"}},
    symbol_order=("N",),
)
assert wgpu_b.plan_json["low_ir_kernel_count"] >= 2
assert "fma(" in wgpu_b.wgsl_source
assert "numpy" not in sys.modules or sys.modules["numpy"] is None
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "python")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"NumPy-free AOT check failed:\n{proc.stderr}"
