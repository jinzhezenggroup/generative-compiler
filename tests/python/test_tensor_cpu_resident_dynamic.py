"""Executable tests for optimized dynamic-extent CPU/WASM resident lowering."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    compile_and_load,
    constant,
    einsum,
    execute,
    input_tensor,
    multiply,
    optimize,
    reduce_sum,
    runtime_indexed_max,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    transpose,
)
from generative_compiler.tensor.cpu_resident_dynamic_emit import (
    pack_cpu_resident_dynamic_bundle,
)
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.ir import atan2, concat

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]
TARGET = cuda_target_info("sm_80")


def _idx(name: str, size: int) -> Index:
    return Index(name, IndexSpace(f"_array_extent_{size}", "matrix", size))


def _spec(indices: tuple[Index, ...], dtype: str = "float64") -> TensorSpec:
    return TensorSpec(indices, dtype=dtype, role="input")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_dynamic_vector_contractions(tmp_path: Path, dtype: str) -> None:
    """Both vector orientations and both matrix layouts must keep the exact K order."""
    b, m, k = _idx("b", 3), _idx("m", 131), _idx("k", 37)
    a = input_tensor("a", _spec((b, m, k), dtype))
    at = input_tensor("at", _spec((b, k, m), dtype))
    x = input_tensor("x", _spec((b, k), dtype))
    prog = Program(
        {
            "ax": einsum("bmk,bk->bm", a, x, coefficient="-5/8"),
            "xa": einsum("bk,bkm->bm", x, at, coefficient="-3/8"),
            "atx": einsum("bkm,bk->bm", at, x),
            "xat": einsum("bk,bmk->bm", x, a),
            "dot": einsum("bk,bk->b", x, x),
        }
    )
    runner = compile_and_load(
        prog,
        backend="cpu",
        dynamic_axes={"a": {1: "M"}, "at": {2: "M"}},
        symbol_order=("M",),
        cache_dir=tmp_path,
    )
    rng = np.random.default_rng(710)
    try:
        assert runner.manifest["gemm_steps"] == 5
        for rows in (0, 1, 3, 4, 128, 131):
            mat = rng.normal(size=(3, rows, 37)).astype(dtype)
            vec = rng.normal(size=(3, 37)).astype(dtype)
            feeds = {"a": mat, "at": mat.transpose(0, 2, 1).copy(), "x": vec}
            got = runner.run(feeds)
            # Separate multiplies and additions match -ffp-contract=off, unlike BLAS.
            ref = np.zeros((3, rows), dtype=dtype)
            dot = np.zeros(3, dtype=dtype)
            for j in range(37):
                ref += mat[:, :, j] * vec[:, None, j]
                dot += vec[:, j] * vec[:, j]
            for name, scale in (("ax", -0.625), ("xa", -0.375), ("atx", 1), ("xat", 1)):
                np.testing.assert_array_equal(got[name], ref * scale)
            np.testing.assert_array_equal(got["dot"], dot)

        # Validate both full groups and the scalar tail, and catch an overflow
        # produced by finite operands inside the last partial strip.
        for idx in (0, 15, -1):
            bad = mat.copy()
            bad.flat[idx] = np.nan
            with pytest.raises(RuntimeError, match="Native CPU execution failed"):
                runner.run({**feeds, "a": bad})
        feeds["at"][-1, 0, -1] = np.finfo(dtype).max
        vec[-1, 0] = 2
        with pytest.raises(RuntimeError, match="Native CPU execution failed"):
            runner.run(feeds)
    finally:
        runner.close()


def _build_dynamic_program(n_atoms: int, n_edges: int) -> Program:
    n = _idx("N", n_atoms)
    e = _idx("E", n_edges)
    f = _idx("F", 12)
    f2 = _idx("F2", 24)
    h = _idx("H", 4)
    d = _idx("D", 5)
    k = _idx("K", 3)

    node_x = input_tensor("node_x", _spec((n, f)))
    src_idx = input_tensor("src_idx", _spec((e,), dtype="int64"))
    dst_idx = input_tensor("dst_idx", _spec((e,), dtype="int64"))
    edge_w = input_tensor("edge_w", _spec((e, f)))
    t4 = input_tensor("t4", _spec((e, h, d, k)))
    u3 = input_tensor("u3", _spec((h, d, k)))
    v_sz = input_tensor("v_sz", _spec((n,)))
    neg1 = constant((-1,) * n_atoms, TensorSpec((n,), role="constant", dtype="float64"))

    h_src = runtime_indexed_select(node_x, ((0, src_idx),), e)
    h_dst = runtime_indexed_select(node_x, ((0, dst_idx),), e)
    msg = multiply(add(h_src, h_dst, coefficients=(1, -1)), edge_w)
    cat_e = concat((h_src, msg), 1, f2)
    agg_sum = runtime_indexed_scatter_add(msg, ((0, dst_idx),), (n, f))
    agg_max = runtime_indexed_max(node_x, msg, ((0, dst_idx),))
    tr_2d = transpose(cat_e, (1, 0))
    tr_3d = transpose(t4, (0, 1, 3, 2))
    ein_e = einsum("ehdk,hdk->eh", t4, u3, coefficient=-1)
    red_e = reduce_sum(cat_e, (1,))
    red_rev = reduce_sum(t4, (3, 2))
    sz_add = atan2(add(v_sz, v_sz), neg1)
    sz_neg = atan2(add(v_sz, coefficients=(-1,)), neg1)
    return Program(
        {
            "agg_sum": agg_sum,
            "agg_max": agg_max,
            "tr_2d": tr_2d,
            "tr_3d": tr_3d,
            "ein_e": ein_e,
            "red_e": red_e,
            "red_rev": red_rev,
            "sz_add": sz_add,
            "sz_neg": sz_neg,
        }
    )


@pytest.mark.parametrize("threaded", [False, True])
def test_dynamic_resident_optimized_fast_paths_parity_and_errors(
    tmp_path: Path, required_native_cxx: NativeCxx, threaded: bool
) -> None:
    """Verify scatter/gather/concat/transpose/hoisted einsum/reduce and OOB/empty handling."""
    prog_trace = _build_dynamic_program(7, 13)
    plan = plan_cuda(
        optimize(prog_trace),
        TARGET,
        schedule=TensorSchedule(views=False, fuse=False, direct_gemm=True),
    )
    bundle = pack_cpu_resident_dynamic_bundle(
        plan,
        dynamic_axes={
            "node_x": {0: "N"},
            "src_idx": {0: "E"},
            "dst_idx": {0: "E"},
            "edge_w": {0: "E"},
            "t4": {0: "E"},
            "v_sz": {0: "N"},
        },
        symbol_order=("N", "E"),
        prefix="dopt_",
    )
    assert "dyn_tiled_transpose_2d" in bundle.cpp_source
    assert "std::memmove" in bundle.cpp_source

    sub = tmp_path / ("mt" if threaded else "st")
    sub.mkdir(parents=True, exist_ok=True)
    src = sub / "dyn.cpp"
    src.write_text(bundle.cpp_source, encoding="utf-8")
    flags = [
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wshadow",
        "-ffp-contract=off",
        "-I",
        str(ROOT / "src" / "tensor"),
    ]
    if threaded:
        flags += ["-DGENERATIVEQC_CPU_RESIDENT_THREADS", "-pthread"]
    so = required_native_cxx.build_shared([src], sub / "dyn.so", compile_args=flags)
    lib = ctypes.CDLL(str(so))
    lib.dopt_model_create.restype = ctypes.c_void_p
    lib.dopt_model_destroy.argtypes = [ctypes.c_void_p]
    lib.dopt_model_load_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.dopt_model_load_weights.restype = ctypes.c_int
    lib.dopt_model_prepare.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.dopt_model_prepare.restype = ctypes.c_int
    lib.dopt_model_slot_ptr.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.dopt_model_slot_ptr.restype = ctypes.c_void_p
    lib.dopt_model_slot_bytes.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.dopt_model_slot_bytes.restype = ctypes.c_size_t
    lib.dopt_model_run.argtypes = [ctypes.c_void_p]
    lib.dopt_model_run.restype = ctypes.c_int

    rng = np.random.default_rng(1201)
    ctx = lib.dopt_model_create()
    try:
        if bundle.weights_blob:
            blob_buf = (ctypes.c_ubyte * len(bundle.weights_blob)).from_buffer_copy(
                bundle.weights_blob
            )
            assert (
                lib.dopt_model_load_weights(ctx, blob_buf, len(bundle.weights_blob))
                == 0
            )
        dyn_in = bundle.manifest["dynamic_inputs"]
        out_meta = bundle.manifest["outputs"]

        for n_atoms, n_edges in ((1, 0), (5, 11), (37, 69)):
            syms = (ctypes.c_int32 * 2)(n_atoms, n_edges)
            assert lib.dopt_model_prepare(ctx, syms, 2) == 0
            feeds = {
                "node_x": rng.normal(size=(n_atoms, 12)),
                "src_idx": rng.integers(0, n_atoms, size=(n_edges,), dtype=np.int64),
                "dst_idx": rng.integers(0, n_atoms, size=(n_edges,), dtype=np.int64),
                "edge_w": rng.normal(size=(n_edges, 12)),
                "t4": rng.normal(size=(n_edges, 4, 5, 3)),
                "u3": rng.normal(size=(4, 5, 3)),
                "v_sz": np.resize(np.array([-0.0, +0.0]), (n_atoms,)),
            }
            for name, arr in feeds.items():
                slot = dyn_in[name]["slot"]
                raw = np.ascontiguousarray(arr).tobytes()
                assert lib.dopt_model_slot_bytes(ctx, slot) == len(raw)
                if raw:
                    ctypes.memmove(lib.dopt_model_slot_ptr(ctx, slot), raw, len(raw))
            assert lib.dopt_model_run(ctx) == 0
            ref_prog = _build_dynamic_program(n_atoms, n_edges)
            ref = execute(ref_prog, feeds).outputs
            for name, exp_val in ref.items():
                slot = out_meta[name]["slot"]
                nb = lib.dopt_model_slot_bytes(ctx, slot)
                buf = (ctypes.c_ubyte * nb)()
                if nb:
                    ctypes.memmove(buf, lib.dopt_model_slot_ptr(ctx, slot), nb)
                got = np.frombuffer(buf, dtype=np.float64).reshape(exp_val.shape)
                if name.startswith("sz_") or exp_val.size == 0:
                    np.testing.assert_array_equal(got, exp_val)
                    np.testing.assert_array_equal(np.signbit(got), np.signbit(exp_val))
                else:
                    np.testing.assert_allclose(got, exp_val, rtol=1e-12, atol=1e-12)

        # Out-of-bounds runtime index must fail closed with negative error code.
        syms_oob = (ctypes.c_int32 * 2)(4, 3)
        assert lib.dopt_model_prepare(ctx, syms_oob, 2) == 0
        oob_feeds = {
            "node_x": np.ones((4, 12)),
            "src_idx": np.array([0, 4, 1], dtype=np.int64),
            "dst_idx": np.array([0, 1, 2], dtype=np.int64),
            "edge_w": np.ones((3, 12)),
            "t4": np.ones((3, 4, 5, 3)),
            "u3": np.ones((4, 5, 3)),
            "v_sz": np.zeros(4),
        }
        for name, arr in oob_feeds.items():
            slot = dyn_in[name]["slot"]
            raw = np.ascontiguousarray(arr).tobytes()
            ctypes.memmove(lib.dopt_model_slot_ptr(ctx, slot), raw, len(raw))
        assert lib.dopt_model_run(ctx) < 0
    finally:
        lib.dopt_model_destroy(ctx)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_blis_gemm_and_simd_gemv_bit_exact_across_isa_and_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: str
) -> None:
    """Verify BLIS GEMM, SIMD GEMV, and MT splits match generic scalar bit-for-bit."""
    from generative_compiler.common.cpu_dispatch import (
        detect_cpu_features,
        select_cpu_target,
    )
    from generative_compiler.common.cpu_target import CPU_TARGETS

    # Exercise multi-KC (k=133 > KC=128) and partial MR/NR edge tiles for all
    # four transpose layouts, plus multi-threaded m==1 GEMV and short-wide GEMM.
    m, n, k = _idx("m", 53), _idx("n", 103), _idx("k", 133)
    ms, ns, ks = _idx("ms", 8), _idx("ns", 128), _idx("ks", 256)
    g1, gn, gk = _idx("g1", 1), _idx("gn", 512), _idx("gk", 512)

    a = input_tensor("a", _spec((m, k), dtype))
    at = input_tensor("at", _spec((k, m), dtype))
    b = input_tensor("b", _spec((k, n), dtype))
    bt = input_tensor("bt", _spec((n, k), dtype))
    sa = input_tensor("sa", _spec((ms, ks), dtype))
    sb = input_tensor("sb", _spec((ks, ns), dtype))
    gx = input_tensor("gx", _spec((g1, gk), dtype))
    gm = input_tensor("gm", _spec((gk, gn), dtype))
    gv = input_tensor("gv", _spec((gk,), dtype))

    prog = Program(
        {
            "nn": einsum("mk,kn->mn", a, b, coefficient="-5/8"),
            "nt": einsum("mk,nk->mn", a, bt, coefficient="-5/8"),
            "tn": einsum("km,kn->mn", at, b, coefficient="-5/8"),
            "tt": einsum("km,nk->mn", at, bt, coefficient="-5/8"),
            "short_wide": einsum("mk,kn->mn", sa, sb),
            "mt_gemv_t": einsum("ik,kn->in", gx, gm),
            "gemv_n": einsum("kn,n->k", gm, gv),
        }
    )

    rng = np.random.default_rng(2028)
    a_np = rng.normal(size=(53, 133)).astype(dtype)
    b_np = rng.normal(size=(133, 103)).astype(dtype)
    sa_np = rng.normal(size=(8, 256)).astype(dtype)
    sb_np = rng.normal(size=(256, 128)).astype(dtype)
    gx_np = rng.normal(size=(1, 512)).astype(dtype)
    gm_np = rng.normal(size=(512, 512)).astype(dtype)
    gv_np = rng.normal(size=(512,)).astype(dtype)
    feeds = {
        "a": a_np,
        "at": np.ascontiguousarray(a_np.T),
        "b": b_np,
        "bt": np.ascontiguousarray(b_np.T),
        "sa": sa_np,
        "sb": sb_np,
        "gx": gx_np,
        "gm": gm_np,
        "gv": gv_np,
    }

    monkeypatch.setenv("GENERATIVEQC_CPU_TARGET", "generic")
    runner_generic = compile_and_load(
        prog, backend="cpu", threaded_cpu=False, cache_dir=tmp_path
    )
    monkeypatch.delenv("GENERATIVEQC_CPU_TARGET", raising=False)
    runner_native = compile_and_load(
        prog, backend="cpu", threaded_cpu=False, cache_dir=tmp_path
    )
    runner_mt = compile_and_load(
        prog, backend="cpu", threaded_cpu=True, cache_dir=tmp_path
    )
    try:
        # Cache isolation: host SIMD target must not alias generic .so.
        selected = select_cpu_target(CPU_TARGETS, detect_cpu_features()).selected_target
        if selected != "generic":
            assert runner_generic.so_path != runner_native.so_path

        out_generic = runner_generic.run(feeds)
        out_native = runner_native.run(feeds)
        out_mt = runner_mt.run(feeds)

        # Bit-for-bit identical across generic scalar, host AVX2/AVX-512, and MT.
        for key in out_generic:
            np.testing.assert_array_equal(out_native[key], out_generic[key])
            np.testing.assert_array_equal(out_mt[key], out_generic[key])

        # Exact ascending-k reference check for NN/NT/TN/TT (all 4 must match).
        ref_mn = np.zeros((53, 103), dtype=dtype)
        for p in range(133):
            ref_mn += a_np[:, p : p + 1] * b_np[p : p + 1, :]
        ref_mn = ref_mn * np.dtype(dtype).type(-0.625)
        for key in ("nn", "nt", "tn", "tt"):
            np.testing.assert_array_equal(out_native[key], ref_mn)

        # Overflow inside the second KC slab (p=130) must fail closed.
        bad_a = a_np.copy()
        bad_a[0, 130] = np.finfo(dtype).max
        bad_b = b_np.copy()
        bad_b[130, 0] = np.dtype(dtype).type(4.0)
        with pytest.raises(RuntimeError, match="Native CPU execution failed"):
            runner_mt.run({**feeds, "a": bad_a, "b": bad_b})

        # Non-finite error inside column-split threaded m==1 GEMV must fail closed.
        bad_gm = gm_np.copy()
        bad_gm[-1, -1] = np.nan
        with pytest.raises(RuntimeError, match="Native CPU execution failed"):
            runner_mt.run({**feeds, "gm": bad_gm})
    finally:
        runner_generic.close()
        runner_native.close()
        runner_mt.close()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cpu_model_run_bound_zerocopy_aliasing_and_simd_validate(
    tmp_path: Path, dtype: str
) -> None:
    """Exercise zero-copy CPU model_run_bound, aliasing fallback, and SIMD validate_real_span."""
    from generative_compiler.tensor import broadcast

    # Large dynamic shape (> 4 KiB) hits the zero-copy model_run_bound path in run()
    # as well as run_raw_ptrs(). Include identity pass-through, aliased outputs,
    # and a constant output to exercise bindable=false arena fallback.
    n = _idx("n", 64)
    c = _idx("c", 16)
    x = input_tensor("x", _spec((n, c), dtype))
    k_const = constant(("5/2",) * 16, TensorSpec((c,), dtype=dtype, role="constant"))
    k_bcast = broadcast(k_const, (n, c), (1,))
    scaled = add(
        add(x, x, coefficients=("3/2", "3/2")),
        k_bcast,
    )
    prog = Program(
        {
            "y": scaled,
            "y_alias": scaled,
            "x_id": x,
            "const_out": k_const,
        }
    )

    runner = compile_and_load(
        prog,
        backend="cpu",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        cache_dir=tmp_path,
    )
    rng = np.random.default_rng(31415)
    try:
        # 1. Read-only large input via run() (zero-copy > 4 KiB path).
        x_np = rng.normal(size=(71, 16)).astype(dtype)
        x_ro = x_np.copy()
        x_ro.setflags(write=False)
        out = runner.run({"x": x_ro})
        exp_y = x_np * np.dtype(dtype).type(3.0) + np.dtype(dtype).type(2.5)
        np.testing.assert_allclose(out["y"], exp_y, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(out["y_alias"], out["y"])
        np.testing.assert_array_equal(out["x_id"], x_np)
        np.testing.assert_array_equal(
            out["const_out"], np.full((16,), 2.5, dtype=dtype)
        )

        # 2. Zero-sized dynamic extent via run() and run_raw_ptrs().
        x_empty = np.empty((0, 16), dtype=dtype)
        out_empty = runner.run({"x": x_empty})
        assert out_empty["y"].shape == (0, 16)
        assert out_empty["const_out"].shape == (16,)

        # 3. SIMD validate_real_span catches NaN/Inf in both bulk and tail lanes.
        for bad_idx in (0, 15, 31, 63, -1):
            bad_x = x_np.copy()
            bad_x.flat[bad_idx] = np.nan if bad_idx % 2 == 0 else np.inf
            with pytest.raises(RuntimeError, match="Native CPU execution failed"):
                runner.run({"x": bad_x})

        # 4. In-place aliasing in run_raw_ptrs() (out_buf IS in_buf) must stay safe.
        y_inplace = x_np.copy()
        y_alias_buf = np.empty_like(x_np)
        x_id_buf = np.empty_like(x_np)
        c_buf = np.empty((16,), dtype=dtype)
        runner.run_raw_ptrs(
            {"x": (y_inplace.ctypes.data, y_inplace.nbytes, False)},
            {
                "y": (y_inplace.ctypes.data, y_inplace.nbytes, False),
                "y_alias": (y_alias_buf.ctypes.data, y_alias_buf.nbytes, False),
                "x_id": (x_id_buf.ctypes.data, x_id_buf.nbytes, False),
                "const_out": (c_buf.ctypes.data, c_buf.nbytes, False),
            },
            sym_extents=(71,),
        )
        np.testing.assert_allclose(y_inplace, exp_y, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(y_alias_buf, y_inplace)
        np.testing.assert_array_equal(x_id_buf, x_np)
        np.testing.assert_array_equal(c_buf, np.full((16,), 2.5, dtype=dtype))

        # 5. Error handling in run_raw_ptrs() bound path.
        with pytest.raises(ValueError, match="device pointer"):
            runner.run_raw_ptrs(
                {"x": (x_np.ctypes.data, x_np.nbytes, True)},
                {"y": (y_alias_buf.ctypes.data, y_alias_buf.nbytes, False)},
                sym_extents=(71,),
            )
        with pytest.raises(ValueError, match="Input 'x' byte size mismatch"):
            runner.run_raw_ptrs(
                {"x": (x_np.ctypes.data, x_np.nbytes - 8, False)},
                {"y": (y_alias_buf.ctypes.data, y_alias_buf.nbytes, False)},
                sym_extents=(71,),
            )
        with pytest.raises(ValueError, match="Output 'y' byte size mismatch"):
            runner.run_raw_ptrs(
                {"x": (x_np.ctypes.data, x_np.nbytes, False)},
                {"y": (y_alias_buf.ctypes.data, y_alias_buf.nbytes - 8, False)},
                sym_extents=(71,),
            )
        with pytest.raises(RuntimeError, match="Null buffer pointer"):
            runner.run_raw_ptrs(
                {"x": (0, x_np.nbytes, False)},
                {"y": (y_alias_buf.ctypes.data, y_alias_buf.nbytes, False)},
                sym_extents=(71,),
            )
    finally:
        runner.close()
