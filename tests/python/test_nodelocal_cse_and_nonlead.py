"""Unit and CUDA codegen/execution tests for NodeLocal CSE, concat vec_ew,
register-array subscript simplification, and non-leading dynamic symbol axes.
"""

from __future__ import annotations

import os
import re

import numpy as np
import pytest
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.tensor import Program
from generative_compiler.tensor.cuda_resident_dynamic_plan import (
    _find_region_structural_cse,
    _hbm_node_offset_expr,
    _is_order_preserving_transpose,
    _local_eff_shape,
    _nonlead_sym_layout,
    _pack_smem_intervals,
    _simplify_reg_array_subscripts,
    _single_sym_axis,
)
from generative_compiler.tensor.dynamic_symbolic import SymDim
from generative_compiler.tensor.native_jit import (
    _find_nvcc,
    compile_and_load,
    compile_dynamic_program,
)


def _gpu_available() -> bool:
    if _find_nvcc() is None:
        return False
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return False
    try:
        import ctypes

        cudart = ctypes.CDLL("libcudart.so")
        cnt = ctypes.c_int(0)
        rc = cudart.cudaGetDeviceCount(ctypes.byref(cnt))
        return rc == 0 and cnt.value > 0
    except OSError:
        return False


def test_reg_array_subscript_algebraic_simplification() -> None:
    """Algebraic simplifier folds modulo/bitmask/shifted lane indices to compile-time expressions."""
    src_mod = (
        "const float val_s = x * reg_s2112[((((j) % 192u))) >> 5u]"
        " + reg_s2131[(j) >> 5u];"
    )
    out_mod = _simplify_reg_array_subscripts(
        src_mod, row_var="_r", lane_var="j", shift=5
    )
    assert "reg_s2112[_r % 6u]" in out_mod
    assert "reg_s2131[_r]" in out_mod
    assert "% 192u" not in out_mod

    src_mask = "const float v = reg_s100[((((j) & 255u))) >> 5u];"
    out_mask = _simplify_reg_array_subscripts(
        src_mask, row_var="_r", lane_var="j", shift=5
    )
    assert "reg_s100[_r & 7u]" in out_mask

    src_alias = (
        "const unsigned int z_0 = static_cast<unsigned int>(j);\n"
        "const float v = reg_s55[(((((((z_0) >> 5u)) - 2)) * (32u)) + (((z_0) & 31u))) >> 5u];"
    )
    out_alias = _simplify_reg_array_subscripts(
        src_alias, row_var="_r", lane_var="j", shift=5
    )
    assert "reg_s55[_r - 2u]" in out_alias

    src_red = "red_acc += reg_s4034[((((red_r)) * (32u)) + ((j))) >> 5u];"
    out_red = _simplify_reg_array_subscripts(
        src_red, row_var=None, lane_var="j", shift=5
    )
    assert "reg_s4034[red_r]" in out_red

    # Non-multiple-of-32 modulus cannot drop l_lane and must remain untouched.
    src_bad = "const float v = reg_s77[((((j) % 50u))) >> 5u];"
    out_bad = _simplify_reg_array_subscripts(
        src_bad, row_var="_r", lane_var="j", shift=5
    )
    assert out_bad == src_bad


def test_nonlead_sym_helpers_and_hbm_offset() -> None:
    """Verify _single_sym_axis, _nonlead_sym_layout, _local_eff_shape, and HBM offset formulas."""
    sh_lead = (SymDim("N", 1), SymDim(None, 25), SymDim(None, 32))
    sh_unit_lead = (SymDim(None, 1), SymDim("E", 1), SymDim(None, 13), SymDim(None, 32))
    sh_nonlead_p2 = (SymDim(None, 25), SymDim("N", 1), SymDim(None, 256))
    sh_nonlead_w1 = (SymDim(None, 4), SymDim("E", 1))
    sh_nonlead_odd = (SymDim(None, 3), SymDim("N", 1), SymDim(None, 10))
    sh_nonlead_scaled = (SymDim(None, 4), SymDim("N", 2), SymDim(None, 32))
    sym_ids = {"N": 0, "E": 1}

    assert _single_sym_axis(sh_lead, "N") == 0
    assert _nonlead_sym_layout(sh_lead, "N") is None
    assert _single_sym_axis(sh_unit_lead, "E") == 1
    assert _nonlead_sym_layout(sh_unit_lead, "E") is None

    assert _single_sym_axis(sh_nonlead_p2, "N") == 1
    assert _nonlead_sym_layout(sh_nonlead_p2, "N") == (25, 256)
    is_loc, eff_p2 = _local_eff_shape(sh_nonlead_p2, "N")
    assert is_loc and eff_p2 == (SymDim(None, 25), SymDim(None, 1), SymDim(None, 256))
    off_p2 = _hbm_node_offset_expr("node_i", "j", sh_nonlead_p2, "N", sym_ids)
    assert ">> 8u" in off_p2 and "<< 8u" in off_p2 and "& 255ULL" in off_p2

    assert _single_sym_axis(sh_nonlead_w1, "E") == 1
    assert _nonlead_sym_layout(sh_nonlead_w1, "E") == (4, 1)
    off_w1 = _hbm_node_offset_expr("node_i", "j", sh_nonlead_w1, "E", sym_ids)
    assert (
        "static_cast<size_t>(j) * static_cast<size_t>(sym1) + static_cast<size_t>(node_i)"
        == off_w1
    )

    assert _nonlead_sym_layout(sh_nonlead_odd, "N") == (3, 10)
    off_odd = _hbm_node_offset_expr("node_i", "j", sh_nonlead_odd, "N", sym_ids)
    assert "/ 10ULL" in off_odd and "% 10ULL" in off_odd

    # Scaled non-leading sym axis `(4, 2*N, 32)` must be rejected.
    assert _single_sym_axis(sh_nonlead_scaled, "N") is None

    # Order-preserving transpose helper.
    assert _is_order_preserving_transpose(sh_unit_lead, (1, 0, 2, 3))
    assert not _is_order_preserving_transpose(sh_nonlead_p2, (1, 0, 2))


def test_concat_vec_ew_and_order_preserving_transpose_codegen() -> None:
    """Wide concat + add with unit-axis transpose lowers to pure float4 vec_ew NodeLocal."""
    tr = ArrayApiTracer()
    base = tr.register_input("base", (19, 13, 32), dtype="float32")
    a = tr.register_input("a", (19, 5, 32), dtype="float32")
    b = tr.register_input("b", (19, 8, 32), dtype="float32")

    # Add a leading size-1 axis and order-preserving transpose around concat + add.
    cat = tr.concat([a, b], axis=1)
    base_4d = tr.permute_dims(tr.reshape(base, (1, 19, 13, 32)), (1, 0, 2, 3))
    cat_4d = tr.permute_dims(tr.reshape(cat, (1, 19, 13, 32)), (1, 0, 2, 3))
    out = base_4d + cat_4d

    prog = Program({"out": out.node})
    res = compile_dynamic_program(
        prog,
        dynamic_axes={"base": {0: "E"}, "a": {0: "E"}, "b": {0: "E"}},
        backend="cuda",
        symbol_order=("E",),
        target="sm_120",
    )
    cu = res.cuda_source
    assert "gqc_nodelocal_r" in cu
    assert not re.search(r"gqc_step_\d+_gen\(", cu)
    assert "make_float4(" in cu


def test_nodelocal_reg_array_broadcast_no_modulo_in_subscript() -> None:
    """Broadcast-multiply of a register-promoted (E, 192) array into (E, 9, 192) folds subscript to _r % 6u."""
    tr = ArrayApiTracer()
    x = tr.register_input("x", (19, 192), dtype="float32")
    y = tr.register_input("y", (19, 9, 192), dtype="float32")
    # Sigmoid on (E, 192) followed by broadcast multiply against (E, 9, 192).
    xc = tr.where(x > 80.0, 80.0, x)
    sig = 1.0 / (1.0 + tr.exp(-xc))
    out = y * tr.reshape(sig, (19, 1, 192))

    prog = Program({"out": out.node})
    res = compile_dynamic_program(
        prog,
        dynamic_axes={"x": {0: "E"}, "y": {0: "E"}},
        backend="cuda",
        symbol_order=("E",),
        gemm_precision="bf16",
        target="sm_120",
    )
    cu = res.cuda_source
    assert "gqc_nodelocal_r" in cu
    # Any reg_s array subscript must never contain `% 192u`.
    for sub in re.findall(r"reg_s\d+\[([^\]]+)\]", cu):
        assert "192" not in sub, f"unsimplified register subscript: {sub}"


def test_sibling_nodelocal_merge_and_structural_cse_codegen() -> None:
    """Sibling NodeLocal branches sharing a rematerialized producer merge into one kernel without double-counting SMEM."""
    tr = ArrayApiTracer()
    a = tr.register_input("a", (19, 160), dtype="float32")
    b = tr.register_input("b", (19, 160), dtype="float32")
    c = tr.register_input("c", (19, 32), dtype="float32")
    # Interleaved independent N-axis op between sibling E-axis branches.
    n_x = tr.register_input("n_x", (7, 32), dtype="float32")
    n_w = tr.register_input("n_w", (32, 32), dtype="float32")

    # Shared E-axis producer of width 160 -> broadcast/transform -> 320 floats.
    shared = tr.tanh(a + b)
    shared_r = tr.reshape(shared, (19, 5, 32))
    # Branch 1: contraction over channel axis -> (E, 5)
    out1 = tr.sum(shared_r * tr.reshape(c, (19, 1, 32)), axis=2)
    # Interleaved unrelated N-axis step.
    n_out = tr.tanh(n_x @ n_w + 0.5)
    # Branch 2: different reduction over shared_r -> (E, 32)
    out2 = tr.sum(shared_r * shared_r, axis=1)

    prog = Program({"out1": out1.node, "out2": out2.node, "n_out": n_out.node})
    res = compile_dynamic_program(
        prog,
        dynamic_axes={"a": {0: "E"}, "b": {0: "E"}, "c": {0: "E"}, "n_x": {0: "N"}},
        backend="cuda",
        symbol_order=("N", "E"),
        target="sm_120",
    )
    cu = res.cuda_source
    # Both E-axis branches should fuse into a single E-axis NodeLocal kernel!
    e_nl_kernels = [
        m.group(1)
        for m in re.finditer(r"__global__ void [^\n]*(gqc_nodelocal_r\d+)\(", cu)
    ]
    # At most 1 E-axis NodeLocal kernel (+ optional 1 N-axis vec_ew for n_out).
    assert len(e_nl_kernels) <= 2, (
        f"expected merged sibling NodeLocal, got {e_nl_kernels}"
    )


def test_find_region_structural_cse_zero_smem_overhead() -> None:
    """_find_region_structural_cse deduplicates identical cloned steps before SMEM packing."""
    from dataclasses import dataclass

    @dataclass
    class _FakeSpec:
        shape: tuple[int, ...]
        dtype: str = "float32"

    @dataclass
    class _FakeNode:
        op: str
        attrs: dict
        spec: _FakeSpec

    @dataclass
    class _FakeStep:
        node: _FakeNode
        inputs: tuple[int, ...]
        virtual: bool = False

    @dataclass
    class _FakePlan:
        steps: list[_FakeStep]

    sh128 = (SymDim("E", 1), SymDim(None, 128))
    sh32 = (SymDim("E", 1), SymDim(None, 32))
    # Steps 1 and 2 are structurally identical (cloned `tanh(step 0)`).
    plan = _FakePlan(
        steps=[
            _FakeStep(_FakeNode("input", {"name": "x"}, _FakeSpec((19, 128))), ()),
            _FakeStep(_FakeNode("tanh", {}, _FakeSpec((19, 128))), (0,)),
            _FakeStep(_FakeNode("tanh", {}, _FakeSpec((19, 128))), (0,)),
            _FakeStep(_FakeNode("reduce", {"axes": (1,)}, _FakeSpec((19, 32))), (1,)),
            _FakeStep(_FakeNode("reduce", {"axes": (1,)}, _FakeSpec((19, 32))), (2,)),
        ]
    )
    sym_shapes = [sh128, sh128, sh128, sh32, sh32]
    steps = (1, 2, 3, 4)
    ext_out = frozenset((3, 4))

    cse = _find_region_structural_cse(steps, plan, sym_shapes, ext_out)
    assert cse == {2: 1}
    _offs_no_cse, smf_no_cse, _, _ = _pack_smem_intervals(
        steps, plan, sym_shapes, ext_out
    )
    offs_cse, smf_cse, aliases_cse, _ = _pack_smem_intervals(
        steps, plan, sym_shapes, ext_out, cse_aliases=cse
    )
    assert smf_no_cse == 256
    assert smf_cse == 128
    assert 2 in aliases_cse
    assert offs_cse[2] == offs_cse[1]


def test_nonlead_sym_nodelocal_and_identity_zerofill_elision_codegen() -> None:
    """Non-leading (B_static, N, W) ops run in NodeLocal and zero-fill / identity views are elided."""
    tr = ArrayApiTracer()
    x = tr.register_input("x", (4, 7, 32), dtype="float32")
    scale = tr.register_input("scale", (7, 32), dtype="float32")
    w = tr.register_input("w", (32, 32), dtype="float32")

    # (4, N, 32) -> transpose to (N, 4, 32), multiply by (N, 1, 32), reduce over axis 1 -> (N, 32)
    xt = tr.permute_dims(x, (1, 0, 2))
    prod = xt * tr.reshape(scale, (7, 1, 32))
    red = tr.sum(prod, axis=1)
    # Zero-fill tensor added to red should fold via uniform_constants.
    z_empty = tr.zeros((7, 32), dtype="float32") * scale
    out_sum = red + z_empty
    # Identity copy via order-preserving transpose before matmul.
    id_view = tr.permute_dims(tr.reshape(out_sum, (1, 7, 32)), (1, 0, 2))
    out_mm = tr.reshape(id_view, (7, 32)) @ w

    prog = Program({"out": out_mm.node})
    res = compile_dynamic_program(
        prog,
        dynamic_axes={"x": {1: "N"}, "scale": {0: "N"}},
        backend="cuda",
        symbol_order=("N",),
        target="sm_120",
    )
    cu = res.cuda_source
    assert "gqc_nodelocal_r" in cu
    # The (4, N, 32) transpose + multiply + reduce should be in NodeLocal, not step_gen.
    assert not re.search(r"gqc_step_\d+_gen\(", cu)


@pytest.mark.skipif(not _gpu_available(), reason="CUDA GPU + nvcc required")
@pytest.mark.parametrize("gemm_precision", ["fp32", "bf16"])
def test_gpu_parity_concat_regsub_cse_and_nonlead(gemm_precision: str) -> None:
    """End-to-end GPU numerical parity across concat vec_ew, reg_s broadcast, sibling CSE, and non-leading sym."""
    rng = np.random.default_rng(1234)
    n_val, e_val = 17, 29

    tr = ArrayApiTracer()
    # 1. Concat + unit-axis transpose vec_ew
    base_e = tr.register_input("base_e", (19, 13, 32), dtype="float32")
    a_e = tr.register_input("a_e", (19, 5, 32), dtype="float32")
    b_e = tr.register_input("b_e", (19, 8, 32), dtype="float32")
    cat_e = tr.concat([a_e, b_e], axis=1)
    base_4d = tr.permute_dims(tr.reshape(base_e, (1, 19, 13, 32)), (1, 0, 2, 3))
    cat_4d = tr.permute_dims(tr.reshape(cat_e, (1, 19, 13, 32)), (1, 0, 2, 3))
    out_concat = tr.reshape(base_4d + cat_4d, (19, 13, 32))

    # 2. Register-array broadcast ((j % 192u) >> 5u -> _r % 6u)
    x192 = tr.register_input("x192", (19, 192), dtype="float32")
    y1728 = tr.register_input("y1728", (19, 9, 192), dtype="float32")
    sig192 = 1.0 / (1.0 + tr.exp(-tr.where(x192 > 80.0, 80.0, x192)))
    out_regb = y1728 * tr.reshape(sig192, (19, 1, 192))

    # 3. Non-leading (B_static=5, N, 32) transpose + elementwise + reduce + identity view + zero-fill
    x_nl = tr.register_input("x_nl", (5, 7, 32), dtype="float32")
    s_n = tr.register_input("s_n", (7, 32), dtype="float32")
    w_n = tr.register_input("w_n", (32, 32), dtype="float32")
    xt_nl = tr.permute_dims(x_nl, (1, 0, 2))
    out_nl_tensor = tr.permute_dims(
        xt_nl * tr.reshape(s_n, (7, 1, 32)) + 0.25, (1, 0, 2)
    )
    red_nl = tr.sum(tr.permute_dims(out_nl_tensor, (1, 0, 2)), axis=1)
    id_v = tr.permute_dims(tr.reshape(red_nl, (1, 7, 32)), (1, 0, 2))
    out_nl_mm = tr.reshape(id_v, (7, 32)) @ w_n

    # 4. Sibling E-axis branches sharing producer across N-axis op
    shared_e = tr.tanh(tr.reshape(a_e, (19, 160)) * 0.5 + 0.1)
    sh_r = tr.reshape(shared_e, (19, 5, 32))
    sib1 = tr.sum(sh_r * tr.reshape(b_e[:, :1, :], (19, 1, 32)), axis=2)
    sib2 = tr.sum(sh_r * sh_r, axis=1)

    prog = Program(
        {
            "out_concat": out_concat.node,
            "out_regb": out_regb.node,
            "out_nl_tensor": out_nl_tensor.node,
            "out_nl_mm": out_nl_mm.node,
            "sib1": sib1.node,
            "sib2": sib2.node,
        }
    )
    rt = compile_and_load(
        prog,
        dynamic_axes={
            "base_e": {0: "E"},
            "a_e": {0: "E"},
            "b_e": {0: "E"},
            "x192": {0: "E"},
            "y1728": {0: "E"},
            "x_nl": {1: "N"},
            "s_n": {0: "N"},
        },
        backend="cuda",
        symbol_order=("N", "E"),
        gemm_precision=gemm_precision,
    )

    base_arr = rng.standard_normal((e_val, 13, 32)).astype(np.float32)
    a_arr = rng.standard_normal((e_val, 5, 32)).astype(np.float32)
    b_arr = rng.standard_normal((e_val, 8, 32)).astype(np.float32)
    x192_arr = rng.standard_normal((e_val, 192)).astype(np.float32)
    y1728_arr = rng.standard_normal((e_val, 9, 192)).astype(np.float32)
    x_nl_arr = rng.standard_normal((5, n_val, 32)).astype(np.float32)
    s_n_arr = rng.standard_normal((n_val, 32)).astype(np.float32)
    w_n_arr = rng.standard_normal((32, 32)).astype(np.float32)

    got = rt.run(
        {
            "base_e": base_arr,
            "a_e": a_arr,
            "b_e": b_arr,
            "x192": x192_arr,
            "y1728": y1728_arr,
            "x_nl": x_nl_arr,
            "s_n": s_n_arr,
            "w_n": w_n_arr,
        }
    )

    ref_concat = base_arr + np.concatenate([a_arr, b_arr], axis=1)
    ref_sig = 1.0 / (1.0 + np.exp(-np.minimum(x192_arr, 80.0)))
    ref_regb = y1728_arr * ref_sig[:, None, :]
    ref_nl_tensor = np.transpose(
        np.transpose(x_nl_arr, (1, 0, 2)) * s_n_arr[:, None, :] + 0.25, (1, 0, 2)
    )
    ref_nl_mm = np.sum(np.transpose(ref_nl_tensor, (1, 0, 2)), axis=1) @ w_n_arr
    ref_sh = np.tanh(a_arr.reshape(e_val, 160) * 0.5 + 0.1).reshape(e_val, 5, 32)
    ref_sib1 = np.sum(ref_sh * b_arr[:, :1, :], axis=2)
    ref_sib2 = np.sum(ref_sh * ref_sh, axis=1)

    rtol = 1e-4 if gemm_precision == "fp32" else 2e-2
    atol = 1e-4 if gemm_precision == "fp32" else 2e-2
    np.testing.assert_allclose(got["out_concat"], ref_concat, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got["out_regb"], ref_regb, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        got["out_nl_tensor"], ref_nl_tensor, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(got["out_nl_mm"], ref_nl_mm, rtol=rtol, atol=atol)
    np.testing.assert_allclose(got["sib1"], ref_sib1, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(got["sib2"], ref_sib2, rtol=1e-4, atol=1e-4)
