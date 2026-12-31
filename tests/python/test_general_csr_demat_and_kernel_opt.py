"""Unit tests for general CSR edge dematerialization, Tier-0 JIT remat, and CUDA kernel passes."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from generative_compiler.mlip import build_edge_training_program
from generative_compiler.mlip.array_api_trace import _TRACE_PATCH_LOCK, ArrayApiTracer
from generative_compiler.mlip.spec import trace_edge_mlip
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    constant,
    einsum,
    execute,
    input_tensor,
    optimize,
)
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    CudaResidentDynamicBundle,
)
from generative_compiler.tensor.dynamic_compile import (
    _canonicalize_transposed_batched_einsums,
    compile_dynamic_program,
)
from generative_compiler.tensor.dynamic_remat import (
    rematerialize_long_lived_dynamic_steps,
)
from generative_compiler.tensor.ir import (
    add,
    cubic_spline_1d,
    divide,
    exp,
    logical_and,
    logical_not,
    logical_or,
    multiply,
    reshape,
    transpose,
    where,
)


def test_boolean_constant_folding_and_where_elimination() -> None:
    """Boolean constant folding simplifies logical ops and selects live where branches."""
    from generative_compiler.array_api import namespace as ns

    idx = ns._generic_indices((8,))
    f32 = TensorSpec(idx, dtype="float32", role="input")
    b_spec = TensorSpec(idx, dtype="bool", role="constant")

    x = input_tensor("x", f32)
    y = input_tensor("y", f32)
    c_true = constant((True,) * 8, b_spec)
    c_false = constant((False,) * 8, b_spec)

    cond_t = logical_or(logical_and(c_true, c_false), logical_not(c_false))
    cond_f = logical_and(c_true, logical_not(c_true))
    sel_x = where(cond_t, x, y)
    sel_y = where(cond_f, x, y)

    opt = optimize(Program({"sx": sel_x, "sy": sel_y}))
    assert all(
        nd.op not in ("where", "logical_and", "logical_or", "logical_not")
        for nd in opt.nodes
    )
    rng = np.random.default_rng(7)
    x_np = rng.normal(size=(8,)).astype(np.float32)
    y_np = rng.normal(size=(8,)).astype(np.float32)
    out = execute(opt, {"x": x_np, "y": y_np}).outputs
    np.testing.assert_array_equal(out["sx"], x_np)
    np.testing.assert_array_equal(out["sy"], y_np)


def test_canonicalize_transposed_batched_einsums_threshold() -> None:
    """Narrow transposed/flattened batched einsums rewrite to leading-batch; wide stay untouched."""
    n_sp = IndexSpace("n", "batch", 6)
    k_sp = IndexSpace("k", "component", 8)
    m_sp = IndexSpace("m", "component", 16)
    c_sp = IndexSpace("c", "component", 8)
    # Pattern 1 (narrow): (16, 8) @ reshape(transpose(X_(N, 8, 8), (1, 0, 2)), (8, N*8))
    x_narrow = input_tensor(
        "x",
        TensorSpec(
            (Index("n", n_sp), Index("k", k_sp), Index("c", c_sp)),
            dtype="float32",
            role="input",
        ),
    )
    w_narrow = input_tensor(
        "w",
        TensorSpec(
            (Index("m", m_sp), Index("k", k_sp)),
            dtype="float32",
            role="input",
        ),
    )
    nc_sp = IndexSpace("nc", "batch", 48)
    x_t = transpose(x_narrow, (1, 0, 2))
    x_r = reshape(x_t, (Index("k", k_sp), Index("nc", nc_sp)))
    y_narrow = einsum("mk,kn->mn", w_narrow, x_r)
    y_back = transpose(
        reshape(y_narrow, (Index("m", m_sp), Index("n", n_sp), Index("c", c_sp))),
        (1, 0, 2),
    )
    prog_narrow = Program({"y": y_back})
    rewritten = _canonicalize_transposed_batched_einsums(prog_narrow, max_inner=128)
    assert any(nd.op == "einsum" and len(nd.spec.shape) == 3 for nd in rewritten.nodes)
    rng = np.random.default_rng(11)
    feeds = {
        "x": rng.normal(size=(6, 8, 8)).astype(np.float32),
        "w": rng.normal(size=(16, 8)).astype(np.float32),
    }
    np.testing.assert_allclose(
        execute(rewritten, feeds).outputs["y"],
        execute(prog_narrow, feeds).outputs["y"],
        rtol=1e-5,
        atol=1e-5,
    )

    # Wide contraction (16 * 16 = 256 > 128) must NOT be rewritten.
    c_wide = IndexSpace("cw", "component", 16)
    nc_wide = IndexSpace("ncw", "batch", 96)
    xw = input_tensor(
        "xw",
        TensorSpec(
            (Index("n", n_sp), Index("k", k_sp), Index("cw", c_wide)),
            dtype="float32",
            role="input",
        ),
    )
    xw_r = reshape(transpose(xw, (1, 0, 2)), (Index("k", k_sp), Index("ncw", nc_wide)))
    yw = einsum("mk,kn->mn", w_narrow, xw_r)
    prog_wide = Program({"yw": yw})
    untouched = _canonicalize_transposed_batched_einsums(prog_wide, max_inner=128)
    assert all(len(nd.spec.shape) == 2 for nd in untouched.nodes if nd.op == "einsum")


def test_algebraic_division_simplification_codegen() -> None:
    """Division by nonzero constants and strictly positive 1 + exp(y) skips gqc_safe_div."""
    n_sp = IndexSpace("n", "batch", 5)
    c_sp = IndexSpace("c", "component", 16)
    idx = (Index("n", n_sp), Index("c", c_sp))
    spec = TensorSpec(idx, dtype="float32", role="input")
    x = input_tensor("x", spec)
    one = constant(
        (1,) * 80,
        TensorSpec(idx, dtype="float32", role="constant"),
    )
    six = constant(
        (6,) * 80,
        TensorSpec(idx, dtype="float32", role="constant"),
    )
    sig = divide(
        one,
        add(
            one,
            exp(
                multiply(
                    constant(
                        (-1,) * 80,
                        TensorSpec(idx, dtype="float32", role="constant"),
                    ),
                    x,
                )
            ),
        ),
    )
    scaled = divide(sig, six)
    prog = optimize(Program({"out": scaled}))
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        target="sm_120",
    )
    assert isinstance(bundle, CudaResidentDynamicBundle)
    # No gqc_safe_div should be emitted inside the generated compute kernels for
    # either 1/(1+exp(-x)) or division by constant 6.0.
    eval_kernels = bundle.cuda_source.split("int gqc_cuda_prepare(")[0]
    compute_body = eval_kernels.split("gqc_nodelocal_r0(")[-1]
    assert "gqc_safe_div(" not in compute_body
    assert "__fdividef(" in compute_body
    assert "1.666666667e-01f" in compute_body


def test_multi_scatter_spline_general_edge_demat_codegen() -> None:
    """Multi-scatter edge graph with cubic_spline_1d lowers into zero-HBM CSR demat."""
    rng = np.random.default_rng(19)
    n_intervals = 16
    coeffs = rng.normal(0.0, 0.2, size=(n_intervals, 24, 4)).astype(np.float32)
    w_proj = rng.normal(0.0, 0.2, size=(24, 8)).astype(np.float32)
    w_read = rng.normal(0.0, 0.2, size=(32, 1)).astype(np.float32)

    def _edge_model(g):
        r2 = g.tracer.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = g.tracer.sqrt(r2 + 1e-6)
        c_arr = g.tracer.asarray(coeffs)
        spl_node = cubic_spline_1d(
            r.node,
            c_arr.node,
            lower=0,
            inv_step=Fraction(n_intervals, 5),
            deriv=0,
        )
        from generative_compiler.array_api.array import SymbolicArray

        spl = SymbolicArray(spl_node)
        env = g.tracer.where(r < 5.0, (1.0 - r / 5.0) ** 2, 0.0)
        p1 = spl * env[:, None]
        p2 = g.tracer.matmul(p1, g.tracer.asarray(w_proj))
        n_a = g.tracer.scatter_add(
            g.tracer.zeros((g.n_atoms, 24), dtype="float32"), g.dst_idx, p1, axis=0
        )
        n_b = g.tracer.scatter_add(
            g.tracer.zeros((g.n_atoms, 8), dtype="float32"), g.dst_idx, p2, axis=0
        )
        feat = g.tracer.concat((n_a, n_b), axis=-1)
        e_atom = g.tracer.reshape(
            g.tracer.matmul(feat, g.tracer.asarray(w_read)), (g.n_atoms,)
        )
        return g.tracer.sum(e_atom, axis=0), e_atom

    traced, _ = trace_edge_mlip(
        _edge_model,
        rcut=5.0,
        species=("A", "B"),
        architecture="synthetic-multi-scatter-spline",
        trace_n_atoms=5,
        trace_n_edges=13,
    )
    bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_120",
    )
    assert isinstance(bundle, CudaResidentDynamicBundle)
    assert bundle.manifest["csr_edge_fused"] is True
    assert bundle.manifest["edge_demat_fused"] is True
    assert "edge_demat_fwd_csr" in bundle.cuda_source
    assert "edge_demat_bwd_csr" in bundle.cuda_source
    assert "smem_acc[" in bundle.cuda_source


def test_swiglu_training_kernel_opt_and_tier0_jit_remat_codegen() -> None:
    """Generic SwiGLU edge-GNN training triggers cp.async WMMA, vectorized lane_reg, and Tier-0 remat."""
    n_tr, e_tr = 7, 19
    tracer = ArrayApiTracer()
    edge_vec = tracer.register_input(
        "edge_vec", (e_tr, 3), dtype="float32", differentiable=True
    )
    dst_idx = tracer.register_input("dst_idx", (e_tr,), dtype="int64")
    src_idx = tracer.register_input("src_idx", (e_tr,), dtype="int64")
    e_ref = tracer.register_input("e_ref", (), dtype="float32", differentiable=False)
    f_ref = tracer.register_input(
        "f_ref", (n_tr, 3), dtype="float32", differentiable=False
    )
    inv_n = tracer.register_input("inv_n", (), dtype="float32", differentiable=False)
    w_e = tracer.register_input("w_e", (), dtype="float32", differentiable=False)
    w_f = tracer.register_input("w_f", (), dtype="float32", differentiable=False)

    from generative_compiler.array_api import namespace as ns
    from generative_compiler.array_api.array import SymbolicArray

    def _param(name: str, shape: tuple[int, ...]):
        sp = TensorSpec(
            ns._generic_indices(shape),
            dtype="float32",
            role="input",
            differentiable=True,
        )
        return name, SymbolicArray(input_tensor(name, sp))

    p_list = [
        _param("w1", (16, 64)),
        _param("w2", (32, 64)),
        _param("w3", (32, 32)),
        _param("wn", (32, 1)),
    ]
    pm = dict(p_list)

    def _swiglu(x, w):
        h = tracer.matmul(x, w)
        d = h.shape[-1] // 2
        g, v = h[:, :d], h[:, d:]
        return (g / (1.0 + tracer.exp(-g))) * v

    with _TRACE_PATCH_LOCK, tracer.activate():
        r2 = tracer.sum(edge_vec * edge_vec, axis=-1, keepdims=True)
        r = tracer.sqrt(r2 + 1e-6)
        centers = tracer.asarray(
            np.linspace(0.5, 5.5, 16, dtype=np.float32).reshape(1, 16)
        )
        rbf = tracer.exp(-2.0 * (r - centers) * (r - centers))
        a1 = _swiglu(rbf, pm["w1"])
        a2 = _swiglu(a1, pm["w2"])
        msg = tracer.matmul(a2, pm["w3"])
        nh = tracer.scatter_add(
            tracer.zeros((n_tr, 32), dtype="float32"), dst_idx, msg, axis=0
        )
        ea = tracer.reshape(tracer.matmul(nh, pm["wn"]), (n_tr,))
        tot_e = tracer.sum(ea, axis=0)

    traced_tr, _ = build_edge_training_program(
        tot_e,
        trainable_param_names=[p[0] for p in p_list],
        dst_idx_node=dst_idx,
        src_idx_node=src_idx,
        e_ref_node=e_ref,
        f_ref_node=f_ref,
        inv_n_node=inv_n,
        w_e_node=w_e,
        w_f_node=w_f,
        weight_feeds=tracer.weights,
        dynamic_axes={
            "edge_vec": {0: "E"},
            "dst_idx": {0: "E"},
            "src_idx": {0: "E"},
            "f_ref": {0: "N"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N", "src_idx": "N"},
    )
    bundle = compile_dynamic_program(
        traced_tr.program,
        backend="cuda",
        dynamic_axes=traced_tr.dynamic_axes,
        symbol_order=traced_tr.symbol_order,
        weight_feeds=traced_tr.weight_feeds,
        index_target_symbols=traced_tr.index_target_symbols,
        gemm_precision="bf16",
        target="sm_120",
    )
    assert isinstance(bundle, CudaResidentDynamicBundle)
    src = bundle.cuda_source
    # 2-stage cp.async WMMA dynamic-K GEMM with 1*sm_count cap for small tiles (<=1024).
    assert "cp.async.cg.shared.global" in src
    assert "dynk_gemm_tn_wmma" in src
    assert "(1 * ctx->sm_count)" in src
    # Vectorized uint2 BF16 loads/stores in vec_ew / lane_reg and fast algebraic divide.
    assert "reinterpret_cast<const uint2*>" in src
    assert "__fdividef(" in src
    # Tier-0 JIT remat runs cleanly and preserves exact topological soundness.
    raw_nodes = [
        (nd, tuple(traced_tr.program.nodes.index(c) for c in nd.inputs))
        for nd in traced_tr.program.nodes
    ]
    in_idxs = tuple(i for i, (nd, _) in enumerate(raw_nodes) if nd.op == "input")
    out_pairs = tuple(
        (k, traced_tr.program.nodes.index(v))
        for k, v in traced_tr.program.outputs.items()
    )
    r_nodes, _, _ = rematerialize_long_lived_dynamic_steps(
        raw_nodes,
        in_idxs,
        out_pairs,
        dynamic_axes=traced_tr.dynamic_axes,
        symbol_order=traced_tr.symbol_order,
        index_target_symbols=traced_tr.index_target_symbols,
        tier0_trigger_bpu=256,
        gemm_precision="bf16",
    )
    for idx_chk, (_, ops_chk) in enumerate(r_nodes):
        for ch_chk in ops_chk:
            assert 0 <= ch_chk < idx_chk


def test_wide_edge_demat_transposed_smem_and_fp32_cp_async_gemm() -> None:
    """Wide edge_demat (>96 outputs) emits transposed SMEM[W][kSwPerBlk] and FP32 dynk_gemm uses cp.async."""
    rng = np.random.default_rng(29)
    n_intervals = 16
    # Wide scatter (W=128 > 96) exercises lockstep transposed SMEM[W][kSwPerBlk]
    # and wide backward inline streaming.
    coeffs = rng.normal(0.0, 0.2, size=(n_intervals, 128, 4)).astype(np.float32)
    w_read = rng.normal(0.0, 0.2, size=(128, 1)).astype(np.float32)

    def _wide_edge_model(g):
        r2 = g.tracer.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = g.tracer.sqrt(r2 + 1e-6)
        c_arr = g.tracer.asarray(coeffs)
        spl_node = cubic_spline_1d(
            r.node,
            c_arr.node,
            lower=0,
            inv_step=Fraction(n_intervals, 5),
            deriv=0,
        )
        from generative_compiler.array_api.array import SymbolicArray

        spl = SymbolicArray(spl_node)
        env = g.tracer.where(r < 5.0, (1.0 - r / 5.0) ** 2, 0.0)
        p = spl * env[:, None]
        n_a = g.tracer.scatter_add(
            g.tracer.zeros((g.n_atoms, 128), dtype="float32"), g.dst_idx, p, axis=0
        )
        e_atom = g.tracer.reshape(
            g.tracer.matmul(n_a, g.tracer.asarray(w_read)), (g.n_atoms,)
        )
        return g.tracer.sum(e_atom, axis=0), e_atom

    traced, _ = trace_edge_mlip(
        _wide_edge_model,
        rcut=5.0,
        species=("A", "B"),
        architecture="synthetic-wide-scatter-spline",
        trace_n_atoms=5,
        trace_n_edges=13,
    )
    bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_120",
    )
    assert isinstance(bundle, CudaResidentDynamicBundle)
    assert bundle.manifest["edge_demat_fused"] is True
    # W=128 (<=192) uses 64-thread per-lane bank-conflict-free static SMEM.
    assert "smem_acc[128][kBlk]" in bundle.cuda_source
    assert "constexpr int kBlk = 64;" in bundle.cuda_source

    # Also verify FP32 dynk_gemm_tn_64x64 emits 2-stage cp.async.cg.shared.global.
    n_sp = IndexSpace("n", "batch", 11)
    m_sp = IndexSpace("m", "component", 32)
    k_sp = IndexSpace("k", "component", 64)
    a_t = input_tensor(
        "a",
        TensorSpec((Index("n", n_sp), Index("m", m_sp)), dtype="float32", role="input"),
    )
    b_t = input_tensor(
        "b",
        TensorSpec((Index("n", n_sp), Index("k", k_sp)), dtype="float32", role="input"),
    )
    c_t = einsum("nm,nk->mk", a_t, b_t)
    bnd_fp32 = compile_dynamic_program(
        Program({"c": c_t}),
        backend="cuda",
        dynamic_axes={"a": {0: "E"}, "b": {0: "E"}},
        symbol_order=("E",),
        gemm_precision="fp32",
        target="sm_120",
    )
    assert isinstance(bnd_fp32, CudaResidentDynamicBundle)
    assert "dynk_gemm_tn_64x64" in bnd_fp32.cuda_source
    assert "cp.async.cg.shared.global" in bnd_fp32.cuda_source


def test_canonicalize_transposed_batched_einsums_kmid_and_chained_reshape() -> None:
    """Pattern 2 handles k_mid >= 2 and chained 2D reshapes up to max_inner=256."""
    n_sp = IndexSpace("n", "batch", 6)
    k_sp = IndexSpace("k", "component", 4)
    c_sp = IndexSpace("c", "component", 16)
    nk_sp = IndexSpace("nk", "batch", 24)
    nk_sp2 = IndexSpace("nk2", "batch", 24)
    m_sp = IndexSpace("m", "component", 16)
    x = input_tensor(
        "x",
        TensorSpec(
            (Index("n", n_sp), Index("k", k_sp), Index("c", c_sp)),
            dtype="float32",
            role="input",
        ),
    )
    w = input_tensor(
        "w",
        TensorSpec(
            (Index("c", c_sp), Index("m", m_sp)),
            dtype="float32",
            role="input",
        ),
    )
    # Chained 2D reshape (N, 4, 16) -> (N*4, 16) -> (N*4, 16) before matmul.
    xr1 = reshape(x, (Index("nk", nk_sp), Index("c", c_sp)))
    xr2 = reshape(xr1, (Index("nk2", nk_sp2), Index("c", c_sp)))
    y = einsum("bc,cm->bm", xr2, w)
    y_back = reshape(y, (Index("n", n_sp), Index("k", k_sp), Index("m", m_sp)))
    prog = Program({"y": y_back})
    rewritten = _canonicalize_transposed_batched_einsums(prog, max_inner=256)
    assert any(nd.op == "einsum" and len(nd.spec.shape) == 3 for nd in rewritten.nodes)
    rng = np.random.default_rng(31)
    feeds = {
        "x": rng.normal(size=(6, 4, 16)).astype(np.float32),
        "w": rng.normal(size=(16, 16)).astype(np.float32),
    }
    np.testing.assert_allclose(
        execute(rewritten, feeds).outputs["y"],
        execute(prog, feeds).outputs["y"],
        rtol=1e-5,
        atol=1e-5,
    )


def test_nodelocal_view_chain_collapses_sym0_divisions() -> None:
    """Flattening/unflattening view chains around NodeLocal ops emit zero sym0 divisions."""
    n_sp = IndexSpace("n", "batch", 5)
    a_sp = IndexSpace("a", "component", 4)
    b_sp = IndexSpace("b", "component", 8)
    na_sp = IndexSpace("na", "batch", 20)
    x = input_tensor(
        "x",
        TensorSpec(
            (Index("n", n_sp), Index("a", a_sp), Index("b", b_sp)),
            dtype="float32",
            role="input",
        ),
    )
    # Round-trip (N, 4, 8) -> (N*4, 8) -> (N, 4, 8) with elementwise math.
    flat = reshape(x, (Index("na", na_sp), Index("b", b_sp)))
    unflat = reshape(flat, (Index("n", n_sp), Index("a", a_sp), Index("b", b_sp)))
    out = add(multiply(unflat, unflat), x)
    bnd = compile_dynamic_program(
        optimize(Program({"out": out})),
        backend="cuda",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        target="sm_120",
    )
    assert isinstance(bnd, CudaResidentDynamicBundle)
    eval_kernels = bnd.cuda_source.split("int gqc_cuda_prepare(")[0]
    assert "/ sym0" not in eval_kernels
    assert "% sym0" not in eval_kernels


def test_wide_edge_demat_w208_transposed_smem_layout() -> None:
    """Wide CSR edge-demat with W > 192 keeps transposed lockstep smem_acc[W][kSwPerBlk]."""
    from fractions import Fraction

    from generative_compiler.array_api.array import SymbolicArray
    from generative_compiler.tensor.ir import cubic_spline_1d

    width = 208
    n_intervals = 16
    rng = np.random.default_rng(77)
    coeffs = rng.normal(scale=0.1, size=(n_intervals, width, 4)).astype(np.float32)
    w_read = rng.normal(scale=0.1, size=(width, 1)).astype(np.float32)

    def _wide_edge_model_208(g):
        r2 = g.tracer.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = g.tracer.sqrt(r2 + 1e-6)
        c_arr = g.tracer.asarray(coeffs)
        spl_node = cubic_spline_1d(
            r.node,
            c_arr.node,
            lower=0,
            inv_step=Fraction(n_intervals, 5),
            deriv=0,
        )
        spl = SymbolicArray(spl_node)
        env = g.tracer.where(r < 5.0, (1.0 - r / 5.0) ** 2, 0.0)
        p = spl * env[:, None]
        n_a = g.tracer.scatter_add(
            g.tracer.zeros((g.n_atoms, width), dtype="float32"), g.dst_idx, p, axis=0
        )
        e_atom = g.tracer.reshape(
            g.tracer.matmul(n_a, g.tracer.asarray(w_read)), (g.n_atoms,)
        )
        return g.tracer.sum(e_atom, axis=0), e_atom

    traced, _ = trace_edge_mlip(
        _wide_edge_model_208,
        rcut=5.0,
        species=("A", "B"),
        architecture="synthetic-wide-208-scatter-spline",
        trace_n_atoms=5,
        trace_n_edges=13,
    )
    bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_120",
    )
    assert isinstance(bundle, CudaResidentDynamicBundle)
    assert bundle.manifest["edge_demat_fused"] is True
    assert f"smem_acc[{width}][kSwPerBlk]" in bundle.cuda_source


def test_batched_lowp_weights_computed_wt_precast_and_static_zero() -> None:
    """Mutable weight casts, computed static weights, and disjoint static zeros batch cleanly."""
    from generative_compiler.array_api import namespace as ns
    from generative_compiler.tensor.ir import concat
    from generative_compiler.tensor.native_jit import _cuda_extern_c_shim

    e_idx, k_idx = ns._generic_indices((11, 32))
    (m_idx,) = ns._generic_indices((32,))
    x = input_tensor("x", TensorSpec((e_idx, k_idx), dtype="float32", role="input"))
    w0 = input_tensor("w0", TensorSpec((k_idx, m_idx), dtype="float32", role="input"))
    w1 = input_tensor("w1", TensorSpec((k_idx, m_idx), dtype="float32", role="input"))
    # Computed static weight derived from mutable inputs (reused by 2 GEMMs).
    w_comp = add(w0, w1)
    y0 = einsum("ek,km->em", x, w0)
    y1 = einsum("ek,km->em", x, w1)
    y2 = einsum("em,km->ek", y0, w_comp)
    y3 = einsum("em,km->ek", y1, w_comp)
    # Disjoint dynamic-K weight-gradient accumulations -> zero_static_batch.
    g0 = einsum("ek,em->km", x, y0)
    g1 = einsum("ek,em->km", x, y1)
    # Concat-B dynamic-K GEMM A^T @ concat(B0, B1) -> dynk_gemm_tn_wmma_b2 / 64x64_b2.
    (k2_idx,) = ns._generic_indices((64,))
    y23 = concat((y2, y3), axis=1, index=k2_idx)
    g_cat = einsum("ek,en->kn", x, y23)

    prog = optimize(Program({"g0": g0, "g1": g1, "g_cat": g_cat}))
    for prec, expect_b2 in (
        ("bf16", "dynk_gemm_tn_wmma_b2"),
        ("fp32", "dynk_gemm_tn_64x64_b2"),
    ):
        bnd = compile_dynamic_program(
            prog,
            backend="cuda",
            dynamic_axes={"x": {0: "E"}},
            symbol_order=("E",),
            gemm_precision=prec,
            target="sm_120",
        )
        assert isinstance(bnd, CudaResidentDynamicBundle)
        assert "zero_static_batch" in bnd.cuda_source
        assert expect_b2 in bnd.cuda_source
        if prec == "bf16":
            assert "cast_f32_to_lowp_batch" in bnd.cuda_source
            # Computed static weight w_comp is pre-cast ONCE into fp16_weights_arena
            # instead of re-cast into fp16_scratch_offset before each GEMM.
            eval_part = bnd.cuda_source[bnd.cuda_source.find("_cuda_eval(") :]
            wt_casts = [
                ln
                for ln in eval_part.splitlines()
                if "cast_f32_to_bf16_vec<<<" in ln and "fp16_weights_arena" in ln
            ]
            assert len(wt_casts) == 1

    # Verify CUDA Graph batched D2D copy helper is emitted in the native JIT shim.
    shim = _cuda_extern_c_shim("gqc_")
    assert "jit_batch_copy_d2d" in shim


def test_nodelocal_multiwidth_zero_smem_lr4() -> None:
    """Multi-width pointwise NodeLocal ({16, 32}) compiles to zero-SMEM float4 fast path."""
    n_sp = IndexSpace("n", "batch", 7)
    w32 = IndexSpace("w32", "component", 32)
    w16 = IndexSpace("w16", "component", 16)
    x32 = input_tensor(
        "x32",
        TensorSpec(
            (Index("n", n_sp), Index("w32", w32)), dtype="float32", role="input"
        ),
    )
    x16 = input_tensor(
        "x16",
        TensorSpec(
            (Index("n", n_sp), Index("w16", w16)), dtype="float32", role="input"
        ),
    )
    y32 = add(multiply(x32, x32), x32)
    y16 = add(multiply(x16, x16), x16)
    bnd = compile_dynamic_program(
        optimize(Program({"y32": y32, "y16": y16})),
        backend="cuda",
        dynamic_axes={"x32": {0: "N"}, "x16": {0: "N"}},
        symbol_order=("N",),
        target="sm_120",
    )
    assert isinstance(bnd, CudaResidentDynamicBundle)
    eval_kernels = bnd.cuda_source.split("int gqc_cuda_prepare(")[0]
    assert "if (c4 < 4)" in eval_kernels
    assert "__shared__ float sm_all" not in eval_kernels
