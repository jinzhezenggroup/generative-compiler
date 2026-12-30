"""L2 Cross-Backend Parity, Dynamic-Shape, and WASM Export Test Suite.

Exercises ``interpreter``, ``optimize``, ``NativeTensorProgram`` (``tensor/cpu.py``),
``cpu_resident``, ``cuda_emit``, ``webgpu_emit``, ``dynamic_symbolic``, and
``mlip/wasm_export.py`` through a unified cross-backend oracle.
"""

from __future__ import annotations

import json
import stat
from pathlib import Path

import numpy as np
import pytest
from framework import (
    assert_ad_parity,
    assert_dynamic_parity,
    assert_program_parity,
    make_generic_input,
)
from generative_compiler.array_api import namespace as xp
from generative_compiler.mlip.array_api_trace import ArrayApiTracer, TracedMlipProgram
from generative_compiler.mlip.spec import MlipModelSpec
from generative_compiler.mlip.wasm_export import (
    _write_weight_shards,
    compile_mlip_wasm_bundle,
    export_traced_mlip_bundle,
)
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    execute,
    gather,
    grouped_einsum,
    indexed_gather,
    input_tensor,
    optimize,
    runtime_cartesian_scatter_add,
    runtime_cartesian_select,
    runtime_indexed_max,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    runtime_segment_broadcast,
    runtime_segment_sum,
    scatter_add,
    segment_sum,
    transpose_program,
)


@pytest.mark.cross_backend
def test_cross_backend_typed_elementwise_views_and_static_sparse(
    tmp_path: Path,
) -> None:
    """Verify NativeTensorProgram, cpu_resident, cuda_emit, and webgpu_emit parity
    across transcendentals, comparisons, logical ops, where, concat, high-rank transpose,
    gather, indexed_gather, scatter_add, and segment_sum.
    """
    rng = np.random.default_rng(101)
    x = make_generic_input("x", (2, 3, 4), dtype="float64", differentiable=True)
    y = make_generic_input("y", (2, 3, 4), dtype="float64", differentiable=True)

    # High-rank non-trivial transpose (triggers _general_transpose_kernel in cuda_emit)
    t_perm = xp.permute_dims(x, (2, 0, 1))
    t_back = xp.permute_dims(t_perm, (1, 2, 0))
    # Transcendentals + atan2 + comparisons + logical + where
    pos_x = x * x + 0.5
    math_mix = xp.atan2(y, pos_x) + xp.sqrt(pos_x) + xp.sin(x) + xp.cos(y)
    cond = xp.logical_or(xp.greater(x, y), xp.logical_not(xp.less(y, -0.5)))
    sel = xp.where(cond, math_mix + t_back, math_mix - t_back)
    # Concat along middle axis
    s0 = xp.slice(sel, ((0, 2), (0, 2), (0, 4)))
    s1 = xp.slice(sel, ((0, 2), (2, 3), (0, 4)))
    cat_out = xp.concat((s0, s1), axis=1)

    # Static gather / indexed_gather / scatter_add / segment_sum on axis=0
    sp_e = IndexSpace("e", "matrix", 4)
    sp_n = IndexSpace("n", "matrix", 3)
    sp_f = IndexSpace("f", "matrix", 2)
    src_sp = input_tensor(
        "src_sp",
        TensorSpec((Index("e", sp_e), Index("f", sp_f)), dtype="float64", role="input"),
    )
    g_static = gather(src_sp, 0, (2, 0, 3, 1))
    ig_static = indexed_gather(
        src_sp, 0, (1, 0, 1, 2), Index("e2", IndexSpace("e2", "matrix", 4))
    )
    sc_static = scatter_add(src_sp, 0, (0, 2, 0, 1), Index("n_out", sp_n))
    seg_static = segment_sum(src_sp, 0, (0, 2, 2, 4), Index("n_seg", sp_n))

    prog = Program(
        {
            "cat_out": cat_out.node,
            "g_static": g_static,
            "ig_static": ig_static,
            "sc_static": sc_static,
            "seg_static": seg_static,
        }
    )
    feeds = {
        "x": rng.uniform(-1.5, 1.5, size=(2, 3, 4)),
        "y": rng.uniform(-1.5, 1.5, size=(2, 3, 4)),
        "src_sp": rng.uniform(-1.0, 1.0, size=(4, 2)),
    }
    assert_program_parity(
        prog,
        feeds,
        backends=(
            "interpreter",
            "optimize",
            "native_cpu",
            "cpu_resident",
            "cuda_emit",
            "webgpu_emit",
        ),
        tmp_path=tmp_path,
    )
    # floor / round on interpreter + optimize + cpu_resident
    prog_rnd = Program({"fl": xp.floor(y).node, "rn": xp.round(x).node})
    assert_program_parity(
        prog_rnd,
        feeds,
        backends=("interpreter", "optimize", "cpu_resident"),
        tmp_path=tmp_path,
    )


@pytest.mark.cross_backend
def test_cross_backend_runtime_indexed_and_ragged_csr(tmp_path: Path) -> None:
    """Verify runtime_indexed_select/scatter_add/max and CSR segment_sum/broadcast
    across interpreter, optimize, NativeTensorProgram, cpu_resident, and cuda_emit.
    """
    rng = np.random.default_rng(202)
    sp_n = IndexSpace("_array_extent_5", "matrix", 5)
    sp_e = IndexSpace("_array_extent_8", "matrix", 8)
    sp_f = IndexSpace("_array_extent_3", "matrix", 3)
    sp_g = IndexSpace("_array_extent_3", "matrix", 3)
    sp_off = IndexSpace("_array_extent_4", "matrix", 4)

    table = input_tensor(
        "table",
        TensorSpec(
            (Index("i0", sp_n), Index("i1", sp_f)), dtype="float64", role="input"
        ),
    )
    init = input_tensor(
        "init",
        TensorSpec(
            (Index("i0", sp_n), Index("i1", sp_f)), dtype="float64", role="input"
        ),
    )
    idx = input_tensor(
        "idx", TensorSpec((Index("e0", sp_e),), dtype="int64", role="input")
    )
    offsets = input_tensor(
        "offsets", TensorSpec((Index("o0", sp_off),), dtype="int64", role="input")
    )

    gathered = runtime_indexed_select(table, ((0, idx),), Index("e0", sp_e))
    scattered = runtime_indexed_scatter_add(
        gathered, ((0, idx),), (Index("n0", sp_n), Index("i1", sp_f))
    )
    smax = runtime_indexed_max(init, gathered, ((0, idx),))
    seg_s = runtime_segment_sum(gathered, offsets, 0, Index("g0", sp_g))
    seg_b = runtime_segment_broadcast(seg_s, offsets, 0, Index("e0", sp_e))

    prog_idx = Program(
        {
            "gathered": gathered,
            "scattered": scattered,
            "smax": smax,
        }
    )
    prog_csr = Program({"seg_s": seg_s, "seg_b": seg_b})
    feeds = {
        "table": rng.normal(size=(5, 3)),
        "init": np.full((5, 3), -5.0, dtype=np.float64),
        "idx": np.array([0, 2, 1, 4, 2, 0, 3, 1], dtype=np.int64),
        "offsets": np.array([0, 3, 5, 8], dtype=np.int64),
    }
    assert_program_parity(
        prog_idx,
        feeds,
        backends=("interpreter", "optimize", "native_cpu", "cpu_resident", "cuda_emit"),
        tmp_path=tmp_path,
    )
    assert_program_parity(
        prog_csr,
        feeds,
        backends=("interpreter", "optimize"),
        tmp_path=tmp_path,
    )


@pytest.mark.cross_backend
def test_cross_backend_einsum_strided_and_large_reductions(tmp_path: Path) -> None:
    """Exercise general strided einsum, large cooperative reductions, grouped_einsum,
    and runtime_cartesian_select/scatter_add across CPU and CUDA codegen.
    """
    rng = np.random.default_rng(303)
    # Strided 4D einsum + large-axis reduction (triggers cooperative reduction in cuda_emit)
    a = make_generic_input("a", (2, 3, 4, 5), dtype="float64", differentiable=True)
    b = make_generic_input("b", (2, 5, 6), dtype="float64", differentiable=True)
    big = make_generic_input("big", (4, 128), dtype="float64", differentiable=True)

    c_ein = xp.einsum("bijk,bkl->bijl", a, b)
    big_red = xp.sum(big * big, axis=1)

    prog_ein = Program({"c_ein": c_ein.node, "big_red": big_red.node})
    feeds_ein = {
        "a": rng.normal(size=(2, 3, 4, 5)),
        "b": rng.normal(size=(2, 5, 6)),
        "big": rng.normal(size=(4, 128)),
    }
    assert_program_parity(
        prog_ein,
        feeds_ein,
        backends=("interpreter", "optimize", "native_cpu", "cpu_resident", "cuda_emit"),
        tmp_path=tmp_path,
    )
    assert_ad_parity(
        Program({"loss": xp.sum(c_ein).node}),
        feeds_ein,
        output_name="loss",
        diff_inputs=("a", "b"),
        check_vjp=True,
        check_jvp=True,
        check_hvp=True,
    )

    # grouped_einsum & runtime_cartesian_select / runtime_cartesian_scatter_add
    sp_e = IndexSpace("e", "matrix", 6)
    sp_m = IndexSpace("m", "matrix", 3)
    sp_k = IndexSpace("k", "matrix", 4)
    sp_n = IndexSpace("n", "matrix", 2)
    sp_off = IndexSpace("off", "matrix", 3)
    lhs = input_tensor(
        "lhs",
        TensorSpec(
            (Index("e", sp_e), Index("m", sp_m), Index("k", sp_k)),
            dtype="float64",
            role="input",
        ),
    )
    rhs = input_tensor(
        "rhs",
        TensorSpec(
            (Index("e", sp_e), Index("k", sp_k), Index("n", sp_n)),
            dtype="float64",
            role="input",
        ),
    )
    offs = input_tensor(
        "offs", TensorSpec((Index("off", sp_off),), dtype="int64", role="input")
    )
    sp_g = IndexSpace("g", "matrix", 2)
    ge = grouped_einsum("mk,kn->mn", lhs, rhs, offs, Index("g", sp_g))

    sp_a = IndexSpace("a", "matrix", 4)
    sp_b = IndexSpace("b", "matrix", 4)
    sp_l = IndexSpace("l", "matrix", 3)
    mat = input_tensor(
        "mat",
        TensorSpec((Index("a", sp_a), Index("b", sp_b)), dtype="float64", role="input"),
    )
    mp = input_tensor(
        "mp", TensorSpec((Index("l", sp_l),), dtype="int64", role="input")
    )
    csel = runtime_cartesian_select(
        mat, ((0, mp, Index("l0", sp_l)), (1, mp, Index("l1", sp_l)))
    )
    cscat = runtime_cartesian_scatter_add(
        csel, ((0, mp), (1, mp)), (Index("a2", sp_a), Index("b2", sp_b))
    )

    prog_sp = Program({"ge": ge, "csel": csel, "cscat": cscat})
    feeds_sp = {
        "lhs": rng.normal(size=(6, 3, 4)),
        "rhs": rng.normal(size=(6, 4, 2)),
        "offs": np.array([0, 2, 6], dtype=np.int64),
        "mat": rng.normal(size=(4, 4)),
        "mp": np.array([0, 2, 1], dtype=np.int64),
    }
    res_sp = execute(prog_sp, feeds_sp)
    res_opt = execute(optimize(prog_sp), feeds_sp)
    for k in ("ge", "csel", "cscat"):
        np.testing.assert_allclose(
            res_opt.outputs[k], res_sp.outputs[k], rtol=1e-12, atol=1e-12
        )

    # Independent NumPy reference verification for grouped_einsum & runtime cartesian select/scatter.
    lhs_v, rhs_v, offs_v = feeds_sp["lhs"], feeds_sp["rhs"], feeds_sp["offs"]
    ge_ref = np.zeros((2, 3, 2), dtype=np.float64)
    for g in range(2):
        for e_i in range(int(offs_v[g]), int(offs_v[g + 1])):
            ge_ref[g] += lhs_v[e_i] @ rhs_v[e_i]
    np.testing.assert_allclose(res_sp.outputs["ge"], ge_ref, rtol=1e-12, atol=1e-12)

    mat_v, mp_v = feeds_sp["mat"], feeds_sp["mp"]
    csel_ref = mat_v[np.ix_(mp_v, mp_v)]
    np.testing.assert_allclose(res_sp.outputs["csel"], csel_ref, rtol=1e-12, atol=1e-12)
    cscat_ref = np.zeros((4, 4), dtype=np.float64)
    for i0, a0 in enumerate(mp_v):
        for i1, b0 in enumerate(mp_v):
            cscat_ref[a0, b0] += csel_ref[i0, i1]
    np.testing.assert_allclose(
        res_sp.outputs["cscat"], cscat_ref, rtol=1e-12, atol=1e-12
    )


@pytest.mark.cross_backend
def test_dynamic_ne_gnn_parity_across_multiple_runtime_shapes(tmp_path: Path) -> None:
    """Verify assert_dynamic_parity across 3 distinct runtime (N, E) graph sizes."""
    rng = np.random.default_rng(404)
    tr = ArrayApiTracer()
    w_emb = rng.normal(scale=0.3, size=(2, 4)).astype(np.float64)
    w_msg = rng.normal(scale=0.3, size=(11, 4)).astype(np.float64)

    pos = tr.register_input("pos", (7, 3), dtype="float64", differentiable=True)
    ei = tr.register_input("edge_index", (2, 11), dtype="int64")
    nt = tr.register_input("node_types", (7,), dtype="int64")
    with tr.activate():
        h = tr.take(tr.asarray(w_emb, dtype="float64"), nt, axis=0)
        src = ei[0]
        dst = ei[1]
        rij = tr.take(pos, dst, axis=0) - tr.take(pos, src, axis=0)
        feat = tr.concat(
            (tr.take(h, src, axis=0), tr.take(h, dst, axis=0), rij), axis=-1
        )
        msg = tr.tanh(tr.matmul(feat, tr.asarray(w_msg, dtype="float64")))
        agg = tr.scatter_add(tr.zeros((7, 4), dtype="float64"), dst, msg, axis=0)
        energy = tr.sum(h + agg)

    prog = Program({"energy": energy.node, "agg": agg.node})

    def _ref(
        p_v: np.ndarray, ei_v: np.ndarray, nt_v: np.ndarray
    ) -> dict[str, np.ndarray]:
        h_v = w_emb[nt_v]
        s_v, d_v = ei_v[0], ei_v[1]
        r_v = p_v[d_v] - p_v[s_v]
        m_v = np.tanh(np.concatenate([h_v[s_v], h_v[d_v], r_v], axis=-1) @ w_msg)
        a_v = np.zeros((p_v.shape[0], 4), dtype=np.float64)
        np.add.at(a_v, d_v, m_v)
        return {"energy": np.array(np.sum(h_v + a_v), dtype=np.float64), "agg": a_v}

    runtime_cases = []
    for n_rt, e_rt in ((5, 8), (9, 15), (12, 23)):
        p_v = rng.normal(size=(n_rt, 3))
        ei_v = rng.integers(0, n_rt, size=(2, e_rt), dtype=np.int64)
        nt_v = rng.integers(0, 2, size=(n_rt,), dtype=np.int64)
        runtime_cases.append(
            (
                {"pos": p_v, "edge_index": ei_v, "node_types": nt_v},
                _ref(p_v, ei_v, nt_v),
            )
        )

    assert_dynamic_parity(
        prog,
        dynamic_axes={"pos": {0: "N"}, "edge_index": {1: "E"}, "node_types": {0: "N"}},
        symbol_order=("N", "E"),
        index_target_symbols={"edge_index": "N"},
        weights=dict(tr.weights),
        runtime_cases=runtime_cases,
        emit_cuda_source=True,
        run_cpu=True,
        tmp_path=tmp_path,
    )


@pytest.mark.cross_backend
def test_wasm_export_bundle_hvp_webgpu_sharding_and_emxx_flags(tmp_path: Path) -> None:
    """Exercise mlip/wasm_export.py end-to-end: C++17 molecular + HVP bridge emission,
    WebGPU WGSL export, SHA-256 weight sharding, manifest schema, and Emscripten CLI flags.
    """
    rng = np.random.default_rng(505)
    w_emb = rng.normal(scale=0.3, size=(2, 4)).astype(np.float32)

    tr = ArrayApiTracer()
    coords = tr.register_input("coords", (5, 3), dtype="float32", differentiable=True)
    atype = tr.register_input("atype", (5,), dtype="int64", value_bound=2)
    src_idx = tr.register_input("src_idx", (7,), dtype="int64")
    dst_idx = tr.register_input("dst_idx", (7,), dtype="int64")
    with tr.activate():
        h = tr.take(tr.asarray(w_emb, dtype="float32"), atype, axis=0)
        h_s = tr.sum(h, axis=-1)
        rij = tr.take(coords, dst_idx, axis=0) - tr.take(coords, src_idx, axis=0)
        r2 = tr.sum(rij * rij, axis=-1)
        edge_e = tr.exp(-0.25 * r2) * (1.0 + tr.take(h_s, dst_idx, axis=0))
        e_atom = tr.scatter_add(
            tr.zeros((5,), dtype="float32"), dst_idx, edge_e, axis=0
        )
        energy = tr.sum(e_atom)
    prog_e = optimize(Program({"energy": energy.node}))
    vjp = transpose_program(prog_e, ("energy",), inputs=("coords",))
    # Build joint energy+forces program with constant cotangent bar_energy = 1.0
    from generative_compiler.tensor import ad_program
    from generative_compiler.tensor import ir as tensor_ir

    rev = vjp.program
    one_f32 = tensor_ir.constant(1, TensorSpec(dtype="float32", role="constant"))
    rev_in = {nd.attrs["name"]: nd for nd in rev.nodes if nd.op == "input"}
    rev_sub = ad_program._rebuild(rev, {rev_in["bar_energy"]: one_f32})
    e_in_rev = ad_program._rebuild(
        prog_e,
        {
            nd: rev_in[nd.attrs["name"]]
            for nd in prog_e.nodes
            if nd.op == "input" and nd.attrs["name"] in rev_in
        },
    )
    forces_node = tensor_ir.add(rev_sub.outputs["bar_coords"], coefficients=(-1,))
    prog_ef = optimize(
        Program({"energy": e_in_rev.outputs["energy"], "forces": forces_node})
    )
    traced = TracedMlipProgram(
        program=prog_ef,
        dynamic_axes={
            "coords": {0: "N"},
            "atype": {0: "N"},
            "src_idx": {0: "E"},
            "dst_idx": {0: "E"},
        },
        symbol_order=("N", "E"),
        weight_feeds=dict(tr.weights),
        seed_input_name="coords",
        index_target_symbols={"src_idx": "N", "dst_idx": "N"},
    )
    spec = MlipModelSpec(
        architecture="toy-wasm-mlip",
        type_map=("H", "O"),
        rcut=5.0,
        training_level="unit-test",
    )

    out_dir = tmp_path / "wasm_bundle"
    art = export_traced_mlip_bundle(
        traced,
        spec,
        out_dir,
        model_id="toy_mlip",
        display_name="Toy WASM MLIP",
        weight_storage_dtype="float32",
        shard_mb=0,
        compile_wasm=False,
        export_webgpu=True,
        export_hvp=True,
        huggingface_base_url="https://example.invalid/hf",
        modelscope_base_url="https://example.invalid/ms",
    )
    assert art.cpp_path.is_file()
    cpp_text = art.cpp_path.read_text(encoding="utf-8")
    assert "_mlip_eval" in cpp_text or "mlip_eval" in cpp_text
    assert art.manifest_path.is_file()
    manifest = json.loads(art.manifest_path.read_text(encoding="utf-8"))
    assert manifest["model_id"] == "toy_mlip"
    assert manifest["elements"] == ["H", "O"]
    assert art.webgpu_wgsl_path is not None and art.webgpu_wgsl_path.is_file()
    assert art.hvp_cpp_path is not None and art.hvp_cpp_path.is_file()

    # Multi-shard weight splitting & SHA-256 verification
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    blob = bytes(range(256)) * 4
    meta, paths = _write_weight_shards(shard_dir, blob, shard_bytes=300)
    assert len(meta) == 4 and len(paths) == 4
    assert b"".join(p.read_bytes() for p in paths) == blob

    # Exercise compile_mlip_wasm_bundle (both single-threaded and pthreaded flags)
    # using a lightweight fake em++ stub so no Emscripten SDK is required.
    fake_emxx = tmp_path / "fake_emxx.sh"
    args_log = tmp_path / "emxx_args.txt"
    fake_emxx.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$@" >> "{args_log}"
out=""
prev=""
for a in "$@"; do
  if [ "$prev" = "-o" ]; then out="$a"; fi
  prev="$a"
done
echo "// fake mjs" > "$out"
echo "fake wasm" > "${{out%.mjs}}.wasm"
""",
        encoding="utf-8",
    )
    fake_emxx.chmod(fake_emxx.stat().st_mode | stat.S_IEXEC)
    tensor_inc = Path(__file__).resolve().parents[2] / "src" / "tensor"

    w_st, j_st = compile_mlip_wasm_bundle(
        art.cpp_path,
        out_dir,
        model_id="toy_mlip",
        tensor_include_dir=tensor_inc,
        emxx=str(fake_emxx),
        compiler_cache=None,
        threaded=False,
    )
    assert w_st.is_file() and j_st.is_file()

    w_mt, j_mt = compile_mlip_wasm_bundle(
        art.cpp_path,
        out_dir,
        model_id="toy_mlip",
        tensor_include_dir=tensor_inc,
        eigen_include_dir=tmp_path,
        emxx=str(fake_emxx),
        compiler_cache=None,
        threaded=True,
        pthread_pool_size=4,
    )
    assert w_mt.is_file() and j_mt.is_file()
    logged = args_log.read_text(encoding="utf-8")
    assert "-msimd128" in logged
    assert "-pthread" in logged
    assert "-DGENERATIVEQC_CPU_RESIDENT_USE_EIGEN" in logged

    # Reject non-coordinate traces cleanly.
    tr_bad = ArrayApiTracer()
    ev = tr_bad.register_input("edge_vec", (5, 3), dtype="float32")
    with tr_bad.activate():
        e_bad = tr_bad.sum(ev * ev)

    bad_prog = TracedMlipProgram(
        program=Program({"energy": e_bad.node}),
        dynamic_axes={"edge_vec": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        seed_input_name="edge_vec",
    )
    with pytest.raises(ValueError, match="coordinate-based trace"):
        export_traced_mlip_bundle(bad_prog, spec, tmp_path / "bad", model_id="bad")
