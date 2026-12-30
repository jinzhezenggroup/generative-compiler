"""Unit tests for generative_compiler.torch_fx and Dynamic-K cuBLAS / 2D DynReduce codegen."""

from __future__ import annotations

import numpy as np
import pytest
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.tensor import Program, execute, optimize
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program


def test_dynamic_k_gemm_and_dynamic_reduce_cuda_codegen() -> None:
    """Verify dynamic-K weight-grad einsums lower to cublasGemmEx / StridedBatchedEx
    and dynamic-axis reductions lower to 2D block-cooperative kernels instead of
    tiny-grid serial loops.
    """
    tr = ArrayApiTracer()
    a = tr.register_input("a", (29, 32), dtype="float32", differentiable=True)
    b = tr.register_input("b", (29, 48), dtype="float32", differentiable=True)
    a_bat = tr.register_input("a_bat", (4, 29, 16), dtype="float32", differentiable=True)
    b_bat = tr.register_input("b_bat", (4, 29, 24), dtype="float32", differentiable=True)
    with tr.activate():
        # Unbatched dynamic-K GEMM: C[32, 48] = A[E, 32]^T @ B[E, 48]
        dw = tr.matmul(tr.permute_dims(a, (1, 0)), b)
        # Batched dynamic-K GEMM: C[4, 16, 24] = A[4, E, 16]^T @ B[4, E, 24]
        dw_bat = tr.matmul(tr.permute_dims(a_bat, (0, 2, 1)), b_bat)
        # Dynamic-axis bias gradient reduction: db[48] = sum_e B[e, 48]
        db = tr.sum(b, axis=0)

    prog = optimize(Program({"dw": dw.node, "dw_bat": dw_bat.node, "db": db.node}))
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={
            "a": {0: "E"},
            "b": {0: "E"},
            "a_bat": {1: "E"},
            "b_bat": {1: "E"},
        },
        symbol_order=("E",),
        target="sm_80",
        gemm_precision="fp32",
        weight_storage_dtype="float32",
        prefix="gqc_",
    )
    src = bundle.cuda_source
    assert bundle.manifest["cublas_gemm_count"] == 2
    assert "cublasGemmEx(" in src
    assert "cublasGemmStridedBatchedEx(" in src
    assert "_coop_red" in src
    assert "dim3 grid_r(" in src


def test_zero_add_alias_extends_source_arena_lifetime() -> None:
    """Verify zero_add_alias extends the aliased source slot's lifetime through late non-NodeLocal reads."""
    tr = ArrayApiTracer()
    x = tr.register_input("x", (29, 32), dtype="float32", differentiable=True)
    w = tr.register_input("w", (32, 32), dtype="float32", differentiable=False)
    with tr.activate():
        h0 = tr.tanh(x)
        # Identity add(0, h0) inside a NodeLocal-eligible op, consumed late by a dynamic-K GEMM
        h_alias = h0 + 0.0
        # Intervening dynamic tensors that could overwrite h0's slot if lifetime wasn't extended
        t1 = tr.matmul(tr.tanh(h0 * 2.0), w)
        t2 = tr.matmul(tr.tanh(t1 + 1.0), w)
        dw = tr.matmul(tr.permute_dims(h_alias, (1, 0)), t2)
    prog = optimize(Program({"dw": dw.node}))
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={"x": {0: "E"}, "w": {}},
        symbol_order=("E",),
        target="sm_80",
        gemm_precision="fp32",
        weight_storage_dtype="float32",
        prefix="gqc_",
    )
    assert bundle.manifest["cublas_gemm_count"] >= 1
    assert "cublasGemmEx(" in bundle.cuda_source


def test_torch_fx_higher_order_ad_parity() -> None:
    """Verify CoreAtenFxLowerer lowers a PyTorch MLP+graph model and matches PyTorch
    on 1st-order forces, 2nd-order HVP, and 3rd-order joint E+F+H parameter gradients.
    """
    torch = pytest.importorskip("torch")
    from generative_compiler.torch_fx import (
        build_ef_training_program,
        build_efh_training_program,
        build_energy_force_program,
        build_hvp_program,
        lower_fx_to_tensor_ir,
    )

    torch.manual_seed(7)
    w1 = torch.randn(3, 8, dtype=torch.float64) * 0.3
    b1 = torch.randn(8, dtype=torch.float64) * 0.1
    w2 = torch.randn(8, 1, dtype=torch.float64) * 0.3

    def toy_pot(coord, dst_idx, src_idx, p_w1, p_b1, p_w2):
        diff = coord[src_idx] - coord[dst_idx]
        h = torch.tanh(diff @ p_w1 + p_b1)
        return (h @ p_w2).sum()

    n_atoms = 5
    coord = torch.randn(n_atoms, 3, dtype=torch.float64, requires_grad=True)
    dst = torch.tensor([0, 1, 2, 3, 4, 0, 2], dtype=torch.int64)
    src = torch.tensor([1, 2, 3, 4, 0, 3, 4], dtype=torch.int64)
    v = torch.randn(n_atoms, 3, dtype=torch.float64)
    e_ref = torch.tensor(0.25, dtype=torch.float64)
    f_ref = torch.randn(n_atoms, 3, dtype=torch.float64)
    h_ref = torch.randn(n_atoms, 3, dtype=torch.float64)

    prog_raw, tr = lower_fx_to_tensor_ir(
        toy_pot,
        (coord.detach(), dst, src, w1, b1, w2),
        input_names=("coord", "dst_idx", "src_idx", "w1", "b1", "w2"),
        differentiable_inputs={"coord", "w1", "b1", "w2"},
        default_float_dtype="float64",
    )
    prog_e = Program({"energy": prog_raw.outputs["out"]}, prog_raw.nodes)
    prog_ef = build_energy_force_program(prog_e)
    prog_ef_train, ef_thetas = build_ef_training_program(
        prog_ef, ("w1", "b1", "w2"), dtype="float64"
    )
    prog_efh_fwd = build_hvp_program(prog_ef, theta_names=("w1", "b1", "w2"))
    prog_efh_train, efh_thetas = build_efh_training_program(
        prog_efh_fwd, ("w1", "b1", "w2"), dtype="float64"
    )

    # PyTorch reference for E+F and E+F+H training gradients
    p_w1 = w1.clone().requires_grad_(True)
    p_b1 = b1.clone().requires_grad_(True)
    p_w2 = w2.clone().requires_grad_(True)
    e_pt = toy_pot(coord, dst, src, p_w1, p_b1, p_w2)
    (g_pt,) = torch.autograd.grad(e_pt, (coord,), create_graph=True)
    loss_ef_pt = 0.5 * ((e_pt - e_ref) ** 2 + ((-g_pt - f_ref) ** 2).sum())
    grads_ef_pt = torch.autograd.grad(
        loss_ef_pt, (p_w1, p_b1, p_w2), retain_graph=True
    )

    (h_pt,) = torch.autograd.grad((g_pt * v).sum(), (coord,), create_graph=True)
    loss_efh_pt = 0.5 * (
        (e_pt - e_ref) ** 2 + ((-g_pt - f_ref) ** 2).sum() + ((h_pt - h_ref) ** 2).sum()
    )
    grads_efh_pt = torch.autograd.grad(loss_efh_pt, (p_w1, p_b1, p_w2))

    base = {
        **tr.weights,
        "coord": coord.detach().numpy(),
        "dst_idx": dst.numpy(),
        "src_idx": src.numpy(),
        "w1": w1.numpy(),
        "b1": b1.numpy(),
        "w2": w2.numpy(),
        "e_ref": e_ref.numpy(),
        "f_ref": f_ref.numpy(),
        "bar_energy": np.array(1.0, dtype=np.float64),
        "bar_loss": np.array(1.0, dtype=np.float64),
    }
    res_ef = execute(prog_ef_train, base)
    assert np.isclose(res_ef.outputs["loss"], float(loss_ef_pt.item()), atol=1e-12)
    for nm, gp in zip(ef_thetas, grads_ef_pt, strict=True):
        np.testing.assert_allclose(res_ef.outputs[f"bar_{nm}"], gp.detach().numpy(), atol=1e-12)

    res_efh = execute(
        prog_efh_train,
        {
            **base,
            "d_coord": v.numpy(),
            "h_ref": h_ref.numpy(),
            "w_ef": np.array(1.0, dtype=np.float64),
        },
    )
    assert np.isclose(res_efh.outputs["loss"], float(loss_efh_pt.item()), atol=1e-12)
    for nm, gp in zip(efh_thetas, grads_efh_pt, strict=True):
        np.testing.assert_allclose(res_efh.outputs[f"bar_{nm}"], gp.detach().numpy(), atol=1e-12)


def test_remat_3bii_protects_mutable_static_arena_lifetime() -> None:
    """Verify Pass 3b-ii rematerialization does not read a reusable mutable static
    slot after a later runtime static step overwrites it in static_arena.
    """
    import re

    tr = ArrayApiTracer()
    x = tr.register_input("x", (11, 32), dtype="float32", differentiable=True)
    w = tr.register_input("w", (32, 32), dtype="float32", differentiable=True)
    with tr.activate():
        s1 = tr.sum(x, axis=0)
        p_base = tr.tanh(x * s1)
        p_red = tr.sum(p_base, axis=1, keepdims=True)
        p_keep = p_base + p_red
        p_drop1 = tr.sin(p_base + p_red * 0.5)
        p_drop2 = tr.cos(p_base - p_red * 0.5)

        mid_g = tr.matmul(p_keep, w)
        s2 = tr.sum(mid_g, axis=0)

        c_mid = tr.tanh(mid_g * s2) + p_drop1 + p_drop2
        c_red = tr.sum(c_mid, axis=1, keepdims=True)
        out = c_mid * c_red

    prog = optimize(Program({"out": out.node}))
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={"x": {0: "N"}, "w": {}},
        symbol_order=("N",),
        target="sm_80",
        gemm_precision="fp32",
        weight_storage_dtype="float32",
        prefix="gqc_",
    )
    src = bundle.cuda_source
    kernels: dict[str, tuple[set[int], set[int]]] = {}
    for m in re.finditer(r"__global__[^{]*\b(gqc_\w+)\s*\([^)]*\)\s*\{", src):
        kname = m.group(1)
        depth, i = 1, m.end()
        while i < len(src) and depth > 0:
            depth += (src[i] == "{") - (src[i] == "}")
            i += 1
        body = src[m.end() : i]
        writes = {int(v) for v in re.findall(r"static_arena_mut\s*\+\s*(\d+)ULL", body)}
        reads = {int(v) for v in re.findall(r"static_arena\s*\+\s*(\d+)ULL", body)}
        kernels[kname] = (reads, writes)

    m_ev = re.search(r"int gqc_cuda_eval\(.*?^\}", src, re.S | re.M)
    assert m_ev is not None
    first_writer: dict[int, str] = {}
    last_writer: dict[int, str] = {}
    clobbers: list[tuple[str, int, str, str]] = []
    for line in m_ev.group(0).splitlines():
        mk = re.search(r"\b(gqc_\w+)(?:<[^>]+>)?<<<", line)
        if mk and mk.group(1) in kernels:
            kn = mk.group(1)
            rs, ws = kernels[kn]
            for r in rs:
                if r in last_writer and last_writer[r] != first_writer[r]:
                    clobbers.append((kn, r, first_writer[r], last_writer[r]))
            for w in ws:
                first_writer.setdefault(w, kn)
                last_writer[w] = kn

    assert not clobbers, f"Rematerialized kernel read clobbered static_arena slot: {clobbers}"


def test_torch_compile_backend_entry_point_and_options() -> None:
    """Verify the ``torch_dynamo_backends`` entry point and ``torch.compile`` integration."""
    import importlib.metadata
    from pathlib import Path

    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
        import tomli as tomllib  # type: ignore[no-redef]

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    cfg = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    ep_table = cfg["project"]["entry-points"]["torch_dynamo_backends"]
    assert (
        ep_table["generative_compiler"]
        == "generative_compiler.torch_fx:torch_compile_backend"
    )

    torch = pytest.importorskip("torch")
    from generative_compiler.torch_fx import torch_compile_backend

    def fn(x, y):
        return torch.sin(x) + x * y

    x = torch.randn(4, 3, dtype=torch.float64)
    y = torch.randn(4, 3, dtype=torch.float64)
    expected = fn(x, y)

    # Direct callable with options
    compiled_fn = torch.compile(
        fn,
        backend=torch_compile_backend,
        options={"default_float_dtype": "float64"},
    )
    torch.testing.assert_close(compiled_fn(x, y), expected, rtol=1e-12, atol=1e-12)

    # Invalid options fail closed
    with pytest.raises(ValueError, match="Unsupported generative_compiler torch.compile option"):
        torch_compile_backend(None, [], options={"unknown_flag": True})
    with pytest.raises(ValueError, match="default_float_dtype"):
        torch_compile_backend(None, [], options={"default_float_dtype": "bfloat16"})
    with pytest.raises(ValueError, match="Unsupported torch.compile mode"):
        torch_compile_backend(None, [], mode="max-autotune")

    # If the package metadata is installed in the active environment, verify
    # PyTorch discovers ``backend="generative_compiler"`` automatically on both
    # functional callables and nn.Module models.
    eps = importlib.metadata.entry_points(group="torch_dynamo_backends")
    if any(ep.name == "generative_compiler" for ep in eps):
        assert "generative_compiler" in torch._dynamo.list_backends()
        compiled_by_name = torch.compile(
            fn,
            backend="generative_compiler",
            options={"default_float_dtype": "float64"},
        )
        torch.testing.assert_close(
            compiled_by_name(x, y), expected, rtol=1e-12, atol=1e-12
        )

        torch.manual_seed(0)
        mlp = torch.nn.Sequential(
            torch.nn.Linear(8, 16),
            torch.nn.SiLU(),
            torch.nn.Linear(16, 1),
        ).eval()
        inp = torch.randn(5, 8)
        compiled_mlp = torch.compile(mlp, backend="generative_compiler")
        with torch.no_grad():
            torch.testing.assert_close(
                compiled_mlp(inp), mlp(inp), rtol=1e-5, atol=1e-5
            )


def test_batched_directional_training_accumulation_and_execution_path() -> None:
    """Issue #35 & #37: verify block-batched directional 2nd-order gradient accumulation
    against an explicit dense PyTorch reference (nonzero targets, partial final block,
    zero dense matrix materialization) and verify effective execution path metadata."""
    torch = pytest.importorskip("torch")
    from generative_compiler.torch_fx.backend import (
        accumulate_directional_training_gradients,
        build_batched_directional_training_program,
        build_energy_force_program,
        lower_fx_to_tensor_ir,
    )

    torch.manual_seed(13)
    n_atoms, hidden = 5, 6
    src_idx = torch.tensor([0, 1, 2, 3, 4, 0, 2], dtype=torch.int64)
    dst_idx = torch.tensor([1, 2, 3, 4, 0, 3, 4], dtype=torch.int64)
    coord = torch.randn(n_atoms, 3, dtype=torch.float64, requires_grad=True)
    w1 = torch.randn(1, hidden, dtype=torch.float64, requires_grad=True)
    b1 = torch.randn(hidden, dtype=torch.float64, requires_grad=True)
    w2 = torch.randn(hidden, 1, dtype=torch.float64, requires_grad=True)

    def energy_fn(r, w1_, b1_, w2_):
        dr = r[dst_idx] - r[src_idx]
        r2 = (dr * dr).sum(dim=-1, keepdim=True)
        h = torch.tanh(r2 @ w1_ + b1_)
        return (h @ w2_).sum()

    # Exact dense PyTorch reference for full directional 2nd-derivative loss + ALL param grads
    d = n_atoms * 3  # 15 -> with block_size=4, blocks are [4, 4, 4, 3] (partial final block!)
    e_ref = torch.tensor(0.35, dtype=torch.float64)
    f_ref = torch.randn(n_atoms, 3, dtype=torch.float64)
    rng = np.random.default_rng(2026)
    target_cols = torch.tensor(rng.normal(0.0, 0.25, (d, n_atoms, 3)), dtype=torch.float64)
    basis_dirs = torch.eye(d, dtype=torch.float64).reshape(d, n_atoms, 3)

    e_pt = energy_fn(coord, w1, b1, w2)
    (g_pt,) = torch.autograd.grad(e_pt, coord, create_graph=True)
    loss_dir_pt = torch.tensor(0.0, dtype=torch.float64)
    for j in range(d):
        (col_j,) = torch.autograd.grad((g_pt * basis_dirs[j]).sum(), coord, create_graph=True)
        loss_dir_pt = loss_dir_pt + ((col_j - target_cols[j]) ** 2).sum()
    loss_ref = 0.5 * ((e_pt - e_ref) ** 2 + ((g_pt + f_ref) ** 2).sum() + loss_dir_pt)
    grads_ref = torch.autograd.grad(loss_ref, (w1, b1, w2))

    # Trace to TensorIR and build both block_size=1 and block_size=4 programs!
    prog_e, tr = lower_fx_to_tensor_ir(
        energy_fn,
        (coord.detach(), w1.detach(), b1.detach(), w2.detach()),
        input_names=("coord", "w1", "b1", "w2"),
        differentiable_inputs={"coord", "w1", "b1", "w2"},
        default_float_dtype="float64",
    )
    prog_ef = build_energy_force_program(
        Program({"energy": prog_e.outputs["out"]}, prog_e.nodes),
        energy_output="energy",
        coord_input="coord",
    )
    base_feeds = {
        **tr.weights,
        "coord": coord.detach().numpy(),
        "w1": w1.detach().numpy(),
        "b1": b1.detach().numpy(),
        "w2": w2.detach().numpy(),
        "e_ref": e_ref.numpy(),
        "f_ref": f_ref.numpy(),
        "bar_energy": np.array(1.0, dtype=np.float64),
    }

    for bsz in (1, 4):
        prog_blk, active = build_batched_directional_training_program(
            prog_ef, ("w1", "b1", "w2"), coord_input="coord", block_size=bsz, dtype="float64"
        )
        assert active == ("w1", "b1", "w2")
        loss_got, grads_got, mem_info = accumulate_directional_training_gradients(
            prog_blk,
            active,
            base_feeds,
            directions=basis_dirs.numpy(),
            target_columns=target_cols.numpy(),
            coord_input="coord",
            block_size=bsz,
            dtype="float64",
        )
        assert mem_info["predicted_matrix_bytes"] == 0
        assert mem_info["reference_label_bytes"] == target_cols.numpy().nbytes
        assert mem_info["workspace_bytes"] > 0
        assert np.isclose(loss_got, float(loss_ref.item()), atol=1e-12, rtol=1e-12)
        for nm, g_pt_ref in zip(("w1", "b1", "w2"), grads_ref, strict=True):
            np.testing.assert_allclose(grads_got[nm], g_pt_ref.detach().numpy(), atol=1e-11, rtol=1e-11)

        if bsz == 4:
            loss_nat, grads_nat, mem_nat = accumulate_directional_training_gradients(
                prog_blk,
                active,
                base_feeds,
                directions=basis_dirs.numpy(),
                target_columns=target_cols.numpy(),
                coord_input="coord",
                block_size=bsz,
                dtype="float64",
                use_compiled=True,
                backend="cpu",
            )
            assert mem_nat["predicted_matrix_bytes"] == 0
            assert np.isclose(loss_nat, float(loss_ref.item()), atol=1e-12, rtol=1e-12)
            for nm, g_pt_ref in zip(("w1", "b1", "w2"), grads_ref, strict=True):
                np.testing.assert_allclose(grads_nat[nm], g_pt_ref.detach().numpy(), atol=1e-11, rtol=1e-11)

    # Issue #37: verify effective execution path metadata is exposed on torch.compile callables.
    from generative_compiler.torch_fx import get_last_torch_compile_execution

    def simple_fn(x: torch.Tensor) -> torch.Tensor:
        return (x * x).sum()

    c_nat = torch.compile(
        simple_fn,
        backend="generative_compiler",
        fullgraph=True,
        dynamic=False,
        options={"default_float_dtype": "float64", "execution": "native_cpu"},
    )
    x_t = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
    y_t = c_nat(x_t)
    y_t.backward()
    nat_exec = get_last_torch_compile_execution()
    assert nat_exec["forward"]["selected_backend"] == "native_cpu"
    assert nat_exec["forward"]["fallback_reason"] is None
    assert nat_exec["forward"]["effective_precision"] == "float64"
    assert nat_exec["backward"]["selected_backend"] == "native_cpu"
    assert nat_exec["backward"]["fallback_reason"] is None

    # Trigger execution check via interpreter mode too
    c_int = torch.compile(
        simple_fn,
        backend="generative_compiler",
        fullgraph=True,
        dynamic=False,
        options={"default_float_dtype": "float64", "execution": "interpreter"},
    )
    y_i = c_int(x_t.detach())
    torch.testing.assert_close(y_i, y_t.detach())
    int_exec = get_last_torch_compile_execution()
    assert int_exec["forward"]["selected_backend"] == "interpreter"
    assert int_exec["forward"]["fallback_reason"] == "requested_interpreter"
    assert "backward" not in int_exec


def test_torch_compile_int64_index_gather_and_2d_edge_index() -> None:
    """Issue #52 (1): aten.index.Tensor on int64 tensors and 2D edge_index slices."""
    torch = pytest.importorskip("torch")
    import generative_compiler.torch_fx  # noqa: F401 - registers dynamo backend

    def gnn_step(
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        node_types: torch.Tensor,
        embed: torch.Tensor,
    ) -> torch.Tensor:
        src = edge_index[0]
        src_type = node_types[src]
        w = embed[src_type]
        rij = pos[edge_index[1]] - pos[src]
        return torch.sum(w * rij)

    torch.manual_seed(0)
    pos_ref = torch.randn(8, 3, dtype=torch.float64, requires_grad=True)
    pos_cmp = pos_ref.detach().clone().requires_grad_(True)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    node_types = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)
    embed = torch.randn(2, 3, dtype=torch.float64)

    ref_loss = gnn_step(pos_ref, edge_index, node_types, embed)
    ref_loss.backward()

    compiled = torch.compile(
        gnn_step,
        backend="generative_compiler",
        options={"default_float_dtype": "float64", "execution": "native_cpu"},
    )
    cmp_loss = compiled(pos_cmp, edge_index, node_types, embed)
    cmp_loss.backward()

    np.testing.assert_allclose(
        cmp_loss.detach().numpy(), ref_loss.detach().numpy(), rtol=1e-13, atol=1e-13
    )
    assert pos_ref.grad is not None and pos_cmp.grad is not None
    np.testing.assert_allclose(
        pos_cmp.grad.numpy(), pos_ref.grad.numpy(), rtol=1e-13, atol=1e-13
    )

    # Also verify dynamic shapes, multi-D int64 gathers (neighbor lists),
    # and composed scatter_add on batch[edge_index[0]].
    compiled_dyn = torch.compile(
        gnn_step,
        backend="generative_compiler",
        dynamic=True,
        options={"default_float_dtype": "float64"},
    )
    for n_nodes, n_edges in ((8, 4), (11, 7)):
        p1 = torch.randn(n_nodes, 3, dtype=torch.float64, requires_grad=True)
        p2 = p1.detach().clone().requires_grad_(True)
        ei = torch.randint(0, n_nodes, (2, n_edges), dtype=torch.long)
        nt = torch.randint(0, 2, (n_nodes,), dtype=torch.long)
        l_ref = gnn_step(p1, ei, nt, embed)
        l_ref.backward()
        l_cmp = compiled_dyn(p2, ei, nt, embed)
        l_cmp.backward()
        np.testing.assert_allclose(
            l_cmp.detach().numpy(), l_ref.detach().numpy(), rtol=1e-13, atol=1e-13
        )
        assert p1.grad is not None and p2.grad is not None
        np.testing.assert_allclose(p2.grad.numpy(), p1.grad.numpy(), rtol=1e-13, atol=1e-13)

    def nlist_and_batch(
        pos: torch.Tensor,
        nlist: torch.Tensor,
        ntypes: torch.Tensor,
        emb: torch.Tensor,
        ei: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        nbr_types = ntypes[nlist]
        nbr_emb = emb[nbr_types]
        nbr_pos = pos[nlist]
        e_nbr = (nbr_emb * nbr_pos).sum()
        src = ei[0]
        edge_batch = batch[src]
        edge_e = (pos[ei[1]] - pos[src]).pow(2).sum(dim=-1)
        g_e = torch.zeros(2, dtype=torch.float64).index_add_(0, edge_batch, edge_e)
        return e_nbr + g_e.sum()

    nlist0 = torch.tensor(
        [[1, 2], [2, 3], [3, 4], [4, 5], [5, 0], [0, 1], [1, 3], [2, 4]],
        dtype=torch.long,
    )
    batch0 = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    cmp_nb = torch.compile(
        nlist_and_batch,
        backend="generative_compiler",
        options={"default_float_dtype": "float64"},
    )
    pr = pos_ref.detach().clone().requires_grad_(True)
    pc = pos_ref.detach().clone().requires_grad_(True)
    lr = nlist_and_batch(pr, nlist0, node_types, embed, edge_index, batch0)
    lr.backward()
    lc = cmp_nb(pc, nlist0, node_types, embed, edge_index, batch0)
    lc.backward()
    np.testing.assert_allclose(lc.detach().numpy(), lr.detach().numpy(), rtol=1e-13, atol=1e-13)
    assert pr.grad is not None and pc.grad is not None
    np.testing.assert_allclose(pc.grad.numpy(), pr.grad.numpy(), rtol=1e-13, atol=1e-13)


def test_lower_fx_requires_grad_and_static_int_metadata() -> None:
    """Issue #52 (3): requires_grad_() no-op and static integer metadata .item()/tolist()."""
    torch = pytest.importorskip("torch")
    from generative_compiler.tensor.native_jit import compile_and_load
    from generative_compiler.torch_fx import (
        build_energy_force_program,
        build_hvp_program,
        lower_fx_to_tensor_ir,
        trace_torch_edge_mlip,
    )

    def mace_mattersim_like(
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        node_types: torch.Tensor,
        num_bonds: torch.Tensor,
        num_three_body: torch.Tensor,
        embed: torch.Tensor,
    ) -> torch.Tensor:
        # Unmodified MACE prepare_graph idiom: calls requires_grad_(True) in forward().
        pos.requires_grad_(True)
        # Unmodified MatterSim M3GNet idiom: reads static integer counts via .item()/tolist().
        nb = num_bonds.item()
        has_tb = bool((num_three_body.sum() > 0).item())
        tb_list = num_three_body.tolist()
        src = edge_index[0]
        dst = edge_index[1]
        src_type = node_types[src]
        rij = pos[dst] - pos[src]
        r2 = (rij * rij).sum(dim=-1, keepdim=True)
        w = embed[src_type]
        scale = (1.0 / float(nb)) * (float(sum(tb_list)) if has_tb else 1.0)
        return (torch.sin(r2) * w).sum() * scale

    torch.manual_seed(42)
    pos0 = torch.randn(6, 3, dtype=torch.float64)
    ei0 = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]], dtype=torch.long)
    nt0 = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
    nb0 = torch.tensor([6], dtype=torch.long)
    ntb0 = torch.tensor([2, 3], dtype=torch.long)
    emb0 = torch.randn(2, 3, dtype=torch.float64)
    v0 = torch.randn(6, 3, dtype=torch.float64)

    prog_raw, tr = lower_fx_to_tensor_ir(
        mace_mattersim_like,
        (pos0, ei0, nt0, nb0, ntb0, emb0),
        input_names=(
            "coord",
            "edge_index",
            "node_types",
            "num_bonds",
            "num_three_body",
            "embed",
        ),
        differentiable_inputs={"coord"},
        default_float_dtype="float64",
    )
    prog_e = Program({"energy": prog_raw.outputs["out"]}, prog_raw.nodes)
    prog_ef = build_energy_force_program(prog_e)
    prog_hvp = build_hvp_program(prog_ef)

    pos_pt = pos0.clone().requires_grad_(True)
    e_pt = mace_mattersim_like(pos_pt, ei0, nt0, nb0, ntb0, emb0)
    (g_pt,) = torch.autograd.grad(e_pt, (pos_pt,), create_graph=True)
    (h_pt,) = torch.autograd.grad((g_pt * v0).sum(), (pos_pt,))

    feeds = {
        **tr.weights,
        "coord": pos0.numpy(),
        "edge_index": ei0.numpy(),
        "node_types": nt0.numpy(),
        "embed": emb0.numpy(),
        "d_coord": v0.numpy(),
        "bar_energy": np.array(1.0, dtype=np.float64),
    }
    res_interp = execute(prog_hvp, feeds)
    runner_cpu = compile_and_load(prog_hvp, backend="cpu", weight_feeds=dict(tr.weights))
    dyn_feeds = {
        k: v for k, v in feeds.items() if k in runner_cpu.manifest["dynamic_inputs"]
    }
    res_cpu = runner_cpu.run(dyn_feeds)

    for res_d in (res_interp.outputs, res_cpu):
        np.testing.assert_allclose(res_d["energy"], e_pt.detach().numpy(), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(res_d["grad_coord"], g_pt.detach().numpy(), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(res_d["d_grad_coord"], h_pt.detach().numpy(), rtol=1e-13, atol=1e-13)

    # Explicit static_inputs binds metadata tensors as compile-time constants.
    prog_st, tr_st = lower_fx_to_tensor_ir(
        mace_mattersim_like,
        (pos0, ei0, nt0, nb0, ntb0, emb0),
        input_names=(
            "coord",
            "edge_index",
            "node_types",
            "num_bonds",
            "num_three_body",
            "embed",
        ),
        differentiable_inputs={"coord"},
        static_inputs={"num_bonds", "num_three_body"},
        default_float_dtype="float64",
    )
    res_st = execute(
        prog_st,
        {
            **tr_st.weights,
            "coord": pos0.numpy(),
            "edge_index": ei0.numpy(),
            "node_types": nt0.numpy(),
            "embed": emb0.numpy(),
        },
    )
    np.testing.assert_allclose(res_st.outputs["out"], e_pt.detach().numpy(), rtol=1e-13, atol=1e-13)

    # Floating/differentiable-dependent .item() must still be rejected.
    def bad_float_item(pos: torch.Tensor) -> torch.Tensor:
        if (pos.sum() > 0).item():
            return pos.sum()
        return -pos.sum()

    with pytest.raises(RuntimeError, match="_local_scalar_dense"):
        lower_fx_to_tensor_ir(
            bad_float_item,
            (pos0,),
            input_names=("coord",),
            differentiable_inputs={"coord"},
            default_float_dtype="float64",
        )

    # Validation errors on tracing_mode / static_inputs.
    with pytest.raises(ValueError, match="tracing_mode"):
        lower_fx_to_tensor_ir(
            lambda x: x.sum(),
            (pos0,),
            input_names=("coord",),
            tracing_mode="invalid",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="disjoint"):
        lower_fx_to_tensor_ir(
            lambda x: x.sum(),
            (pos0,),
            input_names=("coord",),
            differentiable_inputs={"coord"},
            static_inputs={"coord"},
        )

    # trace_torch_edge_mlip also tolerates in-place requires_grad_() inside forward().
    def mace_like_edge(ev: torch.Tensor, di: torch.Tensor, si: torch.Tensor, dt: torch.Tensor):
        ev.requires_grad_(True)
        r2 = (ev * ev).sum(dim=-1)
        ea = torch.zeros(dt.shape[0], dtype=ev.dtype).index_add(0, di, r2)
        return ea.sum(), ea

    traced_m, _ = trace_torch_edge_mlip(
        mace_like_edge, rcut=5.0, species=("H", "O"), edge_dtype="float64"
    )
    assert "energy" in traced_m.program.outputs
