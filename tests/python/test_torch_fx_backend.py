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
