"""Tests for fused small per-edge GEMM + CSR reduction & coordinate VJP (Issue #78).

Covers:
- CPU codegen, manifest, workspace-layout, and cost-model checks:
  - Exact Issue #78 reproducer at widths 8, 16, 32 (verifies ``edge_gemm_csr_fused=True``,
    ``edge_demat_fused=True``, ``csr_edge_fused=True``, ``cublas_gemm_count == 0``,
    ``edge_demat_saved_bytes_per_edge > 0``, shared-memory weight caching, reduced
    bound-shape workspace, and portable SIMT+SMEM codegen across ``sm_70``..``sm_120``).
  - Forward-only inference (no VJP / no ``edge_grad``).
  - Transposed static weight layout (``einsum("ec,hc->eh", ...)``), biases, and
    pointwise activations (``tanh``, ``silu``, ``exp``, ``sqrt``).
  - Realistic non-tabulated 2-layer anisotropic edge network.
  - Explicit fail-closed rejection reasons: external intermediate consumer, mutable
    weight, parameter VJP on weights, width/register/occupancy cap, unsupported
    ``float64`` precision, linear final projection hoist preference, and
    ``enable_csr_edge_fusion=False``.
  - Source/plan invariance across changed trace edge counts, empty rows, and uneven tails.
- Real RTX 5090 (``sm_120``) GPU parity and performance verification (``@pytest.mark.gpu``):
  - Exact energy, assembled atomic force, and virial (``-sum_e edge_vec_e^T @ edge_grad_e``)
    parity between fused path, unfused incumbent path, and NumPy FP32 reference across:
    - widths 8, 16, 32 (with empty rows, uneven tails, sorted + unsorted ``dst_idx``,
      and dynamic edge count changes including ``E=0``),
    - forward-only inference,
    - high-degree graph (``N=256, avg_deg=128 -> E=32768``),
    - realistic 2-layer anisotropic edge network (both direct dynamic execution and
      full exported MLIP CSR bridge via ``compile_mlip_cuda_bundle`` + ``gqc_mlip_cuda_eval_host``).
  - Peak workspace bytes, global traffic estimate, cuBLAS GEMM count, and CUDA Graph
    steady-state latency comparison (fused vs unfused incumbent).
"""

from __future__ import annotations

import ctypes
import statistics
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.mlip.cuda_export import compile_mlip_cuda_bundle
from generative_compiler.mlip.spec import EdgeGraphInputs, trace_edge_mlip
from generative_compiler.tensor import Program
from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.cuda_resident_dynamic_plan import (
    CudaResidentDynamicBundle,
)
from generative_compiler.tensor.cuda_workspace_budget import (
    estimate_dynamic_cuda_workspace,
)
from generative_compiler.tensor.native_jit import (
    _find_nvcc,
    _probe_nvcc_version,
    compile_and_load,
    compile_dynamic_program,
)

if TYPE_CHECKING:
    from pathlib import Path

    from generative_compiler.array_api.array import SymbolicArray
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram
    from generative_compiler.mlip.cuda_export import MlipCudaArtifact
    from generative_compiler.mlip.spec import MlipModelSpec


def _compile_cuda_bundle(
    program: Program,
    **kwargs: Any,
) -> CudaResidentDynamicBundle:
    """Typed helper wrapping ``compile_dynamic_program(..., backend='cuda')``."""
    res = compile_dynamic_program(program, backend="cuda", **kwargs)
    assert isinstance(res, CudaResidentDynamicBundle)
    return res


class _HostView(ctypes.Structure):
    _fields_ = [
        ("nlocal", ctypes.c_int32),
        ("nall", ctypes.c_int32),
        ("inum", ctypes.c_int32),
        ("ilist", ctypes.POINTER(ctypes.c_int32)),
        ("numneigh", ctypes.POINTER(ctypes.c_int32)),
        ("firstneigh", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
        ("neigh_mask", ctypes.c_int32),
        ("x", ctypes.POINTER(ctypes.c_double)),
        ("type", ctypes.POINTER(ctypes.c_int32)),
        ("ghost_owner", ctypes.POINTER(ctypes.c_int32)),
        ("coord_to_angstrom", ctypes.c_double),
        ("energy_from_ev", ctypes.c_double),
        ("force_from_ev_ang", ctypes.c_double),
        ("virial_from_ev", ctypes.c_double),
        ("compute_energy", ctypes.c_int32),
        ("compute_virial", ctypes.c_int32),
        ("newton_pair", ctypes.c_int32),
        ("total_charge", ctypes.c_double),
        ("spin_multiplicity", ctypes.c_double),
    ]


def _detect_cuda_device() -> tuple[str, int, int] | None:
    """Lazily detect CUDA GPU availability and compute capability at test runtime."""
    if _find_nvcc() is None:
        return None
    try:
        cudart = ctypes.CDLL("libcudart.so")
        cnt = ctypes.c_int(0)
        if cudart.cudaGetDeviceCount(ctypes.byref(cnt)) != 0 or cnt.value <= 0:
            return None
        dev = ctypes.c_int(0)
        if cudart.cudaGetDevice(ctypes.byref(dev)) != 0:
            return None
        maj = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        if (
            cudart.cudaDeviceGetAttribute(ctypes.byref(maj), 75, dev.value) == 0
            and cudart.cudaDeviceGetAttribute(ctypes.byref(minor), 76, dev.value) == 0
            and maj.value > 0
        ):
            return f"sm_{maj.value}{minor.value}", int(maj.value), int(minor.value)
    except OSError:
        return None
    return None


def _build_issue78_reproducer(
    width: int,
    *,
    seed: int = 0,
    trace_n_atoms: int = 6,
    trace_n_edges: int = 24,
    edge_dtype: str = "float32",
    transpose_b: bool = False,
) -> tuple[TracedMlipProgram, MlipModelSpec, np.ndarray, np.ndarray]:
    """Build the motivating Issue #78 two-layer tanh edge-MLP + CSR scatter model."""
    rng = np.random.default_rng(seed)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    a_mat = (rng.standard_normal((3, width)) * 0.25).astype(np_dt)
    b_shape = (width, width)
    b_mat = (rng.standard_normal(b_shape) * 0.25).astype(np_dt)

    def model(g: EdgeGraphInputs) -> SymbolicArray:
        tr = g.tracer
        h1 = tr.tanh(g.edge_vec @ tr.asarray(a_mat, dtype=edge_dtype))
        if transpose_b:
            # Explicit transposed weight layout: h1 @ B^T -> einsum("ec,hc->eh", h1, B).
            h2 = tr.matmul(h1, tr.matrix_transpose(tr.asarray(b_mat, dtype=edge_dtype)))
        else:
            h2 = h1 @ tr.asarray(b_mat, dtype=edge_dtype)
        y = tr.tanh(h2)
        acc = tr.scatter_add(
            tr.zeros((g.n_atoms, width), dtype=edge_dtype), g.dst_idx, y, axis=0
        )
        return tr.sum(acc * acc)

    traced, spec = trace_edge_mlip(
        model,
        rcut=5.0,
        species=("Cu",),
        architecture=f"test-issue78-w{width}",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
    )
    return traced, spec, a_mat, b_mat


def _numpy_ref_issue78(
    edge_vec: np.ndarray,
    dst_idx: np.ndarray,
    src_idx: np.ndarray,
    n_atoms: int,
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    *,
    transpose_b: bool = False,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy reference for Issue #78 energy, edge_grad, forces, and 3x3 virial."""
    ev = np.asarray(edge_vec, dtype=np.float64)
    a64 = np.asarray(a_mat, dtype=np.float64)
    b64 = np.asarray(b_mat, dtype=np.float64)
    w = a64.shape[1]

    z1 = ev @ a64
    h1 = np.tanh(z1)
    z2 = h1 @ (b64.T if transpose_b else b64)
    y = np.tanh(z2)
    acc = np.zeros((n_atoms, w), dtype=np.float64)
    if len(dst_idx) > 0:
        np.add.at(acc, dst_idx, y)
    energy = float(np.sum(acc * acc))

    # Reverse pass
    d_acc = 2.0 * acc
    if len(dst_idx) > 0:
        d_y = d_acc[dst_idx]
        d_z2 = d_y * (1.0 - y * y)
        d_h1 = d_z2 @ (b64 if transpose_b else b64.T)
        d_z1 = d_h1 * (1.0 - h1 * h1)
        edge_grad = d_z1 @ a64.T
    else:
        edge_grad = np.zeros((0, 3), dtype=np.float64)

    forces, virial3x3 = _assemble_forces_and_virial(
        ev, edge_grad, dst_idx, src_idx, n_atoms
    )
    return energy, edge_grad, forces, virial3x3


def _assemble_forces_and_virial(
    edge_vec: np.ndarray,
    edge_grad: np.ndarray,
    dst_idx: np.ndarray,
    src_idx: np.ndarray,
    n_atoms: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble conservative atomic forces and virial ``-sum_e edge_vec_e^T @ edge_grad_e``."""
    ev = np.asarray(edge_vec, dtype=np.float64)
    eg = np.asarray(edge_grad, dtype=np.float64)
    forces = np.zeros((n_atoms, 3), dtype=np.float64)
    if len(dst_idx) > 0:
        # With edge_vec = r_src - r_dst: F_dst = +dE/d(edge_vec), F_src = -dE/d(edge_vec).
        np.add.at(forces, dst_idx, eg)
        np.add.at(forces, src_idx, -eg)
        virial3x3 = -(ev.T @ eg)
    else:
        virial3x3 = np.zeros((3, 3), dtype=np.float64)
    return forces, virial3x3


def _build_realistic_anisotropic_2layer(
    *,
    rcut: float = 5.0,
    seed: int = 19,
    trace_n_atoms: int = 6,
    trace_n_edges: int = 24,
) -> tuple[
    TracedMlipProgram,
    MlipModelSpec,
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]:
    """Build a realistic non-tabulated 2-layer anisotropic edge network (4 -> 24 -> 16)."""
    rng = np.random.default_rng(seed)
    w1 = (rng.standard_normal((4, 24)) * 0.2).astype(np.float32)
    b1 = (rng.standard_normal((24,)) * 0.05).astype(np.float32)
    w2 = (rng.standard_normal((24, 16)) * 0.2).astype(np.float32)
    b2 = (rng.standard_normal((16,)) * 0.05).astype(np.float32)
    w_read = (rng.standard_normal((16,)) * 0.1).astype(np.float32)

    def aniso_net(g: EdgeGraphInputs) -> tuple[SymbolicArray, SymbolicArray]:
        tr = g.tracer
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(r2 + 1e-12)
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r
        u_c = tr.clip(r / rcut, 0.0, 1.0)
        one_m_u = tr.asarray(np.float32(1.0)) - u_c
        env = (
            one_m_u
            * one_m_u
            * (tr.asarray(np.float32(1.0)) + tr.asarray(np.float32(2.0)) * u_c)
        )
        feat = tr.stack([r / rcut, ux, uy, uz], axis=-1)
        z1 = feat @ tr.asarray(w1) + tr.asarray(b1)[None, :]
        h1 = z1 / (1.0 + tr.exp(-z1))  # SiLU activation
        z2 = h1 @ tr.asarray(w2) + tr.asarray(b2)[None, :]
        msg = tr.tanh(z2) * env[:, None]
        acc = tr.scatter_add(
            tr.zeros((g.n_atoms, 16), dtype="float32"), g.dst_idx, msg, axis=0
        )
        atom_e = tr.sum(tr.tanh(acc) * tr.asarray(w_read)[None, :], axis=-1)
        return tr.sum(atom_e), atom_e

    traced, spec = trace_edge_mlip(
        aniso_net,
        rcut=rcut,
        species=("Si",),
        architecture="test-aniso-2layer-edge-gemm-csr",
        edge_dtype="float32",
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
    )
    return traced, spec, (w1, b1, w2, b2, w_read)


def _numpy_ref_anisotropic_2layer(
    edge_vec: np.ndarray,
    dst_idx: np.ndarray,
    src_idx: np.ndarray,
    n_atoms: int,
    params: tuple[np.ndarray, ...],
    rcut: float = 5.0,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy reference for the realistic 2-layer anisotropic edge network."""
    w1, b1, w2, b2, w_read = (np.asarray(p, dtype=np.float64) for p in params)
    ev = np.asarray(edge_vec, dtype=np.float64)
    if len(dst_idx) == 0:
        return 0.0, np.zeros((0, 3)), np.zeros((n_atoms, 3)), np.zeros((3, 3))

    r2 = np.sum(ev * ev, axis=-1)
    r = np.sqrt(r2 + 1e-12)
    inv_r = 1.0 / r
    u = ev * inv_r[:, None]
    u_raw = r / rcut
    u_c = np.clip(u_raw, 0.0, 1.0)
    env = (1.0 - u_c) ** 2 * (1.0 + 2.0 * u_c)
    feat = np.concatenate([(r / rcut)[:, None], u], axis=-1)  # (E, 4)

    z1 = feat @ w1 + b1[None, :]
    sig1 = 1.0 / (1.0 + np.exp(-z1))
    h1 = z1 * sig1
    z2 = h1 @ w2 + b2[None, :]
    t2 = np.tanh(z2)
    msg = t2 * env[:, None]

    acc = np.zeros((n_atoms, 16), dtype=np.float64)
    np.add.at(acc, dst_idx, msg)
    t_acc = np.tanh(acc)
    atom_e = np.sum(t_acc * w_read[None, :], axis=-1)
    energy = float(np.sum(atom_e))

    # Reverse pass
    d_acc = (1.0 - t_acc * t_acc) * w_read[None, :]
    d_msg = d_acc[dst_idx]
    d_t2 = d_msg * env[:, None]
    d_env = np.sum(d_msg * t2, axis=-1)
    d_z2 = d_t2 * (1.0 - t2 * t2)
    d_h1 = d_z2 @ w2.T
    d_silu = sig1 * (1.0 + z1 * (1.0 - sig1))
    d_z1 = d_h1 * d_silu
    d_feat = d_z1 @ w1.T  # (E, 4)

    # d_env / d_u_c = -6 * u_c * (1 - u_c)
    d_uc = np.where(
        (u_raw > 0.0) & (u_raw < 1.0), d_env * (-6.0 * u_c * (1.0 - u_c)), 0.0
    )
    d_r_direct = (d_uc + d_feat[:, 0]) / rcut
    d_u = d_feat[:, 1:4]
    # u = ev / r => dL/dev = d_u / r - ((d_u . ev) / r^3) * ev + (d_r_direct / r) * ev
    dot_du_ev = np.sum(d_u * ev, axis=-1)
    d_r_total = d_r_direct - dot_du_ev / (r * r)
    edge_grad = d_u * inv_r[:, None] + (d_r_total * inv_r)[:, None] * ev

    forces, virial3x3 = _assemble_forces_and_virial(
        ev, edge_grad, dst_idx, src_idx, n_atoms
    )
    return energy, edge_grad, forces, virial3x3


def _make_graph_with_empty_rows_and_tails(
    n_atoms: int,
    *,
    max_deg: int,
    seed: int,
    sorted_dst: bool = True,
    empty_rows: tuple[int, ...] = (0, 3, 7),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic edge graph containing empty rows and uneven row lengths."""
    rng = np.random.default_rng(seed)
    dst_list: list[int] = []
    src_list: list[int] = []
    empty_set = {r for r in empty_rows if 0 <= r < n_atoms}
    for i in range(n_atoms):
        if i in empty_set:
            continue
        # Mix short (1..7), uneven tail (9, 13, 19), and longer rows.
        deg = int(rng.integers(1, max_deg + 1))
        for _ in range(deg):
            j = int(rng.integers(0, n_atoms))
            if j == i:
                j = (i + 1) % n_atoms
            dst_list.append(i)
            src_list.append(j)
    dst_idx = np.asarray(dst_list, dtype=np.int64)
    src_idx = np.asarray(src_list, dtype=np.int64)
    n_edges = len(dst_idx)
    # Edge vectors well inside rcut=5.0 and bounded away from 0.
    dirs = rng.normal(size=(n_edges, 3))
    dirs /= np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-6)
    radii = rng.uniform(0.9, 4.2, size=(n_edges, 1))
    edge_vec = (dirs * radii).astype(np.float32)
    if not sorted_dst and n_edges > 1:
        perm = rng.permutation(n_edges)
        dst_idx = dst_idx[perm]
        src_idx = src_idx[perm]
        edge_vec = edge_vec[perm]
    return edge_vec, dst_idx, src_idx


# ---------------------------------------------------------------------------
# CPU Tests: Matcher, Cost Model, Codegen, Manifest & Rejection Diagnostics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("width", [8, 16, 32])
@pytest.mark.parametrize("transpose_b", [False, True])
def test_issue78_reproducer_matches_and_eliminates_cublas_gemms(
    width: int, transpose_b: bool
) -> None:
    """Exact Issue #78 reproducer fuses at widths 8, 16, 32 with zero cuBLAS GEMMs."""
    traced, _, _, _ = _build_issue78_reproducer(width, transpose_b=transpose_b)

    fused = _compile_cuda_bundle(
        traced.program,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_120",
        enable_csr_edge_fusion=True,
    )
    unfused = _compile_cuda_bundle(
        traced.program,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_120",
        enable_csr_edge_fusion=False,
    )

    m = fused.manifest
    assert m["edge_gemm_csr_fused"] is True
    assert m["edge_demat_fused"] is True
    assert m["csr_edge_fused"] is True
    assert m["cublas_gemm_count"] == 0
    assert m["edge_demat_saved_e_slots"] >= 4
    assert m["edge_demat_saved_bytes_per_edge"] >= 256
    assert m["edge_gemm_csr_rejection_reason"] is None

    cost = m["edge_gemm_csr_cost"]
    assert isinstance(cost, dict)
    assert cost["profitable"] is True
    assert cost["weight_smem_bytes"] > 0
    assert cost["recompute_flops_per_edge"] > 0
    assert cost["estimated_regs_per_thread"] <= 160
    assert cost["estimated_occupancy"] >= 0.25
    assert cost["linear_hoist_preferred"] is False

    # Verify clean portable SIMT + shared-memory CUDA source (no unguarded SM PTX).
    src = fused.cuda_source
    assert "__shared__ float smem_w[" in src
    assert "edge_gemm_csr_fwd" in src
    assert "edge_gemm_csr_bwd" in src
    assert "edge_gemm_csr_bwd_direct" in src
    assert "mma.sync" not in src
    assert "ldmatrix" not in src
    if width > 32:
        assert "smem_acc[" in src
    if width > 16:
        assert "smem_dout[" in src

    # Bound-shape workspace from #74 must drop substantially versus unfused incumbent.
    ws_fused = estimate_dynamic_cuda_workspace(fused, {"N": 1000, "E": 32000})
    ws_unfused = estimate_dynamic_cuda_workspace(unfused, {"N": 1000, "E": 32000})
    assert ws_fused.required_workspace_bytes < ws_unfused.required_workspace_bytes
    assert (
        unfused.manifest["edge_gemm_csr_rejection_reason"] == "csr_edge_fusion_disabled"
    )


def test_forward_only_inference_fuses_without_bwd_kernel() -> None:
    """Forward-only inference (no VJP / edge_grad) fuses cleanly with zero cuBLAS GEMMs."""
    rng = np.random.default_rng(1)
    a_mat = (rng.standard_normal((3, 16)) * 0.2).astype(np.float32)
    b_mat = (rng.standard_normal((16, 16)) * 0.2).astype(np.float32)
    bias = (rng.standard_normal((16,)) * 0.05).astype(np.float32)

    tr = ArrayApiTracer()
    ev = tr.register_input("edge_vec", (24, 3), dtype="float32")
    di = tr.register_input("dst_idx", (24,), dtype="int64")
    w_a = tr.register_input("w_A", (3, 16), dtype="float32")
    w_b = tr.register_input("w_B", (16, 16), dtype="float32")
    b_v = tr.register_input("bias", (16,), dtype="float32")
    y = tr.tanh(tr.tanh(ev @ w_a) @ w_b + b_v[None, :])
    acc = tr.scatter_add(tr.zeros((6, 16), dtype="float32"), di, y, axis=0)
    en = tr.sum(acc * acc)

    bundle = _compile_cuda_bundle(
        Program({"energy": en.node}),
        dynamic_axes={"edge_vec": {0: "E"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        weight_feeds={"w_A": a_mat, "w_B": b_mat, "bias": bias},
        target="sm_80",
    )
    m = bundle.manifest
    assert m["edge_gemm_csr_fused"] is True
    assert m["edge_demat_fused"] is True
    assert m["cublas_gemm_count"] == 0
    assert m["edge_gemm_csr_cost"]["recompute_flops_per_edge"] == 0
    assert "edge_gemm_csr_fwd" in bundle.cuda_source
    assert "edge_gemm_csr_bwd" not in bundle.cuda_source


def test_realistic_2layer_anisotropic_network_matches() -> None:
    """Realistic 2-layer anisotropic edge MLP (r + u + envelope + biases + SiLU/tanh) fuses."""
    traced, _, _ = _build_realistic_anisotropic_2layer()
    bundle = _compile_cuda_bundle(
        traced.program,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_120",
    )
    m = bundle.manifest
    assert m["edge_gemm_csr_fused"] is True
    assert m["csr_edge_fused"] is True
    assert m["cublas_gemm_count"] == 0
    assert m["edge_demat_saved_bytes_per_edge"] >= 1024
    assert m["edge_gemm_csr_rejection_reason"] is None


def test_rejection_reasons_preserve_unfused_path() -> None:
    """Verify explicit fail-closed rejection reasons for every unsupported/unprofitable case."""
    rng = np.random.default_rng(3)
    a_mat = (rng.standard_normal((3, 16)) * 0.2).astype(np.float32)
    b_mat = (rng.standard_normal((16, 16)) * 0.2).astype(np.float32)

    # 1. External consumer of intermediate edge tensor.
    tr = ArrayApiTracer()
    ev = tr.register_input("edge_vec", (24, 3), dtype="float32")
    di = tr.register_input("dst_idx", (24,), dtype="int64")
    w_a = tr.register_input("w_A", (3, 16), dtype="float32")
    w_b = tr.register_input("w_B", (16, 16), dtype="float32")
    h1 = tr.tanh(ev @ w_a)
    y = tr.tanh(h1 @ w_b)
    acc = tr.scatter_add(tr.zeros((6, 16), dtype="float32"), di, y, axis=0)
    en = tr.sum(acc * acc) + tr.sum(h1 * h1)
    b_ext = _compile_cuda_bundle(
        Program({"energy": en.node}),
        dynamic_axes={"edge_vec": {0: "E"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        weight_feeds={"w_A": a_mat, "w_B": b_mat},
        target="sm_120",
    )
    assert b_ext.manifest["edge_gemm_csr_fused"] is False
    assert b_ext.manifest["edge_gemm_csr_rejection_reason"] == "external_edge_consumer"

    # 2. Mutable weight (not frozen in weight_feeds).
    tr = ArrayApiTracer()
    ev = tr.register_input("edge_vec", (24, 3), dtype="float32")
    di = tr.register_input("dst_idx", (24,), dtype="int64")
    w_a = tr.register_input("w_A", (3, 16), dtype="float32")
    w_b = tr.register_input("w_B", (16, 16), dtype="float32")
    y = tr.tanh(tr.tanh(ev @ w_a) @ w_b)
    acc = tr.scatter_add(tr.zeros((6, 16), dtype="float32"), di, y, axis=0)
    en = tr.sum(acc * acc)
    b_mut = _compile_cuda_bundle(
        Program({"energy": en.node}),
        dynamic_axes={"edge_vec": {0: "E"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        weight_feeds={"w_B": b_mat},  # w_A omitted -> mutable runtime input!
        target="sm_120",
    )
    assert b_mut.manifest["edge_gemm_csr_fused"] is False
    assert b_mut.manifest["edge_gemm_csr_rejection_reason"] == "mutable_weight"

    # 3. Weight requiring parameter VJP (differentiable training graph).
    tr = ArrayApiTracer()
    ev = tr.register_input("edge_vec", (24, 3), dtype="float32", differentiable=True)
    di = tr.register_input("dst_idx", (24,), dtype="int64")
    w_a = tr.register_input("w_A", (3, 16), dtype="float32", differentiable=True)
    w_b = tr.register_input("w_B", (16, 16), dtype="float32", differentiable=True)
    y = tr.tanh(tr.tanh(ev @ w_a) @ w_b)
    acc = tr.scatter_add(tr.zeros((6, 16), dtype="float32"), di, y, axis=0)
    en = tr.sum(acc * acc)
    grad_prog = transpose_program(
        Program({"energy": en.node}), ("energy",), inputs=("edge_vec", "w_A", "w_B")
    ).program
    b_pvjp = _compile_cuda_bundle(
        grad_prog,
        dynamic_axes={"edge_vec": {0: "E"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        weight_feeds={
            "w_A": a_mat,
            "w_B": b_mat,
            "bar_energy": np.array(1.0, dtype=np.float32),
        },
        target="sm_120",
    )
    assert b_pvjp.manifest["edge_gemm_csr_fused"] is False
    assert (
        b_pvjp.manifest["edge_gemm_csr_rejection_reason"] == "weight_requires_param_vjp"
    )

    # 4. Width exceeding register/occupancy cap (W=64) and hard width cap (W=96).
    tr64, _, _, _ = _build_issue78_reproducer(64)
    b64 = _compile_cuda_bundle(
        tr64.program,
        dynamic_axes=tr64.dynamic_axes,
        symbol_order=tr64.symbol_order,
        weight_feeds=tr64.weight_feeds,
        index_target_symbols=tr64.index_target_symbols,
        target="sm_120",
    )
    assert b64.manifest["edge_gemm_csr_fused"] is False
    assert (
        b64.manifest["edge_gemm_csr_rejection_reason"]
        == "register_pressure_exceeds_cap"
    )
    assert b64.manifest["edge_gemm_csr_cost"]["profitable"] is False

    tr96, _, _, _ = _build_issue78_reproducer(96)
    b96 = _compile_cuda_bundle(
        tr96.program,
        dynamic_axes=tr96.dynamic_axes,
        symbol_order=tr96.symbol_order,
        weight_feeds=tr96.weight_feeds,
        index_target_symbols=tr96.index_target_symbols,
        target="sm_120",
    )
    assert b96.manifest["edge_gemm_csr_fused"] is False
    assert b96.manifest["edge_gemm_csr_rejection_reason"] == "width_exceeds_cap"

    # 5. Unsupported float64 precision.
    tr_f64, _, _, _ = _build_issue78_reproducer(16, edge_dtype="float64")
    b_f64 = _compile_cuda_bundle(
        tr_f64.program,
        dynamic_axes=tr_f64.dynamic_axes,
        symbol_order=tr_f64.symbol_order,
        weight_feeds=tr_f64.weight_feeds,
        index_target_symbols=tr_f64.index_target_symbols,
        target="sm_120",
    )
    assert b_f64.manifest["edge_gemm_csr_fused"] is False
    assert b_f64.manifest["edge_gemm_csr_rejection_reason"] == "unsupported_dtype"

    # 6. Linear final projection without outer nonlinearity -> hoist preferred.
    def linear_final_model(g: EdgeGraphInputs) -> SymbolicArray:
        tr_l = g.tracer
        y_l = tr_l.tanh(g.edge_vec @ tr_l.asarray(a_mat)) @ tr_l.asarray(b_mat)
        acc_l = tr_l.scatter_add(
            tr_l.zeros((g.n_atoms, 16), dtype="float32"), g.dst_idx, y_l, axis=0
        )
        return tr_l.sum(acc_l * acc_l)

    tr_lin, _ = trace_edge_mlip(
        linear_final_model,
        rcut=5.0,
        species=("Cu",),
        architecture="test-linear-final",
        edge_dtype="float32",
        trace_n_atoms=6,
        trace_n_edges=24,
        include_src_idx=False,
        enable_linear_map_push=False,
    )
    b_lin = _compile_cuda_bundle(
        tr_lin.program,
        dynamic_axes=tr_lin.dynamic_axes,
        symbol_order=tr_lin.symbol_order,
        weight_feeds=tr_lin.weight_feeds,
        index_target_symbols=tr_lin.index_target_symbols,
        target="sm_120",
    )
    assert b_lin.manifest["edge_gemm_csr_fused"] is False
    assert (
        b_lin.manifest["edge_gemm_csr_rejection_reason"]
        == "linear_final_projection_hoist_preferred"
    )
    assert b_lin.manifest["edge_gemm_csr_cost"]["linear_hoist_preferred"] is True


def test_source_and_plan_invariance_across_changed_edge_counts_and_targets() -> None:
    """Generated CUDA kernel & layout plan are invariant across trace extents and SM targets."""
    tr_small, _, _, _ = _build_issue78_reproducer(
        16, seed=42, trace_n_atoms=6, trace_n_edges=24
    )
    tr_large, _, _, _ = _build_issue78_reproducer(
        16, seed=42, trace_n_atoms=19, trace_n_edges=137
    )

    b_small = _compile_cuda_bundle(
        tr_small.program,
        dynamic_axes=tr_small.dynamic_axes,
        symbol_order=tr_small.symbol_order,
        weight_feeds=tr_small.weight_feeds,
        index_target_symbols=tr_small.index_target_symbols,
        target="sm_120",
    )
    b_large = _compile_cuda_bundle(
        tr_large.program,
        dynamic_axes=tr_large.dynamic_axes,
        symbol_order=tr_large.symbol_order,
        weight_feeds=tr_large.weight_feeds,
        index_target_symbols=tr_large.index_target_symbols,
        target="sm_120",
    )
    assert b_small.cuda_source == b_large.cuda_source
    assert b_small.manifest["dyn_slot_count"] == b_large.manifest["dyn_slot_count"]
    assert b_small.manifest["cublas_gemm_count"] == 0

    # Portable SIMT+SMEM codegen works identically across sm_70..sm_120.
    for arch in ("sm_70", "sm_80", "sm_90", "sm_120"):
        b_arch = _compile_cuda_bundle(
            tr_small.program,
            dynamic_axes=tr_small.dynamic_axes,
            symbol_order=tr_small.symbol_order,
            weight_feeds=tr_small.weight_feeds,
            index_target_symbols=tr_small.index_target_symbols,
            target=arch,
        )
        assert b_arch.manifest["edge_gemm_csr_fused"] is True
        assert b_arch.cuda_source == b_small.cuda_source


def test_regression_unwrap_static_view_never_crosses_shape_changing_reshape_and_transpose() -> (
    None
):
    """_unwrap_static_view must never unwrap a shape-changing reshape across a 2D transpose."""
    from generative_compiler.common.cuda_target import cuda_target_info
    from generative_compiler.tensor.cuda_dynamic_edge_gemm_csr import (
        _unwrap_static_view,
    )
    from generative_compiler.tensor.cuda_plan import plan_cuda
    from generative_compiler.tensor.ir import (
        add as ir_add,
    )
    from generative_compiler.tensor.ir import (
        broadcast as ir_broadcast,
    )
    from generative_compiler.tensor.ir import (
        einsum as ir_einsum,
    )
    from generative_compiler.tensor.ir import (
        input_tensor as ir_input,
    )
    from generative_compiler.tensor.ir import (
        reduce_sum as ir_reduce_sum,
    )
    from generative_compiler.tensor.ir import (
        reshape as ir_reshape,
    )
    from generative_compiler.tensor.ir import (
        runtime_indexed_scatter_add as ir_scatter_add,
    )
    from generative_compiler.tensor.ir import (
        tanh as ir_tanh,
    )
    from generative_compiler.tensor.ir import (
        transpose as ir_transpose,
    )
    from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

    rng = np.random.default_rng(701)
    m_2x8 = (rng.standard_normal((2, 8)) * 0.3).astype(np.float32)
    w_a = (rng.standard_normal((3, 16)) * 0.25).astype(np.float32)

    for target_shape_name, make_reshaped in (
        (
            "flat_16",
            lambda t_8x2, h_ax: ir_reshape(t_8x2, (h_ax,)),
        ),
        (
            "mat_4x4",
            lambda t_8x2, _h_ax: ir_reshape(
                t_8x2,
                (
                    Index("r4", IndexSpace("r4", "matrix", 4)),
                    Index("c4", IndexSpace("c4", "matrix", 4)),
                ),
            ),
        ),
    ):
        e_ax = Index("e", IndexSpace("e24", "matrix", 24))
        n_ax = Index("n", IndexSpace("n6", "matrix", 6))
        d3 = Index("d", IndexSpace("d3", "matrix", 3))
        h16 = Index("h", IndexSpace("h16", "matrix", 16))
        r2 = Index("r2", IndexSpace("r2", "matrix", 2))
        c8 = Index("c8", IndexSpace("c8", "matrix", 8))

        ev = ir_input("edge_vec", TensorSpec((e_ax, d3), dtype="float32", role="input"))
        di = ir_input("dst_idx", TensorSpec((e_ax,), dtype="int64", role="input"))
        wa_in = ir_input("w_A", TensorSpec((d3, h16), dtype="float32", role="input"))
        m_in = ir_input("m_2x8", TensorSpec((r2, c8), dtype="float32", role="input"))

        t_8x2 = ir_transpose(m_in, (1, 0))
        reshaped_t = make_reshaped(t_8x2, h16)
        if target_shape_name == "flat_16":
            b_e = ir_broadcast(reshaped_t, (e_ax, h16), (1,))
            y = ir_tanh(ir_add(ir_einsum("ed,dh->eh", ev, wa_in), b_e))
        else:
            # Flatten (4, 4) -> (16,) after reshape to feed bias; still traverses transpose!
            flat_after = ir_reshape(reshaped_t, (h16,))
            b_e = ir_broadcast(flat_after, (e_ax, h16), (1,))
            y = ir_tanh(ir_add(ir_einsum("ed,dh->eh", ev, wa_in), b_e))
        acc = ir_scatter_add(y, ((0, di),), (n_ax, h16))
        en = ir_reduce_sum(acc, (0, 1))
        prog = Program({"energy": en})

        plan = plan_cuda(prog, cuda_target_info("sm_120"))
        # Locate the reshape step right after transpose(m_2x8, (1, 0)) and verify
        # _unwrap_static_view stops BEFORE unwrapping across the transpose.
        m_step = next(
            idx
            for idx, st in enumerate(plan.steps)
            if st.node.op == "input" and st.node.attrs.get("name") == "m_2x8"
        )
        t_step = next(
            idx
            for idx, st in enumerate(plan.steps)
            if st.node.op == "transpose" and st.inputs == (m_step,)
        )
        r_step = next(
            idx
            for idx, st in enumerate(plan.steps)
            if st.node.op == "reshape" and t_step in st.inputs
        )
        root_s, trans_flag = _unwrap_static_view(plan, r_step)
        assert root_s == t_step
        assert trans_flag is False

        # Full compilation must succeed cleanly (never silently corrupt layout).
        bundle = _compile_cuda_bundle(
            prog,
            dynamic_axes={"edge_vec": {0: "E"}, "dst_idx": {0: "E"}},
            symbol_order=("N", "E"),
            index_target_symbols={"dst_idx": "N"},
            weight_feeds={"w_A": w_a, "m_2x8": m_2x8},
            target="sm_120",
        )
        assert bundle.cuda_source


def test_regression_indexed_f32_expr_rejects_permuted_3d_static_broadcast() -> None:
    """Permuted multi-axis static broadcast (axes=(2, 1, 3)) must NOT emit contiguous + _k."""
    from generative_compiler.tensor.ir import (
        add as ir_add,
    )
    from generative_compiler.tensor.ir import (
        broadcast as ir_broadcast,
    )
    from generative_compiler.tensor.ir import (
        einsum as ir_einsum,
    )
    from generative_compiler.tensor.ir import (
        input_tensor as ir_input,
    )
    from generative_compiler.tensor.ir import (
        reduce_sum as ir_reduce_sum,
    )
    from generative_compiler.tensor.ir import (
        reshape as ir_reshape,
    )
    from generative_compiler.tensor.ir import (
        runtime_indexed_scatter_add as ir_scatter_add,
    )
    from generative_compiler.tensor.ir import (
        tanh as ir_tanh,
    )
    from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

    rng = np.random.default_rng(702)
    w_a = (rng.standard_normal((3, 16)) * 0.25).astype(np.float32)
    bias_3d = np.arange(16, dtype=np.float32).reshape(2, 4, 2) * 0.1

    e_ax = Index("e", IndexSpace("e24", "matrix", 24))
    n_ax = Index("n", IndexSpace("n6", "matrix", 6))
    d3 = Index("d", IndexSpace("d3", "matrix", 3))
    h16 = Index("h", IndexSpace("h16", "matrix", 16))
    a4 = Index("a4", IndexSpace("a4", "matrix", 4))
    b2 = Index("b2", IndexSpace("b2", "matrix", 2))
    c2 = Index("c2", IndexSpace("c2", "matrix", 2))

    ev = ir_input("edge_vec", TensorSpec((e_ax, d3), dtype="float32", role="input"))
    di = ir_input("dst_idx", TensorSpec((e_ax,), dtype="int64", role="input"))
    wa_in = ir_input("w_A", TensorSpec((d3, h16), dtype="float32", role="input"))
    b3_in = ir_input("bias_3d", TensorSpec((b2, a4, c2), dtype="float32", role="input"))

    # Permuted broadcast: (2, 4, 2) -> (E, 4, 2, 2) with axes=(2, 1, 3)!
    proj = ir_reshape(ir_einsum("ed,dh->eh", ev, wa_in), (e_ax, a4, b2, c2))
    b_perm = ir_broadcast(b3_in, (e_ax, a4, b2, c2), (2, 1, 3))
    added = ir_reshape(ir_add(proj, b_perm), (e_ax, h16))
    y = ir_tanh(added)
    acc = ir_scatter_add(y, ((0, di),), (n_ax, h16))
    en = ir_reduce_sum(acc, (0, 1))

    bundle = _compile_cuda_bundle(
        Program({"energy": en}),
        dynamic_axes={"edge_vec": {0: "E"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        weight_feeds={"w_A": w_a, "bias_3d": bias_3d},
        target="sm_120",
    )
    assert bundle.manifest["edge_gemm_csr_fused"] is True
    # Permuted broadcast must NOT use contiguous ``+ _k`` indexing on bias_3d!
    src = bundle.cuda_source
    i0 = src.index("gqc_edge_gemm_fwd_step(")
    i1 = src.index("\n}\n", i0)
    fwd_step_src = src[i0:i1]
    assert "+ _k)" not in fwd_step_src
    # Element (a4=0, b2=1, c2=0) -> flat idx 2 must read bias_3d[1, 0, 0] -> offset + 8!
    assert "+ 8)" in fwd_step_src


def test_regression_second_rank2_e_input_before_edge_vec_rejected_cleanly() -> None:
    """A second rank-2 float32 E-axis input preceding edge_vec must reject, never crash."""
    rng = np.random.default_rng(703)
    w_a = (rng.standard_normal((3, 16)) * 0.2).astype(np.float32)
    w_x = (rng.standard_normal((4, 16)) * 0.2).astype(np.float32)

    tr = ArrayApiTracer()
    # Register extra rank-2 E-axis input BEFORE edge_vec!
    extra_e = tr.register_input("extra_e", (24, 4), dtype="float32")
    ev = tr.register_input("edge_vec", (24, 3), dtype="float32")
    di = tr.register_input("dst_idx", (24,), dtype="int64")
    wa_sym = tr.register_input("w_A", (3, 16), dtype="float32")
    wx_sym = tr.register_input("w_X", (4, 16), dtype="float32")
    y = tr.tanh(ev @ wa_sym + extra_e @ wx_sym)
    acc = tr.scatter_add(tr.zeros((6, 16), dtype="float32"), di, y, axis=0)
    en = tr.sum(acc * acc)

    bundle = _compile_cuda_bundle(
        Program({"energy": en.node}),
        dynamic_axes={
            "extra_e": {0: "E"},
            "edge_vec": {0: "E"},
            "dst_idx": {0: "E"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        weight_feeds={"w_A": w_a, "w_X": w_x},
        target="sm_120",
    )
    assert bundle.manifest["edge_gemm_csr_fused"] is False
    assert bundle.manifest["edge_gemm_csr_rejection_reason"] == "unsupported_edge_input"


def test_regression_uniform_constant_scatter_and_edge_grad_rejected_cleanly() -> None:
    """Zero-folded scatter/edge_grad in uniform_constants must not KeyError during emit."""
    rng = np.random.default_rng(704)
    w_a = (rng.standard_normal((3, 16)) * 0.2).astype(np.float32)

    def zero_masked_model(g: EdgeGraphInputs) -> SymbolicArray:
        tr = g.tracer
        h = tr.tanh(g.edge_vec @ tr.asarray(w_a))
        y = h * tr.zeros((g.n_edges, 16), dtype="float32")
        acc = tr.scatter_add(
            tr.zeros((g.n_atoms, 16), dtype="float32"), g.dst_idx, y, axis=0
        )
        return tr.sum(acc * acc)

    traced, _ = trace_edge_mlip(
        zero_masked_model,
        rcut=5.0,
        species=("Cu",),
        architecture="test-zero-folded-scatter",
        edge_dtype="float32",
        trace_n_atoms=6,
        trace_n_edges=24,
        include_src_idx=False,
    )
    bundle = _compile_cuda_bundle(
        traced.program,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_120",
    )
    assert bundle.manifest["edge_gemm_csr_fused"] is False
    assert bundle.cuda_source


def test_regression_checked_cuda_memset_async_in_generated_source() -> None:
    """Every cudaMemsetAsync call emitted by edge_gemm_csr must check cudaSuccess."""
    traced, _, _, _ = _build_issue78_reproducer(16, seed=705)
    bundle = _compile_cuda_bundle(
        traced.program,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_120",
    )
    assert bundle.manifest["edge_gemm_csr_fused"] is True
    memset_lines = [
        line.strip()
        for line in bundle.cuda_source.splitlines()
        if "cudaMemsetAsync(out_buf" in line
    ]
    assert len(memset_lines) == 10
    for line in memset_lines:
        assert "!= cudaSuccess" in line, f"Unchecked cudaMemsetAsync: {line}"


def test_regression_cost_model_fwd_vs_bwd_smem_thresholds() -> None:
    """Verify forward (W <= 32) vs backward (W <= 16) register/SMEM accounting across widths."""
    from generative_compiler.common.cuda_target import cuda_target_info
    from generative_compiler.tensor.cuda_dynamic_edge_demat import (
        evaluate_edge_demat_cost,
    )
    from generative_compiler.tensor.cuda_plan import plan_cuda
    from generative_compiler.tensor.dynamic_symbolic import propagate_symbolic_shapes

    for width, exp_acc_smem, exp_fwd_acc_regs, exp_bwd_dout_regs in (
        (16, 0, 16, 16),
        (24, 0, 24, 0),
        (32, 0, 32, 0),
        (48, 16 * (48 + 1) * 4, 0, 0),
    ):
        traced, _, _, _ = _build_issue78_reproducer(width, seed=710 + width)
        plan = plan_cuda(traced.program, cuda_target_info("sm_120"))
        sym_shapes, _ = propagate_symbolic_shapes(
            plan,
            traced.dynamic_axes,
            traced.symbol_order,
            index_target_symbols=traced.index_target_symbols,
        )
        e_steps = {
            i
            for i, sh in enumerate(sym_shapes)
            if any(d.sym == "E" for d in sh)
            and plan.steps[i].node.op not in ("input", "constant")
        }
        fwd_live = width
        bwd_live = width
        dec = evaluate_edge_demat_cost(
            plan,
            sym_shapes,
            fwd_steps=e_steps,
            bwd_steps=e_steps,
            allowed_inputs=set(),
            out_width=width,
            weight_smem_bytes=1024,
            total_gemm_flops_per_edge=2 * width * width,
            fwd_peak_live_floats=fwd_live,
            bwd_peak_live_floats=bwd_live,
            fwd_smem_acc_threshold=32,
            bwd_smem_dout_threshold=16,
            max_regs_per_thread=256,
            min_occupancy=0.0,
        )
        assert dec.fwd_acc_smem_bytes == exp_acc_smem
        assert dec.fwd_estimated_regs == 28 + fwd_live + exp_fwd_acc_regs
        assert dec.bwd_estimated_regs == 31 + bwd_live + exp_bwd_dout_regs


def test_regression_non_f32_constants_and_uniform_indexed_select() -> None:
    """Bool/int64 constants and uniform-constant runtime_indexed_select emit valid C++ literals."""
    from types import SimpleNamespace

    from generative_compiler.tensor.cuda_dynamic_edge_gemm_csr import (
        _emit_edge_gemm_subgraph,
    )
    from generative_compiler.tensor.cuda_resident_dynamic_plan import SymDim

    # End-to-end fused compilation using ArrayApiTracer with a bool condition,
    # where-masking, and static table lookup on dst_type_e.
    rng = np.random.default_rng(707)
    w_a = (rng.standard_normal((3, 8)) * 0.25).astype(np.float32)

    tr = ArrayApiTracer()
    ev = tr.register_input("edge_vec", (24, 3), dtype="float32")
    di = tr.register_input("dst_idx", (24,), dtype="int64")
    dt_e = tr.register_input("dst_type_e", (24,), dtype="int64")
    wa_sym = tr.register_input("w_A", (3, 8), dtype="float32")
    tab_sym = tr.register_input("uni_f32_tab", (2,), dtype="float32")
    sel_e = tr.take(tab_sym, dt_e, axis=0)
    proj = tr.tanh(ev @ wa_sym) * sel_e[:, None]
    y = tr.where(sel_e[:, None] > 1.0, proj, 0.0)
    acc = tr.scatter_add(tr.zeros((6, 8), dtype="float32"), di, y, axis=0)
    en = tr.sum(acc * acc)

    bundle = _compile_cuda_bundle(
        Program({"energy": en.node}),
        dynamic_axes={
            "edge_vec": {0: "E"},
            "dst_idx": {0: "E"},
            "dst_type_e": {0: "E"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        weight_feeds={
            "w_A": w_a,
            "uni_f32_tab": np.array([2.0, 2.0], dtype=np.float32),
        },
        target="sm_120",
    )
    assert bundle.manifest["edge_gemm_csr_fused"] is True

    # Directly verify non-f32 (int64/bool) constant and uniform_constants literal
    # formatting in _emit_edge_gemm_subgraph without triggering Fraction(*bool).
    def _mk_step(
        op: str, inputs: tuple[int, ...], dtype: str, attrs: dict[str, Any]
    ) -> SimpleNamespace:
        return SimpleNamespace(
            inputs=inputs,
            node=SimpleNamespace(
                op=op,
                attrs=attrs,
                spec=SimpleNamespace(dtype=dtype),
            ),
        )

    mock_plan = SimpleNamespace(
        steps=[
            _mk_step("input", (), "float32", {"name": "edge_vec"}),  # 0
            _mk_step("input", (), "int64", {"name": "dst_type_e"}),  # 1
            _mk_step("constant", (), "bool", {"values": (True, False)}),  # 2
            _mk_step("constant", (), "int64", {"values": (7, -3)}),  # 3
            _mk_step("input", (), "int64", {"name": "u_i64_tab"}),  # 4
            _mk_step("input", (), "bool", {"name": "u_bool_tab"}),  # 5
            _mk_step("runtime_indexed_select", (4, 1), "int64", {"axes": (0,)}),  # 6
            _mk_step("runtime_indexed_select", (5, 1), "bool", {"axes": (0,)}),  # 7
            _mk_step("broadcast", (2,), "bool", {"axes": (1,)}),  # 8
            _mk_step("broadcast", (3,), "int64", {"axes": (1,)}),  # 9
        ]
    )
    mock_shapes = [
        (SymDim("E", 1), SymDim(None, 3)),
        (SymDim("E", 1),),
        (SymDim(None, 2),),
        (SymDim(None, 2),),
        (SymDim(None, 2),),
        (SymDim(None, 2),),
        (SymDim("E", 1),),
        (SymDim("E", 1),),
        (SymDim("E", 1), SymDim(None, 2)),
        (SymDim("E", 1), SymDim(None, 2)),
    ]
    _, exprs_u, _ = _emit_edge_gemm_subgraph(
        mock_plan,
        mock_shapes,
        (6, 7, 8, 9),
        edge_vec_step=0,
        edge_vec_dim=3,
        dst_type_e_step=1,
        src_type_e_step=None,
        projections_by_step={},
        weight_smem_offset={},
        extra_array_inputs={},
        extra_expr_inputs={},
        uniform_constants={4: 5, 5: 1},
        static_offsets={},
        var_prefix="u",
    )
    assert exprs_u[6] == ["5LL"]
    assert exprs_u[7] == ["true"]
    assert exprs_u[8] == ["true", "false"]
    assert exprs_u[9] == ["7LL", "-3LL"]


# ---------------------------------------------------------------------------
# Real GPU Tests (RTX 5090 / sm_120): Parity, Edge Cases & Steady-State Latency
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("width", [8, 16, 32])
def test_gpu_issue78_widths_parity_empty_rows_tails_and_dynamic_edge_counts(
    width: int, tmp_path: Path
) -> None:
    """Real GPU parity for widths 8/16/32: energy, assembled forces, virial, empty rows, tails, dynamic E."""
    dev = _detect_cuda_device()
    if dev is None:
        pytest.skip("CUDA GPU or nvcc unavailable")
    assert dev is not None
    cuda_arch, _, _ = dev

    traced, _, a_mat, b_mat = _build_issue78_reproducer(width, seed=100 + width)

    fused = compile_and_load(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target=cuda_arch,
        enable_csr_edge_fusion=True,
        prefix=f"egc_f_{width}_",
        cache_dir=tmp_path / f"fused_{width}",
    )
    unfused = compile_and_load(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target=cuda_arch,
        enable_csr_edge_fusion=False,
        prefix=f"egc_u_{width}_",
        cache_dir=tmp_path / f"unfused_{width}",
    )

    try:
        assert fused.manifest["edge_gemm_csr_fused"] is True
        assert fused.manifest["cublas_gemm_count"] == 0
        assert unfused.manifest["edge_gemm_csr_fused"] is False

        # Test 1: Sorted CSR graph with empty rows + uneven tails (executed twice for Graph replay).
        # Test 2: Dynamic shape change (larger N, E) with unsorted dst_idx.
        # Test 3: Empty-edge graph (E = 0, N = 16).
        configs = [
            ("sorted_empty_tails_iter0", 64, 19, 11, True, (0, 1, 7, 15, 63)),
            ("sorted_empty_tails_iter1", 64, 19, 12, True, (0, 1, 7, 15, 63)),
            ("unsorted_dynamic_resize", 113, 27, 13, False, (2, 17, 99)),
        ]
        for label, n_atoms, max_deg, seed, sorted_dst, empty_rows in configs:
            ev, dst_idx, src_idx = _make_graph_with_empty_rows_and_tails(
                n_atoms,
                max_deg=max_deg,
                seed=seed,
                sorted_dst=sorted_dst,
                empty_rows=empty_rows,
            )
            feeds = {"edge_vec": ev, "dst_idx": dst_idx}
            syms = {"N": n_atoms, "E": len(dst_idx)}

            out_f = fused.run(feeds, sym_extents=syms)
            out_u = unfused.run(feeds, sym_extents=syms)

            e_ref, _eg_ref, f_ref, vir_ref = _numpy_ref_issue78(
                ev, dst_idx, src_idx, n_atoms, a_mat, b_mat
            )
            f_fused, vir_fused = _assemble_forces_and_virial(
                ev, out_f["edge_grad"], dst_idx, src_idx, n_atoms
            )
            f_unfused, vir_unfused = _assemble_forces_and_virial(
                ev, out_u["edge_grad"], dst_idx, src_idx, n_atoms
            )

            e_f = float(np.asarray(out_f["energy"]).reshape(-1)[0])
            e_u = float(np.asarray(out_u["energy"]).reshape(-1)[0])

            np.testing.assert_allclose(
                e_f,
                e_u,
                rtol=1e-4,
                atol=1e-4,
                err_msg=f"{label} energy fused vs unfused",
            )
            np.testing.assert_allclose(
                e_f, e_ref, rtol=1e-4, atol=1e-4, err_msg=f"{label} energy vs ref"
            )
            np.testing.assert_allclose(
                out_f["edge_grad"],
                out_u["edge_grad"],
                rtol=1e-4,
                atol=1e-4,
                err_msg=f"{label} edge_grad fused vs unfused",
            )
            np.testing.assert_allclose(
                f_fused,
                f_unfused,
                rtol=1e-4,
                atol=1e-4,
                err_msg=f"{label} forces fused vs unfused",
            )
            np.testing.assert_allclose(
                f_fused, f_ref, rtol=1e-4, atol=1e-4, err_msg=f"{label} forces vs ref"
            )
            np.testing.assert_allclose(
                vir_fused,
                vir_unfused,
                rtol=1e-4,
                atol=1e-4,
                err_msg=f"{label} virial fused vs unfused",
            )
            np.testing.assert_allclose(
                vir_fused,
                vir_ref,
                rtol=1e-4,
                atol=1e-4,
                err_msg=f"{label} virial vs ref",
            )

            # Verify #74 workspace layout exactness & reduction.
            est_f = estimate_dynamic_cuda_workspace(fused.manifest, syms)
            est_u = estimate_dynamic_cuda_workspace(unfused.manifest, syms)
            assert est_f.required_workspace_bytes < est_u.required_workspace_bytes

        # Empty-edge graph (E = 0): energy must be exact 0.0.
        out_zero = fused.run(
            {
                "edge_vec": np.zeros((0, 3), dtype=np.float32),
                "dst_idx": np.zeros((0,), dtype=np.int64),
            },
            sym_extents={"N": 16, "E": 0},
        )
        assert float(np.asarray(out_zero["energy"]).reshape(-1)[0]) == 0.0
    finally:
        fused.close()
        unfused.close()


@pytest.mark.gpu
def test_gpu_forward_only_and_high_degree_graph_parity(tmp_path: Path) -> None:
    """Real GPU parity for forward-only inference and high-degree CSR graph (kSplit=16)."""
    dev = _detect_cuda_device()
    if dev is None:
        pytest.skip("CUDA GPU or nvcc unavailable")
    assert dev is not None
    cuda_arch, _, _ = dev

    # 1. Forward-only inference on GPU.
    rng = np.random.default_rng(77)
    a_mat = (rng.standard_normal((3, 16)) * 0.2).astype(np.float32)
    b_mat = (rng.standard_normal((16, 16)) * 0.2).astype(np.float32)
    tr = ArrayApiTracer()
    ev_s = tr.register_input("edge_vec", (24, 3), dtype="float32")
    di_s = tr.register_input("dst_idx", (24,), dtype="int64")
    w_a = tr.register_input("w_A", (3, 16), dtype="float32")
    w_b = tr.register_input("w_B", (16, 16), dtype="float32")
    y_s = tr.tanh(tr.tanh(ev_s @ w_a) @ w_b)
    acc_s = tr.scatter_add(tr.zeros((6, 16), dtype="float32"), di_s, y_s, axis=0)
    en_s = tr.sum(acc_s * acc_s)

    fwd_prog = compile_and_load(
        Program({"energy": en_s.node}),
        backend="cuda",
        dynamic_axes={"edge_vec": {0: "E"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        weight_feeds={"w_A": a_mat, "w_B": b_mat},
        target=cuda_arch,
        prefix="egc_fwdonly_",
        cache_dir=tmp_path / "fwdonly",
    )
    try:
        assert fwd_prog.manifest["edge_gemm_csr_fused"] is True
        ev, dst_idx, src_idx = _make_graph_with_empty_rows_and_tails(
            48, max_deg=23, seed=55, sorted_dst=True
        )
        out = fwd_prog.run(
            {"edge_vec": ev, "dst_idx": dst_idx},
            sym_extents={"N": 48, "E": len(dst_idx)},
        )
        e_ref, _, _, _ = _numpy_ref_issue78(ev, dst_idx, src_idx, 48, a_mat, b_mat)
        np.testing.assert_allclose(
            float(np.asarray(out["energy"]).reshape(-1)[0]), e_ref, rtol=1e-4, atol=1e-4
        )
    finally:
        fwd_prog.close()

    # 2. High-degree CSR graph (N=256, avg_deg=128 -> E=32768, hits kSplit=16!).
    traced, _, a_hd, b_hd = _build_issue78_reproducer(16, seed=88)
    hd_fused = compile_and_load(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target=cuda_arch,
        enable_csr_edge_fusion=True,
        prefix="egc_hd_f_",
        cache_dir=tmp_path / "hd_fused",
    )
    hd_unfused = compile_and_load(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target=cuda_arch,
        enable_csr_edge_fusion=False,
        prefix="egc_hd_u_",
        cache_dir=tmp_path / "hd_unfused",
    )
    try:
        n_hd = 256
        # Highly skewed degrees: some rows empty, some degree 5, some degree 256!
        dst_l: list[int] = []
        src_l: list[int] = []
        rng_hd = np.random.default_rng(99)
        for i in range(n_hd):
            if i % 32 == 0:
                deg = 0  # empty row
            elif i % 4 == 0:
                deg = 256  # very high-degree hub atom
            else:
                deg = int(rng_hd.integers(64, 160))
            dst_l.extend([i] * deg)
            src_l.extend(rng_hd.integers(0, n_hd, size=deg).tolist())
        dst_hd = np.asarray(dst_l, dtype=np.int64)
        src_hd = np.asarray(src_l, dtype=np.int64)
        ev_hd = (rng_hd.normal(size=(len(dst_hd), 3)) * 0.6).astype(np.float32)

        syms_hd = {"N": n_hd, "E": len(dst_hd)}
        of = hd_fused.run({"edge_vec": ev_hd, "dst_idx": dst_hd}, sym_extents=syms_hd)
        ou = hd_unfused.run({"edge_vec": ev_hd, "dst_idx": dst_hd}, sym_extents=syms_hd)
        e_ref, _, f_ref, vir_ref = _numpy_ref_issue78(
            ev_hd, dst_hd, src_hd, n_hd, a_hd, b_hd
        )
        ff, vf = _assemble_forces_and_virial(
            ev_hd, of["edge_grad"], dst_hd, src_hd, n_hd
        )
        fu, vu = _assemble_forces_and_virial(
            ev_hd, ou["edge_grad"], dst_hd, src_hd, n_hd
        )

        np.testing.assert_allclose(
            float(np.asarray(of["energy"]).reshape(-1)[0]), e_ref, rtol=1e-4, atol=1e-2
        )
        np.testing.assert_allclose(ff, fu, rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(ff, f_ref, rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(vf, vu, rtol=1e-4, atol=1e-2)
        np.testing.assert_allclose(vf, vir_ref, rtol=1e-4, atol=1e-2)
    finally:
        hd_fused.close()
        hd_unfused.close()


@pytest.mark.gpu
def test_gpu_realistic_anisotropic_2layer_direct_and_mlip_csr_bridge(
    tmp_path: Path,
) -> None:
    """Real GPU parity for realistic 2-layer anisotropic edge net via direct AND MLIP CSR bridge."""
    dev = _detect_cuda_device()
    if dev is None:
        pytest.skip("CUDA GPU or nvcc unavailable")
    assert dev is not None
    cuda_arch, _, _ = dev

    rcut = 5.0
    traced, spec, params = _build_realistic_anisotropic_2layer(rcut=rcut, seed=21)

    # 1. Direct dynamic execution parity (energy, assembled forces, virial).
    direct_f = compile_and_load(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target=cuda_arch,
        enable_csr_edge_fusion=True,
        prefix="aniso_df_",
        cache_dir=tmp_path / "aniso_df",
    )
    direct_u = compile_and_load(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target=cuda_arch,
        enable_csr_edge_fusion=False,
        prefix="aniso_du_",
        cache_dir=tmp_path / "aniso_du",
    )
    try:
        assert direct_f.manifest["edge_gemm_csr_fused"] is True
        assert direct_f.manifest["cublas_gemm_count"] == 0
        ev, dst_idx, src_idx = _make_graph_with_empty_rows_and_tails(
            80, max_deg=25, seed=31, sorted_dst=True, empty_rows=(0, 5, 42)
        )
        syms = {"N": 80, "E": len(dst_idx)}
        of = direct_f.run({"edge_vec": ev, "dst_idx": dst_idx}, sym_extents=syms)
        ou = direct_u.run({"edge_vec": ev, "dst_idx": dst_idx}, sym_extents=syms)
        e_ref, _, f_ref, vir_ref = _numpy_ref_anisotropic_2layer(
            ev, dst_idx, src_idx, 80, params, rcut=rcut
        )
        ff, vf = _assemble_forces_and_virial(ev, of["edge_grad"], dst_idx, src_idx, 80)
        fu, vu = _assemble_forces_and_virial(ev, ou["edge_grad"], dst_idx, src_idx, 80)
        np.testing.assert_allclose(
            float(np.asarray(of["energy"]).reshape(-1)[0]), e_ref, rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(ff, fu, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(ff, f_ref, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(vf, vu, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(vf, vir_ref, rtol=1e-4, atol=1e-4)
    finally:
        direct_f.close()
        direct_u.close()

    # 2. Full MLIP CUDA CSR bridge export (kCsrFused=1 -> d_x4, d_row_ptr, d_col_idx, d_f_f32, d_virial6).
    nvcc_bin = _find_nvcc() or "nvcc"
    nvcc_ver = _probe_nvcc_version(nvcc_bin)
    export_arch = (
        "sm_90" if (cuda_arch == "sm_120" and nvcc_ver < (12, 8)) else cuda_arch
    )
    art_f = compile_mlip_cuda_bundle(
        traced,
        spec,
        tmp_path / "mlip_fused",
        model_id="aniso_fused",
        nvcc=nvcc_bin,
        cuda_archs=(export_arch,),
        include_ptx=True,
        enable_csr_edge_fusion=True,
    )
    art_u = compile_mlip_cuda_bundle(
        traced,
        spec,
        tmp_path / "mlip_unfused",
        model_id="aniso_unfused",
        nvcc=nvcc_bin,
        cuda_archs=(export_arch,),
        include_ptx=True,
        enable_csr_edge_fusion=False,
    )
    assert art_f.manifest["compiler_plan"]["edge_gemm_csr_fused"] is True
    assert art_f.manifest["compiler_plan"]["csr_edge_fused"] is True
    assert art_f.manifest["compiler_plan"]["cublas_gemm_count"] == 0

    # Build a 3D atomic cluster + 2 isolated atoms (empty CSR rows!).
    rng_pos = np.random.default_rng(101)
    pos_cluster = rng_pos.uniform(0.0, 6.5, size=(30, 3))
    pos_isolated = np.array([[50.0, 50.0, 50.0], [80.0, 80.0, 80.0]])
    pos = np.ascontiguousarray(np.vstack([pos_cluster, pos_isolated]), dtype=np.float64)

    def _run_mlip_so(art: MlipCudaArtifact) -> tuple[float, np.ndarray, np.ndarray]:
        lib = ctypes.CDLL(str(art.so_path))
        lib.gqc_mlip_cuda_create.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.gqc_mlip_cuda_create.restype = ctypes.c_int32
        lib.gqc_mlip_cuda_destroy.argtypes = [ctypes.c_void_p]
        lib.gqc_mlip_cuda_last_error.argtypes = [ctypes.c_void_p]
        lib.gqc_mlip_cuda_last_error.restype = ctypes.c_char_p
        lib.gqc_mlip_cuda_eval_host.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_HostView),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.gqc_mlip_cuda_eval_host.restype = ctypes.c_int32

        handle = ctypes.c_void_p()
        rc_c = lib.gqc_mlip_cuda_create(
            str(art.weights_path).encode(), ctypes.byref(handle)
        )
        assert rc_c == 0
        try:
            n = len(pos)
            nbr_arrays = []
            numneigh = np.zeros(n, dtype=np.int32)
            for i in range(n):
                row = [
                    j
                    for j in range(n)
                    if j != i and float(np.linalg.norm(pos[j] - pos[i])) < rcut
                ]
                numneigh[i] = len(row)
                nbr_arrays.append(np.ascontiguousarray(row, dtype=np.int32))
            firstneigh = (ctypes.POINTER(ctypes.c_int32) * n)(
                *[a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) for a in nbr_arrays]
            )
            ilist = np.arange(n, dtype=np.int32)
            types = np.zeros(n, dtype=np.int32)
            owner = np.arange(n, dtype=np.int32)
            f_out = np.zeros((n, 3), dtype=np.float64)
            etot = ctypes.c_double(0.0)
            vir6 = np.zeros(6, dtype=np.float64)

            view = _HostView()
            view.nlocal = n
            view.nall = n
            view.inum = n
            view.ilist = ilist.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            view.numneigh = numneigh.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            view.firstneigh = firstneigh
            view.x = pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            view.type = types.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            view.ghost_owner = owner.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            view.coord_to_angstrom = 1.0
            view.energy_from_ev = 1.0
            view.force_from_ev_ang = 1.0
            view.virial_from_ev = 1.0
            view.compute_energy = 1
            view.compute_virial = 1
            view.newton_pair = 1

            rc = lib.gqc_mlip_cuda_eval_host(
                handle,
                ctypes.byref(view),
                f_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                None,
                ctypes.byref(etot),
                vir6.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            assert rc == 0, lib.gqc_mlip_cuda_last_error(handle).decode()
            return float(etot.value), f_out, vir6
        finally:
            lib.gqc_mlip_cuda_destroy(handle)

    e_mf, f_mf, v6_mf = _run_mlip_so(art_f)
    e_mu, f_mu, v6_mu = _run_mlip_so(art_u)

    # Also cross-check against NumPy reference on the exact same neighbor list!
    dst_l, src_l, ev_l = [], [], []
    for i in range(len(pos)):
        for j in range(len(pos)):
            if i != j:
                dvec = pos[j] - pos[i]
                if float(np.linalg.norm(dvec)) < rcut:
                    dst_l.append(i)
                    src_l.append(j)
                    ev_l.append(dvec)
    e_ref, _, f_ref, vir3_ref = _numpy_ref_anisotropic_2layer(
        np.asarray(ev_l, dtype=np.float32),
        np.asarray(dst_l, dtype=np.int64),
        np.asarray(src_l, dtype=np.int64),
        len(pos),
        params,
        rcut=rcut,
    )
    # Symmetric 6-component Voigt virial [xx, yy, zz, xy, xz, yz].
    v6_ref = np.array(
        [
            vir3_ref[0, 0],
            vir3_ref[1, 1],
            vir3_ref[2, 2],
            0.5 * (vir3_ref[0, 1] + vir3_ref[1, 0]),
            0.5 * (vir3_ref[0, 2] + vir3_ref[2, 0]),
            0.5 * (vir3_ref[1, 2] + vir3_ref[2, 1]),
        ]
    )

    np.testing.assert_allclose(e_mf, e_mu, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(e_mf, e_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(f_mf, f_mu, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(f_mf, f_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(v6_mf, v6_mu, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(v6_mf, v6_ref, rtol=1e-4, atol=1e-4)
    # Isolated atoms (empty rows) must have exact zero forces!
    np.testing.assert_allclose(f_mf[-2:], 0.0, atol=0.0)


@pytest.mark.gpu
def test_gpu_cuda_graph_steady_state_latency_and_workspace_telemetry(
    tmp_path: Path,
) -> None:
    """Measure peak workspace, traffic estimate, GEMM counts, and CUDA Graph latency (fused vs unfused)."""
    dev = _detect_cuda_device()
    if dev is None:
        pytest.skip("CUDA GPU or nvcc unavailable")
    assert dev is not None
    cuda_arch, _, _ = dev

    cudart = ctypes.CDLL("libcudart.so")
    n_atoms = 2048
    avg_deg = 32
    n_edges = n_atoms * avg_deg
    rng = np.random.default_rng(2026)
    dst_idx = np.repeat(np.arange(n_atoms, dtype=np.int64), avg_deg)
    ev = (rng.normal(size=(n_edges, 3)) * 0.8).astype(np.float32)
    feeds = {"edge_vec": ev, "dst_idx": dst_idx}
    syms = {"N": n_atoms, "E": n_edges}

    tr_aniso, _, _ = _build_realistic_anisotropic_2layer(seed=21)
    bench_cases = [
        ("issue78_w16", _build_issue78_reproducer(16, seed=16)[0]),
        ("issue78_w32", _build_issue78_reproducer(32, seed=32)[0]),
        ("aniso_2layer_4_24_16", tr_aniso),
    ]
    for label, traced in bench_cases:
        fused = compile_and_load(
            traced.program,
            backend="cuda",
            dynamic_axes=traced.dynamic_axes,
            symbol_order=traced.symbol_order,
            weight_feeds=traced.weight_feeds,
            index_target_symbols=traced.index_target_symbols,
            target=cuda_arch,
            enable_csr_edge_fusion=True,
            prefix=f"bench_f_{label}_",
            cache_dir=tmp_path / f"bench_f_{label}",
        )
        unfused = compile_and_load(
            traced.program,
            backend="cuda",
            dynamic_axes=traced.dynamic_axes,
            symbol_order=traced.symbol_order,
            weight_feeds=traced.weight_feeds,
            index_target_symbols=traced.index_target_symbols,
            target=cuda_arch,
            enable_csr_edge_fusion=False,
            prefix=f"bench_u_{label}_",
            cache_dir=tmp_path / f"bench_u_{label}",
        )
        try:
            # Warmup (triggers CUDA Graph capture + first replay).
            out_f = fused.run(feeds, sym_extents=syms)
            out_u = unfused.run(feeds, sym_extents=syms)
            np.testing.assert_allclose(
                out_f["energy"], out_u["energy"], rtol=1e-4, atol=1e-2
            )
            np.testing.assert_allclose(
                out_f["edge_grad"], out_u["edge_grad"], rtol=1e-4, atol=1e-3
            )
            for _ in range(5):
                fused.run(feeds, sym_extents=syms)
                unfused.run(feeds, sym_extents=syms)
            cudart.cudaDeviceSynchronize()

            n_iters = 25
            t_fused: list[float] = []
            for _ in range(n_iters):
                t0 = time.perf_counter()
                fused.run(feeds, sym_extents=syms)
                cudart.cudaDeviceSynchronize()
                t_fused.append((time.perf_counter() - t0) * 1e3)

            t_unfused: list[float] = []
            for _ in range(n_iters):
                t0 = time.perf_counter()
                unfused.run(feeds, sym_extents=syms)
                cudart.cudaDeviceSynchronize()
                t_unfused.append((time.perf_counter() - t0) * 1e3)

            ws_f = estimate_dynamic_cuda_workspace(
                fused.manifest, syms
            ).required_workspace_bytes
            ws_u = estimate_dynamic_cuda_workspace(
                unfused.manifest, syms
            ).required_workspace_bytes
            med_f = statistics.median(t_fused)
            med_u = statistics.median(t_unfused)
            print(
                f"[BENCH {label} N={n_atoms} E={n_edges}] "
                f"ws_fused={ws_f / 1024:.1f}KB vs ws_unfused={ws_u / 1024:.1f}KB "
                f"({ws_u / max(1, ws_f):.1f}x smaller), "
                f"saved_B/edge={fused.manifest['edge_demat_saved_bytes_per_edge']}, "
                f"cublas_gemms={fused.manifest['cublas_gemm_count']} vs {unfused.manifest['cublas_gemm_count']}, "
                f"median_ms={med_f:.3f} vs {med_u:.3f} ({med_u / max(1e-6, med_f):.2f}x)"
            )
            assert ws_f < ws_u
            assert fused.manifest["cublas_gemm_count"] == 0
        finally:
            fused.close()
            unfused.close()
