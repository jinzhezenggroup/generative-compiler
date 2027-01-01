"""Tests for end-to-end FP64 CUDA emission and standalone OpenMP CPU MLIP export."""

from __future__ import annotations

import ctypes
import shutil
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.mlip.cpu_export import compile_mlip_cpu_bundle
from generative_compiler.mlip.spec import (
    DenseNlistInputs,
    EdgeGraphInputs,
    trace_dense_nlist_mlip,
    trace_edge_mlip,
)
from generative_compiler.tensor.cuda_plan import plan_cuda
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    emit_cuda_resident_dynamic_source,
)
from generative_compiler.tensor.dynamic_compile import (
    DEFAULT_DYNAMIC_SCHEDULE,
    compile_dynamic_program,
)

if TYPE_CHECKING:
    from pathlib import Path

    from generative_compiler.array_api.array import SymbolicArray
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram
    from generative_compiler.mlip.spec import MlipModelSpec

GQC_MLIP_CUDA_CAP_DEVICE_EVAL = 1 << 0
GQC_MLIP_CUDA_CAP_HOST_EVAL = 1 << 1
GQC_MLIP_CUDA_CAP_VIRIAL = 1 << 2
GQC_MLIP_CUDA_CAP_ATOM_ENERGY = 1 << 3
GQC_MLIP_CUDA_CAP_ATOM_VIRIAL = 1 << 7


class _CMlipInfo(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("capabilities", ctypes.c_uint32),
        ("rcut_angstrom", ctypes.c_double),
        ("n_types", ctypes.c_int32),
        ("type_names", ctypes.POINTER(ctypes.c_char_p)),
        ("model_id", ctypes.c_char_p),
        ("architecture", ctypes.c_char_p),
        ("precision_mode", ctypes.c_char_p),
        ("weights_bytes", ctypes.c_uint64),
        ("weights_sha256", ctypes.c_char_p),
    ]


class _CHostView(ctypes.Structure):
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


def _make_edge_mlp_program(
    edge_dtype: str = "float64",
) -> tuple[
    TracedMlipProgram,
    MlipModelSpec,
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float],
]:
    """Small many-body MLP edge potential with GEMMs + scatter_add for FP64 & CPU testing."""
    rng = np.random.default_rng(123)
    dt = np.float64 if edge_dtype == "float64" else np.float32
    w1 = (rng.standard_normal((8, 32)) * 0.2).astype(dt)
    b1 = (rng.standard_normal((32,)) * 0.05).astype(dt)
    w2 = (rng.standard_normal((32, 64)) * 0.15).astype(dt)
    b2 = (rng.standard_normal((64,)) * 0.05).astype(dt)
    w3 = (rng.standard_normal((64, 1)) * 0.15).astype(dt)
    rcut = 4.0

    def energy_fn(g: EdgeGraphInputs) -> tuple[SymbolicArray, SymbolicArray]:
        tr = g.tracer
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(r2 + 1e-12)
        u = tr.maximum(1.0 - r / rcut, 0.0)
        env = u * u * u
        # 8 smooth radial features per edge -> scatter to atoms -> 3-layer MLP (32x64 triggers cuBLAS)
        feats = [env * tr.exp(-0.3 * float(k + 1) * r) for k in range(8)]
        e_feat = tr.stack(feats, axis=-1)  # (E, 8)
        node_feat = tr.scatter_add(
            tr.zeros((g.n_atoms, 8), dtype=edge_dtype), g.dst_idx, e_feat, axis=0
        )  # (N, 8)
        h1 = tr.tanh(
            tr.matmul(node_feat, tr.asarray(w1, dtype=edge_dtype))
            + tr.asarray(b1, dtype=edge_dtype)
        )
        h2 = tr.tanh(
            tr.matmul(h1, tr.asarray(w2, dtype=edge_dtype))
            + tr.asarray(b2, dtype=edge_dtype)
        )
        atom_e = tr.reshape(
            tr.matmul(h2, tr.asarray(w3, dtype=edge_dtype)), (g.n_atoms,)
        )
        return tr.sum(atom_e), atom_e

    traced, spec = trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=("C", "H"),
        architecture="test-edge-mlp",
        edge_dtype=edge_dtype,
        trace_n_atoms=5,
        trace_n_edges=14,
    )
    return traced, spec, (w1, b1, w2, b2, w3, rcut)


def _eval_edge_mlp_numpy(
    coords: np.ndarray,
    weights: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float],
) -> tuple[float, np.ndarray]:
    w1, b1, w2, b2, w3, rcut = weights
    n = coords.shape[0]
    node_feat = np.zeros((n, 8), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dv = coords[j] - coords[i]
            r = float(np.sqrt(np.dot(dv, dv) + 1e-12))
            if float(np.dot(dv, dv)) < rcut * rcut:
                u = max(1.0 - r / rcut, 0.0)
                env = u * u * u
                for k in range(8):
                    node_feat[i, k] += env * np.exp(-0.3 * float(k + 1) * r)
    h1 = np.tanh(node_feat @ w1.astype(np.float64) + b1.astype(np.float64))
    h2 = np.tanh(h1 @ w2.astype(np.float64) + b2.astype(np.float64))
    ae = (h2 @ w3.astype(np.float64)).reshape(n)
    return float(np.sum(ae)), ae


def _eval_host_so(
    so_path: Path,
    coords: np.ndarray,
    types: np.ndarray,
    rcut: float,
    *,
    nlocal: int | None = None,
    ghost_owner: np.ndarray | None = None,
    compute_virial: bool = True,
) -> tuple[_CMlipInfo, float, np.ndarray, np.ndarray, np.ndarray]:
    lib = ctypes.CDLL(str(so_path))
    lib.gqc_mlip_cuda_get_info.restype = ctypes.POINTER(_CMlipInfo)
    lib.gqc_mlip_cuda_create.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.gqc_mlip_cuda_create.restype = ctypes.c_int32
    lib.gqc_mlip_cuda_destroy.argtypes = [ctypes.c_void_p]
    lib.gqc_mlip_cuda_eval_host.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_CHostView),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.gqc_mlip_cuda_eval_host.restype = ctypes.c_int32

    info = lib.gqc_mlip_cuda_get_info().contents
    handle = ctypes.c_void_p()
    rc = lib.gqc_mlip_cuda_create(None, ctypes.byref(handle))
    assert rc == 0, f"create failed with rc={rc}"

    try:
        nall = coords.shape[0]
        nloc = nall if nlocal is None else nlocal
        x_c = np.ascontiguousarray(coords, dtype=np.float64)
        t_c = np.ascontiguousarray(types, dtype=np.int32)
        ilist = np.arange(nloc, dtype=np.int32)
        neigh_lists = []
        numneigh = np.zeros(nloc, dtype=np.int32)
        for i in range(nloc):
            nbrs = [
                j
                for j in range(nall)
                if j != i and float(np.linalg.norm(x_c[j] - x_c[i])) < rcut + 0.5
            ]
            arr = np.array(nbrs, dtype=np.int32)
            neigh_lists.append(arr)
            numneigh[i] = len(arr)
        firstneigh = (ctypes.POINTER(ctypes.c_int32) * nloc)(
            *[arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) for arr in neigh_lists]
        )
        go_c = (
            np.ascontiguousarray(ghost_owner, dtype=np.int32)
            if ghost_owner is not None
            else None
        )

        view = _CHostView()
        view.nlocal = nloc
        view.nall = nall
        view.inum = nloc
        view.ilist = ilist.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        view.numneigh = numneigh.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        view.firstneigh = firstneigh
        view.neigh_mask = 0
        view.x = x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        view.type = t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        view.ghost_owner = (
            go_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            if go_c is not None
            else None
        )
        view.coord_to_angstrom = 1.0
        view.energy_from_ev = 1.0
        view.force_from_ev_ang = 1.0
        view.virial_from_ev = 1.0
        view.compute_energy = 1
        view.compute_virial = 1 if compute_virial else 0
        view.newton_pair = 1
        view.total_charge = 0.0
        view.spin_multiplicity = 1.0

        forces = np.zeros((nall, 3), dtype=np.float64)
        e_atom = np.zeros(nloc, dtype=np.float64)
        etotal = ctypes.c_double(0.0)
        virial6 = np.zeros(6, dtype=np.float64)
        rc_eval = lib.gqc_mlip_cuda_eval_host(
            handle,
            ctypes.byref(view),
            forces.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            e_atom.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(etotal),
            virial6.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert rc_eval == 0, f"eval_host failed with rc={rc_eval}"
        return info, float(etotal.value), e_atom, forces, virial6
    finally:
        lib.gqc_mlip_cuda_destroy(handle)


def test_cuda_dynamic_emit_fp64_accepts_precision_and_emits_cublas_64f() -> None:
    """emit_cuda_resident_dynamic_source must accept gemm_precision='fp64' and emit CUDA_R_64F/CUBLAS_COMPUTE_64F."""
    traced, _, _ = _make_edge_mlp_program(edge_dtype="float64")
    plan = plan_cuda(
        traced.program, cuda_target_info("sm_80"), schedule=DEFAULT_DYNAMIC_SCHEDULE
    )
    src, manifest = emit_cuda_resident_dynamic_source(
        plan,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        static_input_names=traced.weight_feeds.keys(),
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        gemm_precision="fp64",
        weight_storage_dtype="float64",
    )
    assert manifest["gemm_precision"] == "fp64"
    assert manifest["cublas_gemm_count"] >= 1
    assert "CUDA_R_64F" in src
    assert "CUBLAS_COMPUTE_64F" in src

    bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        gemm_precision="fp64",
        weight_storage_dtype="float64",
    )
    assert bundle.manifest["gemm_precision"] == "fp64"
    assert len(bundle.weights_blob) > 0


@pytest.mark.skipif(
    shutil.which("g++") is None and shutil.which("clang++") is None,
    reason="C++17 compiler required",
)
@pytest.mark.parametrize(
    "precision_mode,edge_dtype,atol",
    [("fp64", "float64", 1e-11), ("fp32", "float32", 1e-5)],
)
def test_compile_mlip_cpu_bundle_edge_graph_energy_forces_virial(
    tmp_path: Path, precision_mode: str, edge_dtype: str, atol: float
) -> None:
    """Compile an edge-graph MLIP to a standalone CPU .so and verify E, F (vs FD), virial, and E=0."""
    traced, spec, weights = _make_edge_mlp_program(edge_dtype=edge_dtype)
    rcut = weights[-1]
    art = compile_mlip_cpu_bundle(
        traced,
        spec,
        tmp_path,
        model_id=f"test_edge_{precision_mode}",
        precision_mode=precision_mode,
        weight_storage_dtype=edge_dtype,
    )
    assert art.so_path.is_file()
    assert art.weights_path.is_file()
    assert art.manifest["format"] == "gqc-mlip-cpu-v1"
    assert art.manifest["precision_mode"] == precision_mode

    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.4, 0.2, -0.1],
            [-0.5, 1.6, 0.3],
            [2.2, 1.5, 0.8],
            [0.7, -1.2, 1.7],
        ],
        dtype=np.float64,
    )
    types = np.array([0, 1, 0, 1, 0], dtype=np.int32)
    info, etot, e_atom, forces, vir6 = _eval_host_so(art.so_path, coords, types, rcut)

    assert info.capabilities & GQC_MLIP_CUDA_CAP_HOST_EVAL
    assert info.capabilities & GQC_MLIP_CUDA_CAP_VIRIAL
    assert info.capabilities & GQC_MLIP_CUDA_CAP_ATOM_ENERGY
    assert not (info.capabilities & GQC_MLIP_CUDA_CAP_DEVICE_EVAL)
    assert info.precision_mode.decode() == precision_mode

    e_ref, ae_ref = _eval_edge_mlp_numpy(coords, weights)
    assert abs(etot - e_ref) < atol
    assert np.allclose(e_atom, ae_ref, atol=atol)

    # Central finite-difference forces & virial check in fp64
    if precision_mode == "fp64":
        eps = 1e-6
        fd_forces = np.zeros_like(coords)
        for i in range(coords.shape[0]):
            for c in range(3):
                cp = coords.copy()
                cm = coords.copy()
                cp[i, c] += eps
                cm[i, c] -= eps
                ep, _ = _eval_edge_mlp_numpy(cp, weights)
                em, _ = _eval_edge_mlp_numpy(cm, weights)
                fd_forces[i, c] = -(ep - em) / (2.0 * eps)
        assert np.allclose(forces, fd_forces, atol=1e-8)

        # Isotropic box-strain finite difference: -dE/d(eps) == Tr(virial) = v_xx + v_yy + v_zz
        ep_s, _ = _eval_edge_mlp_numpy(coords * (1.0 + eps), weights)
        em_s, _ = _eval_edge_mlp_numpy(coords * (1.0 - eps), weights)
        tr_vir_fd = -(ep_s - em_s) / (2.0 * eps)
        assert abs(float(vir6[0] + vir6[1] + vir6[2]) - tr_vir_fd) < 1e-7

    # Zero-edge isolated atoms must succeed cleanly without crash or NaN
    far_coords = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float64)
    _, e_far, _, f_far, _ = _eval_host_so(
        art.so_path, far_coords, np.array([0, 1], dtype=np.int32), rcut
    )
    assert np.isfinite(e_far)
    assert np.allclose(f_far, 0.0, atol=1e-12)


@pytest.mark.skipif(
    shutil.which("g++") is None and shutil.which("clang++") is None,
    reason="C++17 compiler required",
)
def test_compile_mlip_cpu_bundle_dense_nlist_fp64(tmp_path: Path) -> None:
    """Compile a dense-nlist MLIP in FP64 to CPU .so and verify energy, forces, and ghost mapping."""
    rcut = 3.5
    sel = (4, 4)

    def dense_energy_fn(g: DenseNlistInputs) -> tuple[SymbolicArray, SymbolicArray]:
        tr = g.tracer
        ext_c = tr.reshape(g.extended_coord, (g.n_all, 3))
        r_i = ext_c[: g.n_atoms, :]  # (N, 3) lowered via prefix_slice(local_idx)
        r_j = tr.take(ext_c, tr.reshape(g.nlist, (g.n_atoms * sum(sel),)), axis=0)
        r_j = tr.reshape(r_j, (g.n_atoms, sum(sel), 3))
        dv = r_j - r_i[:, None, :]
        r2 = tr.sum(dv * dv, axis=-1)
        r = tr.sqrt(r2 + 1e-12)
        u = tr.maximum(1.0 - r / rcut, 0.0)
        mask_2d = tr.reshape(g.nlist_mask, (g.n_atoms, sum(sel)))
        atom_e = tr.sum(tr.where(mask_2d, (u * u * u) * 0.5, 0.0), axis=-1)
        return tr.sum(atom_e), atom_e

    traced, spec = trace_dense_nlist_mlip(
        dense_energy_fn,
        rcut=rcut,
        species=("C", "H"),
        sel=sel,
        mixed_types=False,
        architecture="test-dense-nlist",
        edge_dtype="float64",
        trace_n_atoms=3,
        trace_n_all=5,
    )
    art = compile_mlip_cpu_bundle(
        traced,
        spec,
        tmp_path,
        model_id="test_dense_fp64",
        precision_mode="fp64",
        weight_storage_dtype="float64",
    )

    # 2 local atoms + 1 periodic ghost image of atom 1
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.3, 0.0],
            [-1.8, 0.4, 0.2],
        ],
        dtype=np.float64,
    )
    types = np.array([0, 1, 1], dtype=np.int32)
    ghost_owner = np.array([0, 1, 1], dtype=np.int32)
    _, etot, _, forces, vir6 = _eval_host_so(
        art.so_path, coords, types, rcut, nlocal=2, ghost_owner=ghost_owner
    )
    assert np.isfinite(etot) and etot > 0.0
    # Ghost forces must be folded onto local owners (matching CUDA bridge):
    # forces[2:] remains untouched (0), and sum(forces[:2]) == 0!
    assert np.allclose(forces[2:], 0.0, atol=1e-12)
    assert np.allclose(np.sum(forces[:2], axis=0), 0.0, atol=1e-11)
    assert np.all(np.isfinite(vir6))


@pytest.mark.skipif(
    shutil.which("g++") is None and shutil.which("clang++") is None,
    reason="C++17 compiler required",
)
def test_cpu_mlip_ex_symbols_ghost_folding_and_edge_cases(tmp_path: Path) -> None:
    """Verify _ex C ABI symbols, ghost force folding, atom virials, += accumulation, ilist=None, neigh_mask, and nlocal=0."""
    traced, spec, _ = _make_edge_mlp_program(edge_dtype="float64")
    art = compile_mlip_cpu_bundle(
        traced,
        spec,
        tmp_path,
        model_id="test_edge_ex",
        precision_mode="fp64",
    )
    assert art.manifest["weights_bytes"] > 0

    lib = ctypes.CDLL(str(art.so_path))
    lib.gqc_mlip_cuda_get_info.restype = ctypes.POINTER(_CMlipInfo)
    lib.gqc_mlip_cuda_create.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.gqc_mlip_cuda_create.restype = ctypes.c_int32
    lib.gqc_mlip_cuda_destroy.argtypes = [ctypes.c_void_p]
    lib.gqc_mlip_cuda_eval_device_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.gqc_mlip_cuda_eval_device_ex.restype = ctypes.c_int32
    lib.gqc_mlip_cuda_eval_host_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_CHostView),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.gqc_mlip_cuda_eval_host_ex.restype = ctypes.c_int32

    info = lib.gqc_mlip_cuda_get_info().contents
    assert info.capabilities & GQC_MLIP_CUDA_CAP_ATOM_VIRIAL

    handle = ctypes.c_void_p()
    assert lib.gqc_mlip_cuda_create(None, ctypes.byref(handle)) == 0
    try:
        # Device _ex must cleanly return -100 on CPU-only bundle
        assert (
            lib.gqc_mlip_cuda_eval_device_ex(
                handle, None, None, None, None, None, None, None
            )
            == -100
        )

        # 1. nlocal == 0 fast path
        empty_v = _CHostView()
        empty_v.nlocal = 0
        empty_v.nall = 0
        et_zero = ctypes.c_double(99.0)
        vir_zero = np.ones(6, dtype=np.float64)
        assert (
            lib.gqc_mlip_cuda_eval_host_ex(
                handle,
                ctypes.byref(empty_v),
                None,
                None,
                ctypes.byref(et_zero),
                vir_zero.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                None,
            )
            == 0
        )
        assert et_zero.value == 0.0
        assert np.allclose(vir_zero, 0.0)

        # 2. Ghost folding + atom virials + ilist=None + neigh_mask + += accumulation + non-unit scales
        coords = np.array(
            [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [-1.3, 0.5, 0.2]],
            dtype=np.float64,
        )
        types = np.array([0, 1, 1], dtype=np.int32)
        ghost_owner = np.array([0, 1, 1], dtype=np.int32)
        # Encode high bits in neighbor indices and strip via neigh_mask=0x3FFFFFFF
        n0 = np.array([1 | (1 << 30), 2 | (1 << 30)], dtype=np.int32)
        n1 = np.array([0 | (1 << 30)], dtype=np.int32)
        numneigh = np.array([len(n0), len(n1)], dtype=np.int32)
        firstneigh = (ctypes.POINTER(ctypes.c_int32) * 2)(
            n0.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )

        view = _CHostView()
        view.nlocal = 2
        view.nall = 3
        view.inum = 2
        view.ilist = None
        view.numneigh = numneigh.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        view.firstneigh = firstneigh
        view.neigh_mask = 0x3FFFFFFF
        view.x = coords.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        view.type = types.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        view.ghost_owner = ghost_owner.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        view.coord_to_angstrom = 1.0
        view.energy_from_ev = 2.0
        view.force_from_ev_ang = 2.0
        view.virial_from_ev = 2.0
        view.compute_energy = 1
        view.compute_virial = 1
        view.newton_pair = 1

        init_f = np.full((3, 3), 5.0, dtype=np.float64)
        forces = init_f.copy()
        atom_vir = np.zeros((3, 6), dtype=np.float64)
        etot = ctypes.c_double(0.0)
        vir6 = np.zeros(6, dtype=np.float64)
        rc = lib.gqc_mlip_cuda_eval_host_ex(
            handle,
            ctypes.byref(view),
            forces.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            None,
            ctypes.byref(etot),
            vir6.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            atom_vir.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert rc == 0
        # Ghost slot 2 stays untouched at initial value 5.0; local forces sum to 0 after subtracting init_f
        assert np.allclose(forces[2], 5.0, atol=1e-12)
        df = forces[:2] - 5.0
        assert np.allclose(np.sum(df, axis=0), 0.0, atol=1e-11)
        # Sum of folded per-atom virials matches global virial6
        assert np.allclose(atom_vir[2], 0.0, atol=1e-12)
        assert np.allclose(np.sum(atom_vir[:2], axis=0), vir6, atol=1e-11)
    finally:
        lib.gqc_mlip_cuda_destroy(handle)


def test_mixed_fp32_fp64_graph_under_fp16_gemm_precision_does_not_cast_f64_weights() -> (
    None
):
    """Regression test: FP64 GEMMs in a mixed-precision graph must never leak into fp16_weight_map."""
    traced, _, _ = _make_edge_mlp_program(edge_dtype="float64")
    plan = plan_cuda(
        traced.program, cuda_target_info("sm_80"), schedule=DEFAULT_DYNAMIC_SCHEDULE
    )
    src, manifest = emit_cuda_resident_dynamic_source(
        plan,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        static_input_names=traced.weight_feeds.keys(),
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        gemm_precision="fp16",
        weight_storage_dtype="float64",
    )
    assert manifest["fp16_weights_bytes"] == 0
    assert "CUDA_R_64F" in src
    assert "cast_f32_to_f16_vec<<<" not in src
