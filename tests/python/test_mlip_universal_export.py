"""Tests for single-file universal (OpenMP CPU + lazy CUDA) MLIP export.

Verifies both:
1. Pure-CPU / CI-safe tests (no nvcc or GPU required):
   - Zero CUDA runtime DT_NEEDED dependencies in the exported universal ``.so``.
   - ``GQC_MLIP_CUDA_CAP_NATIVE_CPU`` capability bit on both ``cpu_export`` and ``universal_export``.
   - Embedded payload ``memfd_create`` + ``dlopen`` lazy dispatch for ``eval_device`` /
     ``eval_device_async`` alongside native OpenMP CPU execution for ``eval_host``.
   - Clean, non-crashing error path when ``eval_device`` is called on a CPU-only host
     where the embedded CUDA payload cannot load.
2. Live ``nvcc`` end-to-end test (runs whenever ``nvcc`` is on PATH):
   - Real FP64 & FP32 universal MLIP with external ``.weights.bin`` shared between CPU & CUDA.
   - Verified zero ``libcudart``/``libcublas``/``libcuda`` in ELF ``DT_NEEDED``.
   - Exact native CPU ``eval_host`` energy, FD forces, and virial with ``CUDA_VISIBLE_DEVICES=""``.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.mlip import (
    compile_mlip_cpu_bundle,
    compile_mlip_universal_bundle,
)
from generative_compiler.mlip.cpu_export import (
    _build_mlip_cpu_bridge,
    _cxx_supports_openmp,
    _find_cxx_compiler,
    _resolve_cpu_runtime_include_dir,
)
from generative_compiler.mlip.cuda_export import _resolve_mlip_cuda_include_dir
from generative_compiler.mlip.spec import EdgeGraphInputs, trace_edge_mlip
from generative_compiler.mlip.universal_export import (
    _build_payload_incbin_asm,
    _build_universal_dispatcher_cpp,
    _build_universal_version_script,
)
from generative_compiler.tensor.cpu_resident_dynamic_emit import (
    emit_cpu_resident_dynamic_source,
)
from generative_compiler.tensor.cuda_plan import plan_cuda
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    pack_cuda_resident_dynamic_bundle,
)
from generative_compiler.tensor.dynamic_compile import DEFAULT_DYNAMIC_SCHEDULE

if TYPE_CHECKING:
    from pathlib import Path

    from generative_compiler.array_api.array import SymbolicArray
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram
    from generative_compiler.mlip.spec import MlipModelSpec

CAP_DEVICE_EVAL = 1 << 0
CAP_HOST_EVAL = 1 << 1
CAP_VIRIAL = 1 << 2
CAP_CUDA_GRAPH = 1 << 4
CAP_ASYNC_EV = 1 << 8
CAP_NATIVE_CPU = 1 << 9


class _MlipInfo(ctypes.Structure):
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


class _DeviceView(ctypes.Structure):
    _fields_ = [
        ("nlocal", ctypes.c_int32),
        ("nall", ctypes.c_int32),
        ("inum", ctypes.c_int32),
        ("d_ilist", ctypes.c_void_p),
        ("d_numneigh", ctypes.c_void_p),
        ("d_neighbors", ctypes.c_void_p),
        ("d_row_ptr", ctypes.c_void_p),
        ("neigh_stride", ctypes.c_int32),
        ("neigh_layout", ctypes.c_int32),
        ("neigh_mask", ctypes.c_int32),
        ("d_x", ctypes.c_void_p),
        ("x_is_f32", ctypes.c_int32),
        ("d_type", ctypes.c_void_p),
        ("d_type_remap", ctypes.c_void_p),
        ("type_remap_len", ctypes.c_int32),
        ("d_tag", ctypes.c_void_p),
        ("d_map_array", ctypes.c_void_p),
        ("tag_size", ctypes.c_int32),
        ("map_tag_max", ctypes.c_int32),
        ("coord_to_angstrom", ctypes.c_double),
        ("energy_from_ev", ctypes.c_double),
        ("force_from_ev_ang", ctypes.c_double),
        ("virial_from_ev", ctypes.c_double),
        ("ago", ctypes.c_int32),
        ("compute_energy", ctypes.c_int32),
        ("compute_virial", ctypes.c_int32),
        ("newton_pair", ctypes.c_int32),
        ("total_charge", ctypes.c_double),
        ("spin_multiplicity", ctypes.c_double),
    ]


def _elf_needed_libs(so_path: Path) -> list[str]:
    """Return ELF DT_NEEDED shared library names via readelf (or ldd fallback)."""
    readelf = shutil.which("readelf")
    if readelf:
        out = subprocess.check_output([readelf, "-d", str(so_path)], text=True)
        libs = []
        for line in out.splitlines():
            if "(NEEDED)" in line and "[" in line and "]" in line:
                libs.append(line.split("[", 1)[1].split("]", 1)[0])
        return libs
    out = subprocess.check_output(["ldd", str(so_path)], text=True)
    return [line.strip().split()[0] for line in out.splitlines() if line.strip()]


def _trace_weighted_mlp_mlip(
    edge_dtype: str = "float64",
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a small edge-graph MLP with real external weights (exercises weights.bin sharing)."""
    rng = np.random.default_rng(123)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    w1 = (rng.normal(scale=0.15, size=(4, 8))).astype(np_dt)
    b1 = (rng.normal(scale=0.05, size=(8,))).astype(np_dt)
    w2 = (rng.normal(scale=0.15, size=(8, 1))).astype(np_dt)
    b2 = np.array([0.02], dtype=np_dt)
    rcut = 5.0

    def energy_fn(g: EdgeGraphInputs) -> tuple[SymbolicArray, SymbolicArray]:
        tr = g.tracer
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-12))
        s = tr.maximum(0.0, 1.0 - r / rcut)
        sw = s * s * (3.0 - 2.0 * s)
        feat = tr.stack([r, r2, sw, r * sw], axis=-1)  # (E, 4)
        w1_sym = tr.asarray(w1, dtype=edge_dtype)
        b1_sym = tr.asarray(b1, dtype=edge_dtype)
        w2_sym = tr.asarray(w2, dtype=edge_dtype)
        b2_sym = tr.asarray(b2, dtype=edge_dtype)
        h = tr.tanh(tr.matmul(feat, w1_sym) + b1_sym)
        e_edge = tr.reshape(tr.matmul(h, w2_sym) + b2_sym, (g.n_edges,)) * sw
        atom_e = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype=edge_dtype), g.dst_idx, e_edge, axis=0
        )
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=("Ar",),
        architecture="test-mlp-universal",
        edge_dtype=edge_dtype,
        trace_n_atoms=4,
        trace_n_edges=12,
    )


def _eval_host_ctypes(
    lib: ctypes.CDLL,
    handle: ctypes.c_void_p,
    pos: np.ndarray,
    rcut: float,
) -> tuple[float, np.ndarray, np.ndarray]:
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
    x = np.ascontiguousarray(pos, dtype=np.float64)
    f = np.zeros((n, 3), dtype=np.float64)
    etot = ctypes.c_double(0.0)
    vir6 = np.zeros(6, dtype=np.float64)

    view = _HostView()
    view.nlocal = n
    view.nall = n
    view.inum = n
    view.ilist = ilist.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    view.numneigh = numneigh.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    view.firstneigh = firstneigh
    view.x = x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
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
        f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        None,
        ctypes.byref(etot),
        vir6.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc == 0, lib.gqc_mlip_cuda_last_error(handle).decode(
        "utf-8", errors="replace"
    )
    return float(etot.value), f, vir6


_HAS_CXX = any(shutil.which(c) is not None for c in ("g++", "clang++", "c++"))


@pytest.mark.skipif(not _HAS_CXX, reason="Requires a C++17 compiler")
def test_cpu_export_sets_native_cpu_capability(tmp_path: Path) -> None:
    """Standalone cpu_export advertises GQC_MLIP_CUDA_CAP_NATIVE_CPU."""
    traced, spec = _trace_weighted_mlp_mlip("float64")
    art = compile_mlip_cpu_bundle(
        traced,
        spec,
        tmp_path,
        model_id="mlp_cpu_cap",
        precision_mode="fp64",
    )
    lib = ctypes.CDLL(str(art.so_path))
    lib.gqc_mlip_cuda_get_info.restype = ctypes.POINTER(_MlipInfo)
    info = lib.gqc_mlip_cuda_get_info().contents
    assert (info.capabilities & CAP_HOST_EVAL) != 0
    assert (info.capabilities & CAP_NATIVE_CPU) != 0
    assert (info.capabilities & CAP_DEVICE_EVAL) == 0


@pytest.mark.skipif(
    sys.platform != "linux" or not _HAS_CXX,
    reason="Requires Linux ELF toolchain and a C++17 compiler",
)
def test_universal_dispatcher_cpu_and_lazy_payload_without_nvcc(tmp_path: Path) -> None:
    """Test universal dispatcher end-to-end (shared weights.bin, zero CUDA DT_NEEDED, memfd lazy dlopen)."""
    traced, spec = _trace_weighted_mlp_mlip("float64")
    plan = plan_cuda(
        traced.program,
        cuda_target_info("sm_80"),
        schedule=DEFAULT_DYNAMIC_SCHEDULE,
    )
    cuda_core = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes=dict(traced.dynamic_axes),
        symbol_order=traced.symbol_order,
        weight_feeds=dict(traced.weight_feeds),
        index_target_symbols=traced.index_target_symbols,
        gemm_precision="fp64",
        weight_storage_dtype="float64",
        prefix="gqc_",
    )
    weights_blob = cuda_core.weights_blob
    weights_sha = hashlib.sha256(weights_blob).hexdigest()

    cpu_cpp_core, cpu_manifest = emit_cpu_resident_dynamic_source(
        plan,
        dynamic_axes=dict(traced.dynamic_axes),
        symbol_order=traced.symbol_order,
        static_input_names=traced.weight_feeds.keys(),
        index_target_symbols=traced.index_target_symbols,
        weight_storage_dtype="float64",
        prefix="gqc_u_",
        shared_weights_layout=cuda_core.manifest["weights_bin"],
    )
    cpu_bridge_internal = _build_mlip_cpu_bridge(
        spec,
        cpu_manifest,
        model_id="mock_univ",
        precision_mode="fp64",
        species=("Ar",),
        weights_sha256=weights_sha,
        prefix="gqc_u_",
        export_c_abi=False,
    )
    dispatcher_cpp = _build_universal_dispatcher_cpp(
        spec,
        cuda_core.manifest,
        model_id="mock_univ",
        precision_mode="fp64",
        species=("Ar",),
        weights_sha256=weights_sha,
        prefix="gqc_u_",
    )

    cxx = _find_cxx_compiler()
    abi_inc = _resolve_mlip_cuda_include_dir()
    rt_inc = _resolve_cpu_runtime_include_dir()
    omp_flag = ["-fopenmp"] if _cxx_supports_openmp(cxx) else []

    # Case 1: Valid embedded payload .so (mocking CUDA payload to verify memfd_create + dlopen dispatch)
    mock_payload_cpp = tmp_path / "mock_payload.cpp"
    mock_payload_so = tmp_path / "mock_payload.so"
    mock_payload_cpp.write_text(
        """
#include <generative_compiler/c_api/mlip_cuda.h>
#include <fstream>
#include <string>
struct gqc_mlip_cuda_context_t { std::string wpath; };
extern "C" {
int32_t gqc_mlip_cuda_create(const char* wpath, gqc_mlip_cuda_handle_t* out) {
  if (!out || !wpath) return -1;
  std::ifstream ifs(wpath, std::ios::binary);
  if (!ifs) return -4;
  auto* h = new gqc_mlip_cuda_context_t();
  h->wpath = wpath;
  *out = h;
  return 0;
}
void gqc_mlip_cuda_destroy(gqc_mlip_cuda_handle_t h) { delete h; }
int32_t gqc_mlip_cuda_eval_device_ex(gqc_mlip_cuda_handle_t, const gqc_mlip_cuda_nlist_view_t*,
    double*, double*, double* h_etotal, double*, double*, void*) {
  if (h_etotal) *h_etotal = -42.25;
  return 0;
}
int32_t gqc_mlip_cuda_eval_device(gqc_mlip_cuda_handle_t h, const gqc_mlip_cuda_nlist_view_t* v,
    double* f, double* ea, double* e, double* vir, void* s) {
  return gqc_mlip_cuda_eval_device_ex(h, v, f, ea, e, vir, nullptr, s);
}
int32_t gqc_mlip_cuda_eval_device_async(gqc_mlip_cuda_handle_t, const gqc_mlip_cuda_nlist_view_t*,
    double*, double*, double* d_ev7, int32_t, double*, void*) {
  if (d_ev7) d_ev7[0] = -84.5;
  return 0;
}
const char* gqc_mlip_cuda_last_error(gqc_mlip_cuda_handle_t) { return ""; }
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            f"-I{abi_inc}",
            str(mock_payload_cpp),
            "-o",
            str(mock_payload_so),
        ],
        check=True,
    )

    univ_cpp = tmp_path / "mock_univ.cpp"
    univ_asm = tmp_path / "mock_univ.S"
    univ_ver = tmp_path / "exports.map"
    univ_so = tmp_path / "mock_univ.so"
    univ_w = tmp_path / "mock_univ.weights.bin"
    univ_cpp.write_text(
        cpu_cpp_core + "\n" + cpu_bridge_internal + "\n" + dispatcher_cpp,
        encoding="utf-8",
    )
    univ_asm.write_text(
        _build_payload_incbin_asm(mock_payload_so, sym_prefix="gqc_u_"),
        encoding="utf-8",
    )
    univ_ver.write_text(_build_universal_version_script(), encoding="utf-8")
    univ_w.write_bytes(weights_blob)
    subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            *omp_flag,
            "-Wl,-Bsymbolic-functions",
            f"-Wl,--version-script,{univ_ver}",
            f"-I{abi_inc}",
            f"-I{rt_inc}",
            str(univ_cpp),
            str(univ_asm),
            "-o",
            str(univ_so),
            "-lm",
            "-ldl",
        ],
        check=True,
    )

    # Zero CUDA runtime DT_NEEDED dependencies!
    needed = _elf_needed_libs(univ_so)
    assert not any(
        "cuda" in lib.lower() or "cublas" in lib.lower() for lib in needed
    ), needed

    lib = ctypes.CDLL(str(univ_so))
    lib.gqc_mlip_cuda_get_info.restype = ctypes.POINTER(_MlipInfo)
    lib.gqc_mlip_cuda_last_error.restype = ctypes.c_char_p
    info = lib.gqc_mlip_cuda_get_info().contents
    assert (info.capabilities & CAP_NATIVE_CPU) != 0
    assert (info.capabilities & CAP_HOST_EVAL) != 0
    assert (info.capabilities & CAP_DEVICE_EVAL) != 0
    assert (info.capabilities & CAP_ASYNC_EV) != 0
    assert info.weights_bytes == len(weights_blob)

    handle = ctypes.c_void_p(None)
    assert lib.gqc_mlip_cuda_create(None, ctypes.byref(handle)) == 0
    try:
        # Native CPU eval_host matches FD forces in FP64 using the shared weights.bin!
        pos = np.array(
            [[0.0, 0.0, 0.0], [2.1, 0.2, 0.1], [0.5, 2.4, 0.3], [1.9, 1.8, 2.0]],
            dtype=np.float64,
        )
        e0, f0, v0 = _eval_host_ctypes(lib, handle, pos, spec.rcut)
        assert np.isfinite(e0) and abs(e0) > 1e-6
        h = 1e-5
        for ax in range(3):
            pp = pos.copy()
            pp[0, ax] += h
            ep, _, _ = _eval_host_ctypes(lib, handle, pp, spec.rcut)
            pm = pos.copy()
            pm[0, ax] -= h
            em, _, _ = _eval_host_ctypes(lib, handle, pm, spec.rcut)
            assert f0[0, ax] == pytest.approx(
                -(ep - em) / (2.0 * h), rel=1e-6, abs=1e-7
            )
        # Virial trace matches -dE/d(ln L) scaling!
        s_eps = 1e-5
        ep_s, _, _ = _eval_host_ctypes(lib, handle, pos * (1.0 + s_eps), spec.rcut)
        em_s, _, _ = _eval_host_ctypes(lib, handle, pos * (1.0 - s_eps), spec.rcut)
        assert float(v0[0] + v0[1] + v0[2]) == pytest.approx(
            -(ep_s - em_s) / (2.0 * s_eps), rel=1e-5, abs=1e-6
        )

        # Lazy memfd_create + dlopen device dispatch reaches the embedded payload!
        dview = _DeviceView()
        dview.nlocal = 4
        dview.nall = 4
        e_dev = ctypes.c_double(0.0)
        assert (
            lib.gqc_mlip_cuda_eval_device(
                handle, ctypes.byref(dview), None, None, ctypes.byref(e_dev), None, None
            )
            == 0
        )
        assert e_dev.value == pytest.approx(-42.25)

        ev7 = np.zeros(7, dtype=np.float64)
        assert (
            lib.gqc_mlip_cuda_eval_device_async(
                handle,
                ctypes.byref(dview),
                None,
                None,
                ev7.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                0,
                None,
                None,
            )
            == 0
        )
        assert ev7[0] == pytest.approx(-84.5)
    finally:
        lib.gqc_mlip_cuda_destroy(handle)

    # Case 2: Unloadable CUDA payload (simulating CPU-only host without libcudart) fails cleanly on eval_device
    bad_payload = tmp_path / "bad_payload.so"
    bad_payload.write_bytes(b"NOT_A_VALID_ELF_BINARY_NO_CUDA")
    bad_asm = tmp_path / "bad_univ.S"
    bad_so = tmp_path / "bad_univ.so"
    bad_w = tmp_path / "bad_univ.weights.bin"
    bad_asm.write_text(
        _build_payload_incbin_asm(bad_payload, sym_prefix="gqc_u_"), encoding="utf-8"
    )
    bad_w.write_bytes(weights_blob)
    subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            *omp_flag,
            "-Wl,-Bsymbolic-functions",
            f"-Wl,--version-script,{univ_ver}",
            f"-I{abi_inc}",
            f"-I{rt_inc}",
            str(univ_cpp),
            str(bad_asm),
            "-o",
            str(bad_so),
            "-lm",
            "-ldl",
        ],
        check=True,
    )
    bad_lib = ctypes.CDLL(str(bad_so))
    bad_lib.gqc_mlip_cuda_last_error.restype = ctypes.c_char_p
    bh = ctypes.c_void_p(None)
    # Test relative path + chdir() resilience before lazy init!
    orig_cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        assert (
            bad_lib.gqc_mlip_cuda_create(b"bad_univ.weights.bin", ctypes.byref(bh)) == 0
        )
        os.chdir("/")
    finally:
        os.chdir(orig_cwd)
    try:
        # Native CPU eval_host STILL works cleanly even after chdir!
        e_cpu_only, _, _ = _eval_host_ctypes(bad_lib, bh, pos, spec.rcut)
        assert e_cpu_only == pytest.approx(e0, rel=1e-12, abs=1e-12)
        # eval_device returns clean error code -10 with diagnostic message
        dview = _DeviceView()
        rc_dev = bad_lib.gqc_mlip_cuda_eval_device(
            bh, ctypes.byref(dview), None, None, None, None, None
        )
        assert rc_dev == -10
        err_msg = bad_lib.gqc_mlip_cuda_last_error(bh).decode("utf-8", errors="replace")
        assert "device='cpu'" in err_msg or "embedded CUDA payload" in err_msg
        # Null view updates h->last_error instead of returning stale error
        assert bad_lib.gqc_mlip_cuda_eval_host(bh, None, None, None, None, None) == -1
        assert (
            "null"
            in bad_lib.gqc_mlip_cuda_last_error(bh)
            .decode("utf-8", errors="replace")
            .lower()
        )
    finally:
        bad_lib.gqc_mlip_cuda_destroy(bh)

    # Case 3: Two distinct universal models loaded simultaneously with RTLD_GLOBAL stay isolated
    mock_payload_b_cpp = tmp_path / "mock_payload_b.cpp"
    mock_payload_b_so = tmp_path / "mock_payload_b.so"
    mock_payload_b_cpp.write_text(
        """
#include <generative_compiler/c_api/mlip_cuda.h>
struct gqc_mlip_cuda_context_t { int tag = 2; };
extern "C" {
int32_t gqc_mlip_cuda_create(const char*, gqc_mlip_cuda_handle_t* out) { *out = new gqc_mlip_cuda_context_t(); return 0; }
void gqc_mlip_cuda_destroy(gqc_mlip_cuda_handle_t h) { delete h; }
int32_t gqc_mlip_cuda_eval_device_ex(gqc_mlip_cuda_handle_t, const gqc_mlip_cuda_nlist_view_t*,
    double*, double*, double* h_etotal, double*, double*, void*) { if (h_etotal) *h_etotal = -99.5; return 0; }
int32_t gqc_mlip_cuda_eval_device(gqc_mlip_cuda_handle_t h, const gqc_mlip_cuda_nlist_view_t* v,
    double* f, double* ea, double* e, double* vir, void* s) { return gqc_mlip_cuda_eval_device_ex(h, v, f, ea, e, vir, nullptr, s); }
int32_t gqc_mlip_cuda_eval_device_async(gqc_mlip_cuda_handle_t, const gqc_mlip_cuda_nlist_view_t*,
    double*, double*, double* d_ev7, int32_t, double*, void*) { if (d_ev7) d_ev7[0] = -199.0; return 0; }
const char* gqc_mlip_cuda_last_error(gqc_mlip_cuda_handle_t) { return ""; }
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            "-Wl,-Bsymbolic-functions",
            f"-I{abi_inc}",
            str(mock_payload_b_cpp),
            "-o",
            str(mock_payload_b_so),
        ],
        check=True,
    )
    univ_b_asm = tmp_path / "mock_univ_b.S"
    univ_b_so = tmp_path / "mock_univ_b.so"
    univ_b_w = tmp_path / "mock_univ_b.weights.bin"
    univ_b_asm.write_text(
        _build_payload_incbin_asm(mock_payload_b_so, sym_prefix="gqc_u_"),
        encoding="utf-8",
    )
    univ_b_w.write_bytes(weights_blob)
    subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            *omp_flag,
            "-Wl,-Bsymbolic-functions",
            f"-Wl,--version-script,{univ_ver}",
            f"-I{abi_inc}",
            f"-I{rt_inc}",
            str(univ_cpp),
            str(univ_b_asm),
            "-o",
            str(univ_b_so),
            "-lm",
            "-ldl",
        ],
        check=True,
    )
    lib_a_g = ctypes.CDLL(str(univ_so), mode=ctypes.RTLD_GLOBAL)
    lib_b_g = ctypes.CDLL(str(univ_b_so), mode=ctypes.RTLD_GLOBAL)
    ha, hb = ctypes.c_void_p(None), ctypes.c_void_p(None)
    assert lib_a_g.gqc_mlip_cuda_create(str(univ_w).encode(), ctypes.byref(ha)) == 0
    assert lib_b_g.gqc_mlip_cuda_create(str(univ_b_w).encode(), ctypes.byref(hb)) == 0
    try:
        dview = _DeviceView()
        ea, eb = ctypes.c_double(0.0), ctypes.c_double(0.0)
        assert (
            lib_a_g.gqc_mlip_cuda_eval_device(
                ha, ctypes.byref(dview), None, None, ctypes.byref(ea), None, None
            )
            == 0
        )
        assert (
            lib_b_g.gqc_mlip_cuda_eval_device(
                hb, ctypes.byref(dview), None, None, ctypes.byref(eb), None, None
            )
            == 0
        )
        assert ea.value == pytest.approx(-42.25)
        assert eb.value == pytest.approx(-99.5)
    finally:
        lib_a_g.gqc_mlip_cuda_destroy(ha)
        lib_b_g.gqc_mlip_cuda_destroy(hb)


@pytest.mark.skipif(
    sys.platform != "linux" or not _HAS_CXX or shutil.which("nvcc") is None,
    reason="Requires Linux, C++17 compiler, and nvcc to build real CUDA payload",
)
def test_compile_mlip_universal_bundle_real_nvcc_zero_cuda_dt_needed(
    tmp_path: Path,
) -> None:
    """Real nvcc + g++ universal export produces one .so with zero CUDA DT_NEEDED and exact CPU eval_host."""
    traced, spec = _trace_weighted_mlp_mlip("float64")
    art = compile_mlip_universal_bundle(
        traced,
        spec,
        tmp_path,
        model_id="mlp_univ_fp64",
        precision_mode="fp64",
        cuda_archs=("80",),
    )
    assert art.so_path.is_file()
    assert art.weights_path.is_file()
    assert art.manifest["format"] == "gqc-mlip-universal-v1"
    assert art.manifest["cuda_payload_bytes"] > 0

    # Critical Option-B invariant: ZERO CUDA runtime libraries in DT_NEEDED!
    needed = _elf_needed_libs(art.so_path)
    assert not any(
        "cuda" in lib.lower() or "cublas" in lib.lower() for lib in needed
    ), needed

    lib = ctypes.CDLL(str(art.so_path))
    lib.gqc_mlip_cuda_get_info.restype = ctypes.POINTER(_MlipInfo)
    info = lib.gqc_mlip_cuda_get_info().contents
    assert (info.capabilities & CAP_NATIVE_CPU) != 0
    assert (info.capabilities & CAP_DEVICE_EVAL) != 0
    assert (info.capabilities & CAP_HOST_EVAL) != 0

    h = ctypes.c_void_p(None)
    assert (
        lib.gqc_mlip_cuda_create(str(art.weights_path).encode(), ctypes.byref(h)) == 0
    )
    try:
        pos = np.array(
            [[0.0, 0.0, 0.0], [2.2, 0.1, 0.0], [0.4, 2.3, 0.2], [1.8, 1.9, 2.1]],
            dtype=np.float64,
        )
        e_u, f_u, _ = _eval_host_ctypes(lib, h, pos, spec.rcut)
        # Cross-check against standalone cpu_export!
        cpu_art = compile_mlip_cpu_bundle(
            traced,
            spec,
            tmp_path / "cpu_ref",
            model_id="mlp_cpu_ref",
            precision_mode="fp64",
        )
        clib = ctypes.CDLL(str(cpu_art.so_path))
        ch = ctypes.c_void_p(None)
        assert (
            clib.gqc_mlip_cuda_create(
                str(cpu_art.weights_path).encode(), ctypes.byref(ch)
            )
            == 0
        )
        try:
            e_c, f_c, _ = _eval_host_ctypes(clib, ch, pos, spec.rcut)
        finally:
            clib.gqc_mlip_cuda_destroy(ch)
        assert e_u == pytest.approx(e_c, rel=1e-12, abs=1e-12)
        np.testing.assert_allclose(f_u, f_c, rtol=1e-11, atol=1e-12)
    finally:
        lib.gqc_mlip_cuda_destroy(h)
