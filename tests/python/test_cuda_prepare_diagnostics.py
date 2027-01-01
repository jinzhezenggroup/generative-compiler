"""Tests for `cuda_prepare` exact-fit `cudaMalloc(peak)` fallback and rich failure diagnostics."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.mlip._cuda_export_bridge import _build_mlip_cuda_bridge
from generative_compiler.mlip.cuda_export import compile_mlip_cuda_bundle
from generative_compiler.mlip.spec import trace_edge_mlip
from generative_compiler.tensor import (
    compile_and_load,
    compile_dynamic_program,
    estimate_dynamic_cuda_workspace,
)
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    CudaResidentDynamicBundle,
)
from generative_compiler.tensor.ir import add, input_tensor, multiply
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

if TYPE_CHECKING:
    from generative_compiler.array_api.array import SymbolicArray
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram
    from generative_compiler.mlip.spec import EdgeGraphInputs, MlipModelSpec


def _detect_cuda_arch() -> str | None:
    if shutil.which("nvcc") is None or shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        major, minor = out.splitlines()[0].strip().split(".")
        return f"sm_{int(major)}{int(minor)}"
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        return None


def _build_simple_dynamic_program() -> tuple[Program, dict[str, dict[int, str]]]:
    """Minimal dynamic `(E, 256)` FP32 program whose workspace scales cleanly with `E`."""
    e_sp = IndexSpace("e", "batch", 16)
    c_sp = IndexSpace("c", "batch", 256)
    x = input_tensor(
        "x",
        TensorSpec((Index("e", e_sp), Index("c", c_sp)), dtype="float32", role="input"),
    )
    y = multiply(x, x)
    z = add(y, x)
    return Program({"z": z}), {"x": {0: "E"}}


def _build_simple_edge_mlip() -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Minimal non-CSR-fused edge MLIP suitable for testing the MLIP CUDA export bridge."""
    w1 = np.linspace(0.05, 0.25, 3 * 16, dtype=np.float32).reshape(3, 16)
    w2 = np.linspace(-0.1, 0.1, 16, dtype=np.float32).reshape(16, 1)

    def energy_fn(g: EdgeGraphInputs) -> SymbolicArray:
        xp = g.xp
        h = xp.tanh(g.edge_vec @ xp.asarray(w1))
        e_edge = (h @ xp.asarray(w2))[:, 0]
        return xp.sum(e_edge)

    return trace_edge_mlip(
        energy_fn,
        rcut=5.0,
        species=("Ar",),
        architecture="test_edge_mlp",
        trace_n_atoms=6,
        trace_n_edges=12,
        edge_dtype="float32",
    )


def test_cuda_prepare_emits_exact_fit_fallback_and_diagnostic_fields() -> None:
    """Generated `cuda_prepare` preserves pre-mutation safety, adds exact-fit retry, and records diagnostics."""
    prog, dyn_axes = _build_simple_dynamic_program()
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=("E",),
        target="sm_80",
    )
    assert isinstance(bundle, CudaResidentDynamicBundle)
    src = bundle.cuda_source
    prep_start = src.index("cuda_prepare(")
    prep_end = src.index("cuda_slot_ptr(", prep_start)
    prep_body = src[prep_start:prep_end]

    # Exact-fit retry when peak + 12.5% headroom fails cudaMalloc with OOM.
    assert "if (m_err == cudaErrorMemoryAllocation && alloc_bytes > peak)" in prep_body
    assert "(void)cudaGetLastError();" in prep_body
    assert "alloc_bytes = peak;" in prep_body
    assert "? peak : (peak + extra)" in prep_body
    assert "ctx->last_prepare_cuda_err = m_err;" in prep_body
    assert "ctx->last_prepare_peak_bytes = peak;" in prep_body
    assert "ctx->last_prepare_alloc_bytes = alloc_bytes;" in prep_body

    # Pre-budget section remains strictly pre-mutation safe for execution/graph state.
    budget_pos = prep_body.index("if (enforce_budget && peak > max_workspace_bytes)")
    pre_budget = prep_body[:budget_pos]
    for field in (
        "ctx->sym_extents",
        "ctx->dyn_offsets",
        "ctx->dynamic_arena",
        "ctx->dynamic_capacity",
        "ctx->prepared",
    ):
        assert field not in pre_budget


def test_mlip_cuda_bridge_emits_rich_cuda_prepare_diagnostics() -> None:
    """Exported MLIP CUDA bridge formats rc, CUDA error, peak GiB, (N, M, E[, P]), and GPU VRAM."""
    traced, spec = _build_simple_edge_mlip()
    core_bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_80",
        prefix="gqc_",
        enable_csr_edge_fusion=False,
    )
    assert isinstance(core_bundle, CudaResidentDynamicBundle)
    cu_src = _build_mlip_cuda_bridge(
        spec,
        core_bundle.manifest,
        model_id="bridge_diag",
        precision_mode="fp32",
        species=("Ar",),
        prefix="gqc_",
    )
    assert "format_prepare_error(" in cu_src
    assert "cudaMalloc dynamic workspace failed" in cu_src
    assert "cudaGetErrorName(core->last_prepare_cuda_err)" in cu_src
    assert "peak=%.3f GiB" in cu_src
    assert "gpu_mem_free=%.2f/%.2f GiB" in cu_src
    assert '"full", prep_rc' in cu_src
    assert '"compact", prep_rc' in cu_src
    assert '"overflow", prep_rc' in cu_src
    assert 'h->last_error = "cuda_prepare(full) failed";' not in cu_src


def _load_cudart() -> ctypes.CDLL:
    candidates: list[str] = [
        "libcudart.so",
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
    ]
    nvcc = shutil.which("nvcc")
    if nvcc is not None:
        candidates.append(
            str(Path(nvcc).resolve().parents[1] / "lib64" / "libcudart.so")
        )
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            lib.cudaMemGetInfo.argtypes = [
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_size_t),
            ]
            lib.cudaMemGetInfo.restype = ctypes.c_int
            lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
            lib.cudaMalloc.restype = ctypes.c_int
            lib.cudaFree.argtypes = [ctypes.c_void_p]
            lib.cudaFree.restype = ctypes.c_int
            lib.cudaGetLastError.argtypes = []
            lib.cudaGetLastError.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    raise RuntimeError("libcudart.so not found")


def _reserve_vram_down_to(
    cudart: ctypes.CDLL,
    target_free_bytes: int,
    allocs: list[ctypes.c_void_p],
) -> int:
    """Allocate decreasing GPU chunks while re-querying free VRAM until near `target_free_bytes`."""
    free_b = ctypes.c_size_t(0)
    total_b = ctypes.c_size_t(0)
    for step_sz in (1024 * 1024 * 1024, 128 * 1024 * 1024, 16 * 1024 * 1024):
        while True:
            assert (
                cudart.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b)) == 0
            )
            if free_b.value <= target_free_bytes + step_sz:
                break
            ptr = ctypes.c_void_p(0)
            if cudart.cudaMalloc(ctypes.byref(ptr), step_sz) != 0:
                cudart.cudaGetLastError()
                break
            allocs.append(ptr)
    assert cudart.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b)) == 0
    return int(free_b.value)


@pytest.mark.gpu
def test_gpu_cuda_prepare_exact_fit_fallback_and_oom_recovery(tmp_path: Path) -> None:
    """Real GPU test: when peak+12.5% exceeds free VRAM but peak fits, exact-fit fallback succeeds."""
    arch = _detect_cuda_arch()
    if arch is None:
        pytest.skip("CUDA GPU or nvcc unavailable")

    cudart = _load_cudart()
    prog_ir, dyn_axes = _build_simple_dynamic_program()
    bundle = compile_dynamic_program(
        prog_ir,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=("E",),
        target=arch,
        prefix="prep_fb_",
    )
    assert isinstance(bundle, CudaResidentDynamicBundle)
    compiled = compile_and_load(
        prog_ir,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=("E",),
        target=arch,
        prefix="prep_fb_",
        cache_dir=tmp_path / "jit_cache",
    )
    balloon_ptrs: list[ctypes.c_void_p] = []
    try:
        # Choose E so peak workspace is ~512 MiB (headroom adds ~64 MiB -> ~576 MiB).
        e_target = 262_144
        est = estimate_dynamic_cuda_workspace(bundle, {"E": e_target})
        peak = est.required_workspace_bytes
        headroom_alloc = peak + (peak >> 3) + 4096
        assert headroom_alloc > peak >= 128 * 1024 * 1024

        # Warm up context with tiny extent first.
        compiled.prepare({"E": 16})

        # Reserve VRAM cleanly leaving strictly between (peak + 16 MiB) and headroom_alloc
        # so `cudaMalloc(headroom_alloc)` fails with OOM while exact-fit `cudaMalloc(peak)` succeeds.
        target_free = peak + (headroom_alloc - peak) // 2
        free_now = _reserve_vram_down_to(cudart, target_free, balloon_ptrs)
        if not (peak + 8 * 1024 * 1024 <= free_now < headroom_alloc):
            pytest.skip(
                f"Could not bracket free VRAM ({free_now}) between peak+8MiB ({peak + 8 * 1024 * 1024}) "
                f"and headroom ({headroom_alloc})"
            )

        # Must succeed via exact-fit fallback with capacity == peak!
        compiled.prepare({"E": e_target})
        assert compiled.actual_capacity_bytes == peak
        assert compiled.actual_workspace_bytes == peak

        # Verify numerical execution on the exact-fit arena.
        x = np.ones((e_target, 256), dtype=np.float32) * 2.0
        out = compiled.run({"x": x})["z"]
        assert np.allclose(out[:32], 6.0)

        # Now request an extent strictly larger than remaining VRAM -> fails cleanly with OOM
        # without leaving a sticky CUDA error, and recovers on a smaller extent afterwards.
        with pytest.raises(RuntimeError):
            compiled.prepare({"E": e_target * 4})
        assert cudart.cudaGetLastError() == 0

        compiled.prepare({"E": 16})
        x_small = np.ones((16, 256), dtype=np.float32) * 3.0
        assert np.allclose(compiled.run({"x": x_small})["z"], 12.0)
    finally:
        for ptr in balloon_ptrs:
            cudart.cudaFree(ptr)
        compiled.close()


@pytest.mark.gpu
def test_gpu_mlip_bridge_cuda_prepare_oom_message(tmp_path: Path) -> None:
    """Real GPU test: MLIP CUDA bridge reports rc=-3, cudaErrorMemoryAllocation, peak GiB, and VRAM."""
    arch = _detect_cuda_arch()
    if arch is None:
        pytest.skip("CUDA GPU or nvcc unavailable")

    traced, spec = _build_simple_edge_mlip()
    art = compile_mlip_cuda_bundle(
        traced,
        spec,
        tmp_path / "bridge_oom",
        model_id="bridge_oom",
        cuda_archs=(arch.removeprefix("sm_"),),
        enable_csr_edge_fusion=False,
    )
    assert art.so_path.is_file()

    # Load compiled MLIP .so and trigger an intentional cuda_prepare(full) OOM via huge
    # synthetic neighbor count / VRAM reservation, verifying the formatted last_error.
    lib = ctypes.CDLL(str(art.so_path))
    lib.gqc_mlip_cuda_create.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.gqc_mlip_cuda_create.restype = ctypes.c_int32
    lib.gqc_mlip_cuda_destroy.argtypes = [ctypes.c_void_p]
    lib.gqc_mlip_cuda_last_error.argtypes = [ctypes.c_void_p]
    lib.gqc_mlip_cuda_last_error.restype = ctypes.c_char_p

    class _NlistView(ctypes.Structure):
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

    lib.gqc_mlip_cuda_eval_device.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_NlistView),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.gqc_mlip_cuda_eval_device.restype = ctypes.c_int32

    cudart = _load_cudart()
    cudart.cudaMemcpy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    cudart.cudaMemcpy.restype = ctypes.c_int

    handle = ctypes.c_void_p(0)
    w_path = str(art.weights_path).encode("utf-8") if art.weights_path else None
    assert lib.gqc_mlip_cuda_create(w_path, ctypes.byref(handle)) == 0

    allocs: list[ctypes.c_void_p] = []
    try:
        # Build a tiny 2-atom system with 2M duplicate neighbors so `edges=2_000_000`
        # (~hundreds of MiB workspace) and fill VRAM down to ~64 MiB to force OOM in
        # `cuda_prepare(full)`.
        nlocal = 2
        n_edges = 2_000_000
        x_host = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=np.float64)
        t_host = np.array([0, 0], dtype=np.int32)
        ilist_host = np.array([0, 1], dtype=np.int32)
        row_ptr_host = np.array([0, n_edges, n_edges], dtype=np.int32)
        neigh_host = np.ones(n_edges, dtype=np.int32)

        def _upload(arr: np.ndarray) -> ctypes.c_void_p:
            ptr = ctypes.c_void_p(0)
            assert cudart.cudaMalloc(ctypes.byref(ptr), arr.nbytes) == 0
            allocs.append(ptr)
            assert cudart.cudaMemcpy(ptr, arr.ctypes.data, arr.nbytes, 1) == 0
            return ptr

        d_x = _upload(x_host)
        d_t = _upload(t_host)
        d_il = _upload(ilist_host)
        d_rp = _upload(row_ptr_host)
        d_nb = _upload(neigh_host)
        d_f = ctypes.c_void_p(0)
        assert cudart.cudaMalloc(ctypes.byref(d_f), nlocal * 3 * 8) == 0
        allocs.append(d_f)

        # Fill GPU VRAM leaving ~64 MiB free (enough for edge buffers, not enough for dynamic_arena).
        _reserve_vram_down_to(cudart, 64 * 1024 * 1024, allocs)

        nv = _NlistView()
        nv.nlocal = nlocal
        nv.nall = nlocal
        nv.inum = nlocal
        nv.d_ilist = d_il
        nv.d_row_ptr = d_rp
        nv.d_neighbors = d_nb
        nv.neigh_stride = n_edges
        nv.neigh_layout = 2  # GQC_MLIP_NLIST_LAYOUT_CSR
        nv.neigh_mask = 0x3FFFFFFF
        nv.d_x = d_x
        nv.x_is_f32 = 0
        nv.d_type = d_t
        nv.coord_to_angstrom = 1.0
        nv.energy_from_ev = 1.0
        nv.force_from_ev_ang = 1.0
        nv.virial_from_ev = 1.0
        nv.ago = 0
        nv.compute_energy = 1
        nv.compute_virial = 0

        e_out = ctypes.c_double(0.0)
        rc = lib.gqc_mlip_cuda_eval_device(
            handle, ctypes.byref(nv), d_f, None, ctypes.byref(e_out), None, None
        )
        assert rc == -5
        err = lib.gqc_mlip_cuda_last_error(handle).decode("utf-8", errors="replace")
        assert "cuda_prepare(full) failed" in err
        assert "rc=-3: cudaMalloc dynamic workspace failed" in err
        assert "cudaErrorMemoryAllocation" in err
        assert "peak=" in err and "GiB" in err
        assert "nlocal=2, nall=2, edges=2000000" in err
        assert "gpu_mem_free=" in err
        assert cudart.cudaGetLastError() == 0
    finally:
        for ptr in allocs:
            cudart.cudaFree(ptr)
        lib.gqc_mlip_cuda_destroy(handle)
