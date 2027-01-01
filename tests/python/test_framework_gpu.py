"""L4 Real-GPU End-to-End Verification Suite (``@pytest.mark.gpu``).

Skipped cleanly on CPU-only CI runners; run on Slurm RTX 5090 via::

    srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 \\
      --time=00:05:00 bash -lc 'pytest -q -m gpu tests/python/test_framework_gpu.py'
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from framework import assert_allclose_typed, make_generic_input
from generative_compiler.array_api import namespace as xp
from generative_compiler.common.cuda_adapter import CudaCompilerAdapter
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.tensor import Program, execute, optimize
from generative_compiler.tensor.cuda_execute import PreparedCuda, compile_cuda
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.cuda_resident import PreparedResident, compile_resident
from generative_compiler.tensor.native_jit import _find_nvcc, compile_and_load


def _resolve_nvcc() -> str | None:
    """Locate ``nvcc`` via ``GENERATIVEQC_NVCC``, ``NVCC``, ``PATH``, or ``/usr/local/cuda*``."""
    for env_var in ("GENERATIVEQC_NVCC", "NVCC"):
        val = os.environ.get(env_var)
        if val and Path(val).is_file():
            return val
    return _find_nvcc()


def _detect_cuda_target() -> str | None:
    """Return assigned GPU compute capability (e.g. ``sm_120``) or ``None`` if unavailable.

    Respects ``CUDA_VISIBLE_DEVICES`` and requires either an explicit Slurm GPU
    allocation (``SLURM_JOB_GPUS`` / ``SLURM_STEP_GPUS`` / ``GPU_DEVICE_ORDINAL``)
    or ``GENERATIVEQC_TENSOR_CUDA_TEST=1`` so CPU-only CI runners and unallocated
    login nodes always skip cleanly.
    """
    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_vis is not None and cuda_vis.strip() in ("", "-1", "NoDevFiles"):
        return None
    has_gpu_alloc = os.environ.get("GENERATIVEQC_TENSOR_CUDA_TEST") == "1" or any(
        bool(os.environ.get(var, "").strip())
        for var in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "GPU_DEVICE_ORDINAL")
    )
    if not has_gpu_alloc:
        return None
    if _resolve_nvcc() is None or shutil.which("nvidia-smi") is None:
        return None
    import subprocess

    cmd = ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
    if cuda_vis:
        first_dev = cuda_vis.split(",")[0].strip()
        if first_dev:
            cmd.extend(["-i", first_dev])
    try:
        out = subprocess.check_output(cmd, text=True, timeout=5).strip()
        if not out:
            return None
        parts = out.splitlines()[0].strip().split(".")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            return None
        major, minor = parts
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        return None
    return f"sm_{major}{minor}"


@pytest.mark.gpu
def test_gpu_native_cuda_resident_and_dynamic_jit_parity(tmp_path: Path) -> None:
    """Verify PreparedCuda, PreparedResident, and dynamic CUDA JIT on real GPU."""
    target = _detect_cuda_target()
    if target is None:
        pytest.skip("Real CUDA GPU / nvcc unavailable on this host")
    assert target is not None
    nvcc = _resolve_nvcc()
    assert nvcc is not None

    rng = np.random.default_rng(909)
    x = make_generic_input("x", (6, 64), dtype="float64", differentiable=True)
    y = make_generic_input("y", (6, 64), dtype="float64", differentiable=True)
    shared = xp.tanh(x + y)
    r1 = xp.sum(shared * x, axis=1)
    r2 = xp.sum(shared * y, axis=1)
    prog = optimize(Program({"r1": r1.node, "r2": r2.node}))
    feeds = {"x": rng.normal(size=(6, 64)), "y": rng.normal(size=(6, 64))}
    ref = execute(prog, feeds).outputs

    sched = TensorSchedule(threads=128, fuse=True, stream_reductions=True)
    target_info = cuda_target_info(target)
    plan = plan_cuda(prog, target_info, schedule=sched)
    compiler = CudaCompilerAdapter(Path(nvcc), target_info)

    art_nat = compile_cuda(plan, compiler, tmp_path / "nat_cu")
    with PreparedCuda(plan, art_nat) as native_cu:
        got_nat = native_cu.execute(feeds).outputs
        for k in ("r1", "r2"):
            assert_allclose_typed(got_nat[k], ref[k], rtol=1e-11, atol=1e-11)

    feeds2 = {"x": rng.normal(size=(6, 64)), "y": rng.normal(size=(6, 64))}
    ref2 = execute(prog, feeds2).outputs
    with PreparedCuda(plan, art_nat, execution_mode="cuda-graph") as graph_cu:
        got_g1 = graph_cu.execute(feeds).outputs
        got_g2 = graph_cu.execute(feeds2).outputs
        for k in ("r1", "r2"):
            assert_allclose_typed(got_g1[k], ref[k], rtol=1e-11, atol=1e-11)
            assert_allclose_typed(got_g2[k], ref2[k], rtol=1e-11, atol=1e-11)

    art_res = compile_resident(plan, compiler, tmp_path / "res_cu")
    with PreparedResident(plan, art_res) as res_cu:
        res_cu.upload(feeds)
        leases, metrics = res_cu.run()
        assert metrics["precision"] == plan.precision
        for k in ("r1", "r2"):
            assert_allclose_typed(
                res_cu.download(leases[k]), ref[k], rtol=1e-11, atol=1e-11
            )

    # Dynamic (N, E) CUDA JIT parity across distinct runtime shapes
    tr = ArrayApiTracer()
    pos = tr.register_input("pos", (7, 3), dtype="float64", differentiable=True)
    ei = tr.register_input("edge_index", (2, 11), dtype="int64")
    with tr.activate():
        rij = tr.take(pos, ei[1], axis=0) - tr.take(pos, ei[0], axis=0)
        e_edge = tr.sum(rij * rij, axis=-1)
        e_node = tr.scatter_add(tr.zeros((7,), dtype="float64"), ei[1], e_edge, axis=0)
        energy = tr.sum(e_node)
    prog_dyn = optimize(Program({"energy": energy.node, "e_node": e_node.node}))
    runner = compile_and_load(
        prog_dyn,
        backend="cuda",
        target=target,
        dynamic_axes={"pos": {0: "N"}, "edge_index": {1: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"edge_index": "N"},
        cache_dir=str(tmp_path / "dyn_cu"),
    )
    for n_rt, e_rt in ((5, 9), (10, 19)):
        p_v = rng.normal(size=(n_rt, 3))
        ei_v = rng.integers(0, n_rt, size=(2, e_rt), dtype=np.int64)
        got_d = runner.run({"pos": p_v, "edge_index": ei_v})
        rij_r = p_v[ei_v[1]] - p_v[ei_v[0]]
        en_r = np.zeros((n_rt,), dtype=np.float64)
        np.add.at(en_r, ei_v[1], np.sum(rij_r * rij_r, axis=-1))
        assert_allclose_typed(got_d["e_node"], en_r, rtol=1e-12, atol=1e-12)
        assert_allclose_typed(got_d["energy"], np.sum(en_r), rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
def test_gpu_shared_streamed_general_transpose_and_bilinear_scatter_parity(
    tmp_path: Path,
) -> None:
    """Verify _shared_streamed_kernel, _general_transpose_kernel, and fused BSS CUDA JIT on real GPU."""
    target = _detect_cuda_target()
    if target is None:
        pytest.skip("Real CUDA GPU / nvcc unavailable on this host")
    assert target is not None
    nvcc = _resolve_nvcc()
    assert nvcc is not None

    from framework import build_bilinear_spline_scatter_program
    from generative_compiler.tensor import (
        Index,
        IndexSpace,
        TensorSpec,
        input_tensor,
        multiply,
        reduce_sum,
        transpose,
    )

    rng = np.random.default_rng(910)
    target_info = cuda_target_info(target)
    compiler = CudaCompilerAdapter(Path(nvcc), target_info)

    # 1. Shared streamed reduction kernel + general transpose (tile=16 and tile=32)
    sp4 = IndexSpace("s4", "matrix", 4)
    sp16 = IndexSpace("s16", "matrix", 16)
    sp32 = IndexSpace("s32", "matrix", 32)
    x = input_tensor(
        "x",
        TensorSpec((Index("o", sp4), Index("r", sp32)), dtype="float64", role="input"),
    )
    y = input_tensor(
        "y",
        TensorSpec((Index("o", sp4), Index("r", sp32)), dtype="float64", role="input"),
    )
    wa = input_tensor(
        "wa",
        TensorSpec((Index("o", sp4), Index("r", sp32)), dtype="float64", role="input"),
    )
    wb = input_tensor(
        "wb",
        TensorSpec((Index("o", sp4), Index("r", sp32)), dtype="float64", role="input"),
    )
    shared = multiply(x, y)
    prog_sh = Program(
        {
            "r1": reduce_sum(multiply(shared, wa), (1,)),
            "r2": reduce_sum(multiply(shared, wb), (1,)),
        }
    )
    feeds_sh = {nm: rng.normal(size=(4, 32)) for nm in ("x", "y", "wa", "wb")}
    ref_sh = execute(prog_sh, feeds_sh).outputs
    plan_sh = plan_cuda(
        prog_sh,
        target_info,
        schedule=TensorSchedule(
            threads=128,
            stream_reductions=True,
            shared_streamed_reductions=True,
            reduction_unroll=2,
        ),
    )
    with PreparedCuda(
        plan_sh, compile_cuda(plan_sh, compiler, tmp_path / "sh_cu")
    ) as pc_sh:
        got_sh = pc_sh.execute(feeds_sh).outputs
        for k in ("r1", "r2"):
            assert_allclose_typed(got_sh[k], ref_sh[k], rtol=1e-11, atol=1e-11)

    t16 = input_tensor(
        "t16",
        TensorSpec(
            (Index("a", sp16), Index("b", sp4), Index("c", sp16)),
            dtype="float64",
            role="input",
        ),
    )
    t32 = input_tensor(
        "t32",
        TensorSpec(
            (Index("a", sp32), Index("b", sp4), Index("c", sp32)),
            dtype="float64",
            role="input",
        ),
    )
    prog_tr = Program(
        {"y16": transpose(t16, (2, 1, 0)), "y32": transpose(t32, (2, 1, 0))}
    )
    feeds_tr = {
        "t16": rng.normal(size=(16, 4, 16)),
        "t32": rng.normal(size=(32, 4, 32)),
    }
    ref_tr = execute(prog_tr, feeds_tr).outputs
    plan_tr = plan_cuda(prog_tr, target_info, schedule=TensorSchedule(views=False))
    with PreparedCuda(
        plan_tr, compile_cuda(plan_tr, compiler, tmp_path / "tr_cu")
    ) as pc_tr:
        got_tr = pc_tr.execute(feeds_tr).outputs
        for k in ("y16", "y32"):
            assert_allclose_typed(got_tr[k], ref_tr[k], rtol=1e-12, atol=1e-12)

    # 2. Fused Bilinear-Spline-Scatter dynamic CUDA JIT (FP32 dynamic H_table) across runtime (N, E) shapes
    prog_bss, dyn_bss, idx_bss = build_bilinear_spline_scatter_program(
        dtype="float32",
        n_atoms=5,
        n_edges=11,
        n_l=2,
        n_m=4,
        n_c=64,
        l_map=(0, 1, 1, 1),
        dynamic_h=True,
        dacc_layout="contiguous",
    )
    runner_bss = compile_and_load(
        prog_bss,
        backend="cuda",
        target=target,
        dynamic_axes=dyn_bss,
        symbol_order=("N", "E"),
        index_target_symbols=idx_bss,
        cache_dir=str(tmp_path / "bss_cu"),
    )
    assert runner_bss.manifest.get("bilinear_spline_scatter_count") == 1
    # Verify exact match against reference interpreter at trace shape (5, 11)
    feeds_bss = {
        "x": rng.uniform(0.2, 6.5, size=(11,)).astype(np.float32),
        "basis": rng.normal(size=(11, 4)).astype(np.float32),
        "dst_idx": rng.integers(0, 5, size=(11,), dtype=np.int64),
        "h_idx": rng.integers(0, 5, size=(11,), dtype=np.int64),
        "h_table": rng.normal(size=(5, 64)).astype(np.float32),
        "bar_acc_out": rng.normal(size=(5, 4, 64)).astype(np.float32),
    }
    ref_bss = execute(prog_bss, feeds_bss).outputs
    got_bss = runner_bss.run(feeds_bss)
    for k in ("acc_out", "bar_x", "bar_basis", "bar_h_table"):
        assert_allclose_typed(got_bss[k], ref_bss[k], rtol=1e-4, atol=1e-4)

    # Also verify exact numerical parity at distinct runtime shape (8, 17)
    prog_bss2, _, _ = build_bilinear_spline_scatter_program(
        dtype="float32",
        n_atoms=8,
        n_edges=17,
        n_l=2,
        n_m=4,
        n_c=64,
        l_map=(0, 1, 1, 1),
        dynamic_h=True,
        dacc_layout="contiguous",
    )
    feeds_bss2 = {
        "x": rng.uniform(0.2, 6.5, size=(17,)).astype(np.float32),
        "basis": rng.normal(size=(17, 4)).astype(np.float32),
        "dst_idx": rng.integers(0, 8, size=(17,), dtype=np.int64),
        "h_idx": rng.integers(0, 8, size=(17,), dtype=np.int64),
        "h_table": rng.normal(size=(8, 64)).astype(np.float32),
        "bar_acc_out": rng.normal(size=(8, 4, 64)).astype(np.float32),
    }
    ref_bss2 = execute(prog_bss2, feeds_bss2).outputs
    got_bss2 = runner_bss.run(feeds_bss2)
    for k in ("acc_out", "bar_x", "bar_basis", "bar_h_table"):
        assert_allclose_typed(got_bss2[k], ref_bss2[k], rtol=1e-4, atol=1e-4)
