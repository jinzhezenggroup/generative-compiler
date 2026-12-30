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
    has_gpu_alloc = (
        os.environ.get("GENERATIVEQC_TENSOR_CUDA_TEST") == "1"
        or any(
            bool(os.environ.get(var, "").strip())
            for var in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "GPU_DEVICE_ORDINAL")
        )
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
    except Exception:
        return None
    return f"sm_{major}{minor}"


@pytest.mark.gpu
def test_gpu_native_cuda_resident_and_dynamic_jit_parity(tmp_path: Path) -> None:
    """Verify PreparedCuda, PreparedResident, and dynamic CUDA JIT on real GPU."""
    target = _detect_cuda_target()
    if target is None:
        pytest.skip("Real CUDA GPU / nvcc unavailable on this host")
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

    art_res = compile_resident(plan, compiler, tmp_path / "res_cu")
    with PreparedResident(plan, art_res) as res_cu:
        res_cu.upload(feeds)
        leases, metrics = res_cu.run()
        assert metrics["precision"] == plan.precision
        for k in ("r1", "r2"):
            assert_allclose_typed(res_cu.download(leases[k]), ref[k], rtol=1e-11, atol=1e-11)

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
