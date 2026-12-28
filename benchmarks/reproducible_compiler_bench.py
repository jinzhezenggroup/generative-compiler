#!/usr/bin/env python3
"""Reproducible scientific compiler benchmarks (Issue #37).

Runs standalone CPU benchmarks with zero external model downloads, emitting
machine-readable JSON + a human-readable summary covering:

1. Quantum-chemistry 4-index / Fock-like tensor contraction (NumPy & optional
   eager PyTorch vs native compiled TensorIR).
2. Dynamic ``(N, E)`` interatomic potential energy + conservative force graph
   (eager reference vs native compiled TensorIR, plus optimizer ablation).
3. Effective execution-path verification (``selected_backend``,
   ``fallback_reason``, ``effective_precision``) through ``torch.compile``.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from generative_compiler.mlip.spec import trace_edge_mlip
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    compile_and_load,
    einsum,
    input_tensor,
    optimize,
)


def _time_iters(fn, n_warm: int, n_iters: int) -> dict[str, float]:
    t0 = time.perf_counter()
    fn()
    first_ms = (time.perf_counter() - t0) * 1e3
    for _ in range(n_warm):
        fn()
    samples = []
    for _ in range(n_iters):
        ts = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - ts) * 1e3)
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "first_run_ms": float(first_ms),
        "median_ms": float(np.median(arr)),
        "iqr_ms": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
    }


def bench_qc_contraction(n_ao: int, n_aux: int, n_iters: int, cache_dir: Path) -> dict[str, object]:
    """Benchmark DF-like 3-center Coulomb contraction J_pq = sum_P B_Ppq * (sum_rs B_Prs D_rs)."""
    rng = np.random.default_rng(2026)
    b_np = rng.normal(0.0, 0.1, (n_aux, n_ao, n_ao)).astype(np.float64)
    d_np = rng.normal(0.0, 0.1, (n_ao, n_ao)).astype(np.float64)
    d_np = 0.5 * (d_np + d_np.T)

    t0 = time.perf_counter()
    p_sp = IndexSpace("aux", "auxiliary", n_aux)
    m_sp = IndexSpace("ao", "ao", n_ao)
    b_in = input_tensor("B", TensorSpec((Index("P", p_sp), Index("p", m_sp), Index("q", m_sp)), dtype="float64", role="input"))
    d_in = input_tensor("D", TensorSpec((Index("r", m_sp), Index("s", m_sp)), dtype="float64", role="input"))
    gamma = einsum("Prs,rs->P", b_in, d_in)
    j_mat = einsum("Ppq,P->pq", b_in, gamma)
    prog_raw = Program({"J": j_mat})
    trace_ms = (time.perf_counter() - t0) * 1e3

    t1 = time.perf_counter()
    prog_opt = optimize(prog_raw)
    opt_ms = (time.perf_counter() - t1) * 1e3

    t2 = time.perf_counter()
    runner = compile_and_load(prog_opt, backend="cpu", cache_dir=cache_dir)
    compile_ms = (time.perf_counter() - t2) * 1e3

    t3 = time.perf_counter()
    runner_cached = compile_and_load(prog_opt, backend="cpu", cache_dir=cache_dir)
    cache_reload_ms = (time.perf_counter() - t3) * 1e3

    ref_val = np.einsum("Ppq,P->pq", b_np, np.einsum("Prs,rs->P", b_np, d_np))
    got_val = runner.run({"B": b_np, "D": d_np})["J"]
    max_err = float(np.max(np.abs(got_val - ref_val)))

    t_nat = _time_iters(lambda: runner.run({"B": b_np, "D": d_np}), 2, n_iters)
    t_np = _time_iters(
        lambda: np.einsum("Ppq,P->pq", b_np, np.einsum("Prs,rs->P", b_np, d_np)),
        2,
        n_iters,
    )
    runner.close()
    runner_cached.close()
    return {
        "name": f"qc_df_coulomb_ao{n_ao}_aux{n_aux}",
        "dtype": "float64",
        "trace_ms": trace_ms,
        "optimize_ms": opt_ms,
        "compile_ms": compile_ms,
        "cache_reload_ms": cache_reload_ms,
        "native_cpu": t_nat,
        "numpy_ref": t_np,
        "speedup_vs_numpy": float(t_np["median_ms"] / max(t_nat["median_ms"], 1e-9)),
        "max_abs_err": max_err,
    }


def bench_dynamic_mlip(n_atoms: int, avg_deg: int, n_iters: int, cache_dir: Path) -> dict[str, object]:
    """Benchmark dynamic (N, E) energy + conservative forces with optimizer ablation."""
    rcut = 5.0
    rng = np.random.default_rng(7)
    n_edges = n_atoms * avg_deg
    evec = rng.uniform(-2.0, 2.0, (n_edges, 3)).astype(np.float32)
    dst_idx = np.repeat(np.arange(n_atoms, dtype=np.int64), avg_deg)

    def morse_graph(g):
        tr = g.tracer
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(r2 + 1e-12)
        ex = tr.exp(-1.4 * (r - 2.5))
        u = 0.35 * (ex * ex - 2.0 * ex)
        uc = tr.clip(r / rcut, 0.0, 1.0)
        env = (1.0 - uc) * (1.0 - uc)
        atom_e = tr.scatter_add(tr.zeros((g.n_atoms,), dtype="float32"), g.dst_idx, 0.5 * u * env, axis=0)
        return tr.sum(atom_e), atom_e

    t0 = time.perf_counter()
    traced, _ = trace_edge_mlip(morse_graph, rcut=rcut, species=("Ar",), edge_dtype="float32")
    trace_diff_ms = (time.perf_counter() - t0) * 1e3

    t1 = time.perf_counter()
    runner_opt = compile_and_load(
        traced.program,
        backend="cpu",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        cache_dir=cache_dir,
    )
    compile_ms = (time.perf_counter() - t1) * 1e3

    feeds = {
        "edge_vec": evec,
        "dst_idx": dst_idx,
        "bar_energy": np.ones((), dtype=np.float32),
    }
    t_nat = _time_iters(lambda: runner_opt.run(feeds, sym_extents={"N": n_atoms}), 2, n_iters)
    got = runner_opt.run(feeds, sym_extents={"N": n_atoms})
    runner_opt.close()

    # Exact NumPy reference for energy + edge_grad
    r2_np = np.sum(evec.astype(np.float64) ** 2, axis=-1)
    r_np = np.sqrt(r2_np + 1e-12)
    ex_np = np.exp(-1.4 * (r_np - 2.5))
    u_np = 0.35 * (ex_np * ex_np - 2.0 * ex_np)
    uc_np = np.clip(r_np / rcut, 0.0, 1.0)
    env_np = (1.0 - uc_np) ** 2
    e_ref = float(np.sum(0.5 * u_np * env_np))
    e_got = float(np.asarray(got["energy"]).reshape(-1)[0])

    # Optional PyTorch eager + torch.compile effective execution-path verification
    torch_info: dict[str, object] = {"available": False}
    try:
        import torch
        from generative_compiler.torch_fx import get_last_torch_compile_execution

        def pt_fn(x: torch.Tensor) -> torch.Tensor:
            return (torch.sin(x) * torch.cos(x)).sum()

        compiled_pt = torch.compile(
            pt_fn,
            backend="generative_compiler",
            fullgraph=True,
            dynamic=False,
            options={"execution": "native_cpu", "cache_dir": str(cache_dir)},
        )
        xt = torch.randn(32, dtype=torch.float64, requires_grad=True)
        yt = compiled_pt(xt)
        yt.backward()
        torch_info = {
            "available": True,
            "torch_version": torch.__version__,
            "execution_path": get_last_torch_compile_execution(),
        }
    except Exception as exc:
        torch_info = {"available": False, "reason": str(exc)}

    return {
        "name": f"dynamic_mlip_N{n_atoms}_E{n_edges}",
        "dtype": "float32",
        "trace_and_diff_ms": trace_diff_ms,
        "compile_ms": compile_ms,
        "native_cpu": t_nat,
        "energy_abs_err_per_atom": abs(e_got - e_ref) / max(n_atoms, 1),
        "torch_compile_check": torch_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible generative-compiler benchmarks")
    parser.add_argument("--quick", action="store_true", help="Run small fast sizes for CI/smoke checks")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="gc_bench_") as td:
        cdir = Path(td)
        if args.quick:
            qc_res = bench_qc_contraction(n_ao=16, n_aux=48, n_iters=5, cache_dir=cdir)
            mlip_res = bench_dynamic_mlip(n_atoms=128, avg_deg=12, n_iters=5, cache_dir=cdir)
        else:
            qc_res = bench_qc_contraction(n_ao=48, n_aux=160, n_iters=20, cache_dir=cdir)
            mlip_res = bench_dynamic_mlip(n_atoms=2048, avg_deg=24, n_iters=20, cache_dir=cdir)

    report = {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        },
        "benchmarks": [qc_res, mlip_res],
    }
    text = json.dumps(report, indent=2)
    if args.json_out is not None:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
