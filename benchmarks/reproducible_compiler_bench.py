#!/usr/bin/env python3
"""Reproducible multi-domain scientific compiler benchmarks & regression guard.

Runs standalone CPU benchmarks with zero external model downloads, emitting
machine-readable JSON + a human-readable summary covering:

1. Quantum-chemistry DF 3-center Coulomb contraction (NumPy vs native compiled
   TensorIR, with trace/optimize/compile/cache-reload breakdown).
2. Dynamic ``(N, E)`` interatomic potential energy + conservative force graph
   (native compiled TensorIR, optimizer pass ablation, and ``torch.compile``
   effective execution-path verification).
3. PyTorch ``torch.compile(backend="generative_compiler")`` end-to-end MLP
   forward + backward vs eager PyTorch (when PyTorch is installed).
4. JAX ``jaxpr`` lowering + native compiled execution vs eager JAX (when JAX
   is installed).

Supports ``--record-baseline <path>`` to capture a clean baseline JSON snapshot
and ``--compare-baseline <path>`` to fail fast on accuracy drift, structural
compiler regressions (IR node count, ``low_ir`` kernel/load/store counts,
dynamic workspace arena estimate), or throughput regressions beyond
``--max-regression-ratio``. Pass ``--check-structural-only`` to enforce only
deterministic structural and accuracy invariants on noisy CI runners.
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
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from generative_compiler.array_api.array import SymbolicArray
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram
    from generative_compiler.mlip.spec import EdgeGraphInputs
from generative_compiler.backends import DynamicProgram, compile_dynamic_program
from generative_compiler.backends.cuda.cuda_workspace_budget import (
    estimate_dynamic_cuda_workspace,
)
from generative_compiler.low_ir import lower_tensor_program, verify_kernel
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

# Canonical dynamic (N, E) bound extents used for deterministic, hardware-free
# compiler structural metrics so baselines compare apples-to-apples across modes.
STRUCTURAL_REF_N_ATOMS = 128
STRUCTURAL_REF_AVG_DEG = 12
STRUCTURAL_REF_N_EDGES = STRUCTURAL_REF_N_ATOMS * STRUCTURAL_REF_AVG_DEG

# Structural compiler metrics where an increase over baseline indicates a
# regression in IR simplification, low_ir memory traffic, or workspace footprint.
_NON_INCREASING_STRUCTURAL_KEYS: tuple[str, ...] = (
    "ir_node_count_opt",
    "low_ir_kernel_count",
    "low_ir_total_loads",
    "low_ir_total_stores",
    "low_ir_total_atomics",
)
_BOUND_SHAPE_STRUCTURAL_KEYS: tuple[str, ...] = (
    "dynamic_arena_bytes_estimate",
    "dynamic_peak_arena_bytes_estimate",
)


def _time_iters(fn: Callable[[], Any], n_warm: int, n_iters: int) -> dict[str, float]:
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


def bench_qc_contraction(
    n_ao: int, n_aux: int, n_iters: int, cache_dir: Path
) -> dict[str, object]:
    """Benchmark DF-like 3-center Coulomb contraction J_pq = sum_P B_Ppq * (sum_rs B_Prs D_rs)."""
    rng = np.random.default_rng(2026)
    b_np = rng.normal(0.0, 0.1, (n_aux, n_ao, n_ao)).astype(np.float64)
    d_np = rng.normal(0.0, 0.1, (n_ao, n_ao)).astype(np.float64)
    d_np = 0.5 * (d_np + d_np.T)

    t0 = time.perf_counter()
    p_sp = IndexSpace("aux", "auxiliary", n_aux)
    m_sp = IndexSpace("ao", "ao", n_ao)
    b_in = input_tensor(
        "B",
        TensorSpec(
            (Index("P", p_sp), Index("p", m_sp), Index("q", m_sp)),
            dtype="float64",
            role="input",
        ),
    )
    d_in = input_tensor(
        "D",
        TensorSpec((Index("r", m_sp), Index("s", m_sp)), dtype="float64", role="input"),
    )
    gamma = einsum("Prs,rs->P", b_in, d_in)
    j_mat = einsum("Ppq,P->pq", b_in, gamma)
    prog_raw = Program({"J": j_mat})
    trace_ms = (time.perf_counter() - t0) * 1e3

    t1 = time.perf_counter()
    prog_opt = optimize(prog_raw)
    opt_ms = (time.perf_counter() - t1) * 1e3
    ir_nodes_raw = len(prog_raw.live_nodes)
    ir_nodes_opt = len(prog_opt.live_nodes)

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
        "domain": "quantum_chemistry",
        "dtype": "float64",
        "trace_ms": trace_ms,
        "optimize_ms": opt_ms,
        "compile_ms": compile_ms,
        "cache_reload_ms": cache_reload_ms,
        "ir_node_count_raw": ir_nodes_raw,
        "ir_node_count_opt": ir_nodes_opt,
        "native_cpu": t_nat,
        "numpy_ref": t_np,
        "speedup_vs_numpy": float(t_np["median_ms"] / max(t_nat["median_ms"], 1e-9)),
        "max_abs_err": max_err,
    }


def _trace_dynamic_morse_mlip(rcut: float = 5.0) -> TracedMlipProgram:
    """Trace the canonical dynamic ``(N, E)`` Morse MLIP energy + force graph."""

    def morse_graph(g: EdgeGraphInputs) -> tuple[SymbolicArray, SymbolicArray]:
        tr = g.tracer
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(r2 + 1e-12)
        ex = tr.exp(-1.4 * (r - 2.5))
        u = 0.35 * (ex * ex - 2.0 * ex)
        uc = tr.clip(r / rcut, 0.0, 1.0)
        env = (1.0 - uc) * (1.0 - uc)
        atom_e = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype="float32"), g.dst_idx, 0.5 * u * env, axis=0
        )
        return tr.sum(atom_e), atom_e

    traced, _ = trace_edge_mlip(
        morse_graph, rcut=rcut, species=("Ar",), edge_dtype="float32"
    )
    return traced


def collect_structural_compiler_metrics(
    traced: TracedMlipProgram | None = None,
    opt_prog: Program | None = None,
    *,
    bound_extents: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Collect deterministic, hardware-noise-free compiler structural metrics.

    Measures IR node counts before/after optimization, verifies every lowered
    ``low_ir`` kernel via :func:`verify_kernel` to sum static load/store/atomic
    traffic, and computes the exact bound-shape dynamic workspace arena estimate
    for a representative dynamic ``(N, E)`` graph without requiring a GPU.
    """
    traced_graph = _trace_dynamic_morse_mlip() if traced is None else traced
    optimized_prog = optimize(traced_graph.program) if opt_prog is None else opt_prog
    extents = (
        {
            "N": STRUCTURAL_REF_N_ATOMS,
            "E": STRUCTURAL_REF_N_EDGES,
        }
        if bound_extents is None
        else {str(k): int(v) for k, v in bound_extents.items()}
    )

    # Lower to low_ir and verify every emitted kernel to catch lowering or
    # memory-traffic regressions deterministically.
    low_ir_dyn_axes: dict[str, dict[int, str]] = {
        name: {
            axis: spec if isinstance(spec, str) else spec[0]
            for axis, spec in axes.items()
        }
        for name, axes in traced_graph.dynamic_axes.items()
    }
    lowered = lower_tensor_program(
        optimized_prog,
        dynamic_axes=low_ir_dyn_axes,
        symbol_order=traced_graph.symbol_order,
        index_target_symbols=traced_graph.index_target_symbols,
    )
    total_loads = 0
    total_stores = 0
    total_atomics = 0
    for kernel in lowered.module.kernels:
        stats = verify_kernel(kernel)
        total_loads += stats.num_loads
        total_stores += stats.num_stores
        total_atomics += stats.num_atomics

    # Pure-Python dynamic AOT workspace planning + bound-shape arena estimation
    # (no GPU driver or nvcc required).
    dyn_prog = DynamicProgram(
        optimized_prog,
        dynamic_axes=traced_graph.dynamic_axes,
        symbol_order=traced_graph.symbol_order,
        weight_feeds=traced_graph.weight_feeds,
        index_target_symbols=traced_graph.index_target_symbols,
    )
    cuda_bundle = compile_dynamic_program(dyn_prog, backend="cuda")
    arena_est = estimate_dynamic_cuda_workspace(cuda_bundle, extents)

    return {
        "reference_graph": f"dynamic_mlip_morse_N{extents['N']}_E{extents['E']}",
        "bound_extents": extents,
        "ir_node_count_raw": len(traced_graph.program.live_nodes),
        "ir_node_count_opt": len(optimized_prog.live_nodes),
        "low_ir_kernel_count": len(lowered.module.kernels),
        "low_ir_total_loads": total_loads,
        "low_ir_total_stores": total_stores,
        "low_ir_total_atomics": total_atomics,
        "dynamic_arena_bytes_estimate": int(arena_est.required_workspace_bytes),
        "dynamic_peak_arena_bytes_estimate": int(arena_est.peak_arena_bytes),
    }


def bench_dynamic_mlip(
    n_atoms: int,
    avg_deg: int,
    n_iters: int,
    cache_dir: Path,
    *,
    skip_optional_frontends: bool = False,
    _traced_out: list[tuple[TracedMlipProgram, Program]] | None = None,
) -> dict[str, object]:
    """Benchmark dynamic (N, E) energy + conservative forces with optimizer ablation."""
    rcut = 5.0
    rng = np.random.default_rng(7)
    n_edges = n_atoms * avg_deg
    evec = rng.uniform(-2.0, 2.0, (n_edges, 3)).astype(np.float32)
    dst_idx = np.repeat(np.arange(n_atoms, dtype=np.int64), avg_deg)

    t0 = time.perf_counter()
    traced = _trace_dynamic_morse_mlip(rcut=rcut)
    trace_diff_ms = (time.perf_counter() - t0) * 1e3

    n_nodes_raw = len(traced.program.live_nodes)
    opt_prog = optimize(traced.program)
    n_nodes_opt = len(opt_prog.live_nodes)
    if _traced_out is not None:
        _traced_out.append((traced, opt_prog))

    t1 = time.perf_counter()
    runner_opt = compile_and_load(
        opt_prog,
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
    t_nat = _time_iters(
        lambda: runner_opt.run(feeds, sym_extents={"N": n_atoms}), 2, n_iters
    )
    got = runner_opt.run(feeds, sym_extents={"N": n_atoms})
    runner_opt.close()

    # Exact NumPy reference for energy
    r2_np = np.sum(evec.astype(np.float64) ** 2, axis=-1)
    r_np = np.sqrt(r2_np + 1e-12)
    ex_np = np.exp(-1.4 * (r_np - 2.5))
    u_np = 0.35 * (ex_np * ex_np - 2.0 * ex_np)
    uc_np = np.clip(r_np / rcut, 0.0, 1.0)
    env_np = (1.0 - uc_np) ** 2
    e_ref = float(np.sum(0.5 * u_np * env_np))
    e_got = float(np.asarray(got["energy"]).reshape(-1)[0])

    # Optional PyTorch torch.compile effective execution-path verification
    torch_info: dict[str, object] = {"available": False}
    if skip_optional_frontends:
        torch_info = {
            "available": False,
            "reason": "skipped (--skip-optional-frontends)",
        }
    else:
        try:
            import torch  # pyright: ignore[reportMissingImports]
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
        except (ImportError, RuntimeError, OSError) as exc:
            torch_info = {"available": False, "reason": str(exc)}

    return {
        "name": f"dynamic_mlip_N{n_atoms}_E{n_edges}",
        "domain": "mlip",
        "dtype": "float32",
        "trace_and_diff_ms": trace_diff_ms,
        "compile_ms": compile_ms,
        "ir_node_count_raw": n_nodes_raw,
        "ir_node_count_opt": n_nodes_opt,
        "optimizer_ablation": {
            "live_nodes_before": n_nodes_raw,
            "live_nodes_after": n_nodes_opt,
        },
        "native_cpu": t_nat,
        "energy_abs_err_per_atom": abs(e_got - e_ref) / max(n_atoms, 1),
        "torch_compile_check": torch_info,
    }


def bench_torch_compile_mlp(
    batch: int, width: int, n_iters: int, cache_dir: Path
) -> dict[str, object]:
    """Benchmark PyTorch torch.compile(backend='generative_compiler') forward+backward vs eager."""
    try:
        import torch  # pyright: ignore[reportMissingImports]
        from generative_compiler.torch_fx import get_last_torch_compile_execution
    except (ImportError, RuntimeError, OSError) as exc:
        return {
            "name": f"torch_compile_mlp_B{batch}_W{width}",
            "domain": "pytorch_fx",
            "available": False,
            "reason": str(exc),
        }

    torch.manual_seed(11)
    model = torch.nn.Sequential(
        torch.nn.Linear(width, width),
        torch.nn.SiLU(),
        torch.nn.Linear(width, width),
        torch.nn.SiLU(),
        torch.nn.Linear(width, 1),
    ).to(dtype=torch.float32)
    x_base = torch.randn(batch, width, dtype=torch.float32)

    def _eager_step() -> tuple[float, np.ndarray]:
        x = x_base.detach().clone().requires_grad_(True)
        y = model(x).sum()
        g = torch.autograd.grad(y, x)[0]
        return float(y.detach()), g.detach().numpy()

    compiled = torch.compile(
        model,
        backend="generative_compiler",
        fullgraph=True,
        dynamic=False,
        options={"execution": "native_cpu", "cache_dir": str(cache_dir)},
    )

    def _compiled_step() -> tuple[float, np.ndarray]:
        x = x_base.detach().clone().requires_grad_(True)
        y = compiled(x).sum()
        g = torch.autograd.grad(y, x)[0]
        return float(y.detach()), g.detach().numpy()

    e_ref, g_ref = _eager_step()
    e_got, g_got = _compiled_step()
    exec_path = get_last_torch_compile_execution()

    t_comp = _time_iters(_compiled_step, 2, n_iters)
    t_eager = _time_iters(_eager_step, 2, n_iters)
    return {
        "name": f"torch_compile_mlp_B{batch}_W{width}",
        "domain": "pytorch_fx",
        "available": True,
        "dtype": "float32",
        "native_cpu": t_comp,
        "eager_ref": t_eager,
        "speedup_vs_eager": float(
            t_eager["median_ms"] / max(t_comp["median_ms"], 1e-9)
        ),
        "max_abs_err": float(
            max(abs(e_got - e_ref), float(np.max(np.abs(g_got - g_ref))))
        ),
        "execution_path": exec_path,
    }


def bench_jax_jaxpr_lowering(
    batch: int, width: int, n_iters: int, cache_dir: Path
) -> dict[str, object]:
    """Benchmark JAX Jaxpr -> TensorIR -> native CPU AOT compilation vs eager JAX."""
    try:
        import jax  # pyright: ignore[reportMissingImports]
        import jax.numpy as jnp  # pyright: ignore[reportMissingImports]
        from generative_compiler.jax_jaxpr.lower import lower_jaxpr_to_tensor_ir
    except (ImportError, RuntimeError, OSError) as exc:
        return {
            "name": f"jax_jaxpr_mlp_B{batch}_W{width}",
            "domain": "jax_jaxpr",
            "available": False,
            "reason": str(exc),
        }

    rng = np.random.default_rng(19)
    x_np = rng.normal(0.0, 0.5, (batch, width)).astype(np.float32)
    w1_np = rng.normal(0.0, 0.2, (width, width)).astype(np.float32)
    w2_np = rng.normal(0.0, 0.2, (width, width)).astype(np.float32)
    w1_j, w2_j = jnp.asarray(w1_np), jnp.asarray(w2_np)

    def jax_fn(x: Any) -> Any:
        h = x @ w1_j
        h = h / (1.0 + jnp.exp(-h))
        return jnp.sum((h @ w2_j) ** 2)

    t0 = time.perf_counter()
    tr, out = lower_jaxpr_to_tensor_ir(jax_fn, (jnp.asarray(x_np),))
    prog = optimize(Program({"out": out.node}))
    lower_ms = (time.perf_counter() - t0) * 1e3

    t1 = time.perf_counter()
    runner = compile_and_load(
        prog, backend="cpu", weight_feeds=tr.weights, cache_dir=cache_dir
    )
    compile_ms = (time.perf_counter() - t1) * 1e3

    in_name = next(
        nd.attrs["name"]
        for nd in prog.live_nodes
        if nd.op == "input" and nd.attrs["name"] not in tr.weights
    )
    ref_val = float(jax_fn(jnp.asarray(x_np)))
    got_val = float(np.asarray(runner.run({in_name: x_np})["out"]).reshape(-1)[0])
    max_err = abs(got_val - ref_val)

    x_j = jnp.asarray(x_np)
    jit_fn = jax.jit(jax_fn)
    t_nat = _time_iters(lambda: runner.run({in_name: x_np}), 2, n_iters)
    t_jax = _time_iters(lambda: float(jit_fn(x_j)), 2, n_iters)
    runner.close()
    return {
        "name": f"jax_jaxpr_mlp_B{batch}_W{width}",
        "domain": "jax_jaxpr",
        "available": True,
        "dtype": "float32",
        "lower_and_opt_ms": lower_ms,
        "compile_ms": compile_ms,
        "native_cpu": t_nat,
        "jax_jit_ref": t_jax,
        "max_abs_err": float(max_err),
    }


def _check_structural_metrics(
    cur_cm: Mapping[str, Any] | None,
    base_cm: Mapping[str, Any] | None,
) -> list[str]:
    """Validate deterministic structural compiler metrics against a baseline."""
    failures: list[str] = []
    if (
        cur_cm is not None
        and "ir_node_count_raw" in cur_cm
        and "ir_node_count_opt" in cur_cm
    ):
        raw_n = int(cur_cm["ir_node_count_raw"])
        opt_n = int(cur_cm["ir_node_count_opt"])
        if opt_n > raw_n:
            failures.append(
                f"compiler_metrics.ir_node_count_opt: optimizer inflated IR "
                f"nodes ({raw_n} -> {opt_n})"
            )

    if base_cm is None:
        return failures
    if cur_cm is None:
        return ["compiler_metrics: missing from current report"]

    for key in _NON_INCREASING_STRUCTURAL_KEYS:
        if key not in base_cm:
            continue
        if key not in cur_cm:
            failures.append(f"compiler_metrics.{key}: missing from current report")
            continue
        base_val = int(base_cm[key])
        cur_val = int(cur_cm[key])
        if cur_val > base_val:
            failures.append(
                f"compiler_metrics.{key}: regressed from {base_val} to {cur_val}"
            )

    # Only compare bound-shape arena byte estimates when both reports used the
    # same symbolic extents (or neither specifies bound_extents).
    base_ext = base_cm.get("bound_extents")
    cur_ext = cur_cm.get("bound_extents")
    if base_ext is None or cur_ext is None or base_ext == cur_ext:
        for key in _BOUND_SHAPE_STRUCTURAL_KEYS:
            if key not in base_cm:
                continue
            if key not in cur_cm:
                failures.append(f"compiler_metrics.{key}: missing from current report")
                continue
            base_val = int(base_cm[key])
            cur_val = int(cur_cm[key])
            if cur_val > base_val:
                failures.append(
                    f"compiler_metrics.{key}: regressed from {base_val} to {cur_val}"
                )
    return failures


def _check_against_baseline(
    report: dict[str, Any],
    baseline_path: Path,
    max_ratio: float,
    *,
    check_structural_only: bool = False,
) -> list[str]:
    """Compare benchmark report against a saved baseline JSON and report regressions.

    Always validates numerical accuracy and deterministic structural compiler
    invariants (IR node counts, ``low_ir`` kernel/load/store/atomic counts, and
    bound-shape dynamic workspace estimates). Wall-clock latency ratio checks
    are skipped when ``check_structural_only`` is enabled.
    """
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_map = {b["name"]: b for b in baseline.get("benchmarks", [])}
    failures: list[str] = _check_structural_metrics(
        report.get("compiler_metrics"),
        baseline.get("compiler_metrics"),
    )

    for cur in report.get("benchmarks", []):
        name = cur["name"]
        if cur.get("available") is False:
            continue
        if "max_abs_err" in cur and float(cur["max_abs_err"]) > 1e-3:
            failures.append(f"{name}: max_abs_err={cur['max_abs_err']} exceeds 1e-3")
        if (
            "energy_abs_err_per_atom" in cur
            and float(cur["energy_abs_err_per_atom"]) > 1e-4
        ):
            failures.append(
                f"{name}: energy_abs_err_per_atom={cur['energy_abs_err_per_atom']} exceeds 1e-4"
            )
        prev = base_map.get(name)
        if prev is not None:
            if "ir_node_count_opt" in cur and "ir_node_count_opt" in prev:
                cur_opt = int(cur["ir_node_count_opt"])
                prev_opt = int(prev["ir_node_count_opt"])
                if cur_opt > prev_opt:
                    failures.append(
                        f"{name}: ir_node_count_opt regressed from {prev_opt} to {cur_opt}"
                    )
            elif "optimizer_ablation" in cur and "optimizer_ablation" in prev:
                cur_after = int(cur["optimizer_ablation"]["live_nodes_after"])
                prev_after = int(prev["optimizer_ablation"]["live_nodes_after"])
                if cur_after > prev_after:
                    failures.append(
                        f"{name}: live_nodes_after regressed from {prev_after} to {cur_after}"
                    )

        if (
            not check_structural_only
            and prev is not None
            and "native_cpu" in cur
            and "native_cpu" in prev
        ):
            cur_ms = float(cur["native_cpu"]["median_ms"])
            prev_ms = max(float(prev["native_cpu"]["median_ms"]), 1e-6)
            ratio = cur_ms / prev_ms
            if ratio > max_ratio:
                failures.append(
                    f"{name}: native_cpu median regressed {ratio:.2f}x "
                    f"({prev_ms:.3f} ms -> {cur_ms:.3f} ms, limit {max_ratio:.2f}x)"
                )
    return failures


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a formatted JSON artifact, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproducible multi-domain compiler benchmarks"
    )
    parser.add_argument(
        "--quick", action="store_true", help="Run small fast sizes for CI/smoke checks"
    )
    parser.add_argument(
        "--json-out", type=Path, default=None, help="Optional JSON output path"
    )
    parser.add_argument(
        "--record-baseline",
        type=Path,
        default=None,
        help="Optional output path to record a clean baseline JSON snapshot",
    )
    parser.add_argument(
        "--compare-baseline",
        type=Path,
        default=None,
        help="Optional baseline JSON path for automated structural/accuracy/latency regression checks",
    )
    parser.add_argument(
        "--check-structural-only",
        action="store_true",
        help="When comparing against a baseline, skip noisy latency ratios and enforce deterministic structural + accuracy invariants only",
    )
    parser.add_argument(
        "--max-regression-ratio",
        type=float,
        default=2.0,
        help="Maximum allowed median latency slowdown ratio vs baseline (default: 2.0)",
    )
    parser.add_argument(
        "--skip-optional-frontends",
        action="store_true",
        help="Skip optional PyTorch/JAX frontend benchmarks for fast CPU-core and structural checks",
    )
    args = parser.parse_args()

    traced_mlip_cache: list[tuple[TracedMlipProgram, Program]] = []
    with tempfile.TemporaryDirectory(prefix="gc_bench_") as td:
        cdir = Path(td)
        if args.quick:
            benchmarks = [
                bench_qc_contraction(n_ao=16, n_aux=48, n_iters=5, cache_dir=cdir),
                bench_dynamic_mlip(
                    n_atoms=128,
                    avg_deg=12,
                    n_iters=5,
                    cache_dir=cdir,
                    skip_optional_frontends=args.skip_optional_frontends,
                    _traced_out=traced_mlip_cache,
                ),
                (
                    {
                        "name": "torch_compile_mlp_B32_W32",
                        "domain": "pytorch_fx",
                        "available": False,
                        "reason": "skipped (--skip-optional-frontends)",
                    }
                    if args.skip_optional_frontends
                    else bench_torch_compile_mlp(
                        batch=32, width=32, n_iters=5, cache_dir=cdir
                    )
                ),
                (
                    {
                        "name": "jax_jaxpr_mlp_B32_W32",
                        "domain": "jax_jaxpr",
                        "available": False,
                        "reason": "skipped (--skip-optional-frontends)",
                    }
                    if args.skip_optional_frontends
                    else bench_jax_jaxpr_lowering(
                        batch=32, width=32, n_iters=5, cache_dir=cdir
                    )
                ),
            ]
        else:
            benchmarks = [
                bench_qc_contraction(n_ao=48, n_aux=160, n_iters=20, cache_dir=cdir),
                bench_dynamic_mlip(
                    n_atoms=2048,
                    avg_deg=24,
                    n_iters=20,
                    cache_dir=cdir,
                    skip_optional_frontends=args.skip_optional_frontends,
                    _traced_out=traced_mlip_cache,
                ),
                (
                    {
                        "name": "torch_compile_mlp_B256_W128",
                        "domain": "pytorch_fx",
                        "available": False,
                        "reason": "skipped (--skip-optional-frontends)",
                    }
                    if args.skip_optional_frontends
                    else bench_torch_compile_mlp(
                        batch=256, width=128, n_iters=20, cache_dir=cdir
                    )
                ),
                (
                    {
                        "name": "jax_jaxpr_mlp_B256_W128",
                        "domain": "jax_jaxpr",
                        "available": False,
                        "reason": "skipped (--skip-optional-frontends)",
                    }
                    if args.skip_optional_frontends
                    else bench_jax_jaxpr_lowering(
                        batch=256, width=128, n_iters=20, cache_dir=cdir
                    )
                ),
            ]

    traced_ref, opt_ref = traced_mlip_cache[0] if traced_mlip_cache else (None, None)
    compiler_metrics = collect_structural_compiler_metrics(
        traced=traced_ref,
        opt_prog=opt_ref,
    )

    report: dict[str, Any] = {
        "schema_version": 2,
        "mode": "quick" if args.quick else "full",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        },
        "compiler_metrics": compiler_metrics,
        "benchmarks": benchmarks,
    }
    text = json.dumps(report, indent=2)
    if args.json_out is not None:
        _write_json(args.json_out, report)
    if args.record_baseline is not None:
        _write_json(args.record_baseline, report)
    print(text)

    if args.compare_baseline is not None:
        failures = _check_against_baseline(
            report,
            args.compare_baseline,
            args.max_regression_ratio,
            check_structural_only=args.check_structural_only,
        )
        if failures:
            for msg in failures:
                print(f"REGRESSION: {msg}", file=sys.stderr)
            raise SystemExit(1)


if __name__ == "__main__":
    main()
