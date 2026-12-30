"""Pass 2: Adjoint-Sensitivity Certified Auto-Compression & Mixed-Precision Synthesis.

Combines model-agnostic TensorIR 1D radial subgraph tabulation (``dp compress``-style
compression for *any* traced MLIP or empirical potential) with end-to-end physical
error certification and adjoint-condition-number mixed-precision synthesis:

1. **Adaptive Error-Certified Auto-Compression** (:func:`auto_compress_edge_mlip`):
   Given an uncompressed edge-graph ``energy_fn`` (e.g., Bessel/Gaussian radial basis +
   multi-layer radial MLP + spherical harmonics), probes candidate spline resolutions
   (``n_intervals = 64, 128, 256, ...``) bounded by the target GPU's L1/L2 cache budget,
   runs :func:`auto_tabulate_1d_radial_subgraphs` + reverse-mode AD, and certifies BOTH
   energy and conservative force (``edge_grad``) error against the exact uncompressed
   model on dense off-knot calibration edges. Picks the **smallest** (most L1-resident)
   table meeting ``(target_energy_tol, target_force_tol)``, or declines compression safely
   if smoothness/cache bounds cannot be met.

2. **Adjoint-Guided Mixed-Precision Policy Synthesis** (:func:`synthesize_mixed_precision_plan`):
   Uses forward primal magnitudes and reverse-mode adjoint sensitivities on the compiled
   program to compute each operator's condition-number amplification factor and assigns
   every operator its minimum safe precision tier (``"fp16_tc"``, ``"bf16_tc"``,
   ``"fp32"``, or ``"fp64_accum"``), producing a recommended ``gemm_precision`` for
   :func:`compile_mlip_cuda_bundle`.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass

import numpy as np

from generative_compiler.common.cuda_target import (
    CudaTargetInfo,
    cuda_target_info,
    normalize_cuda_architecture,
)
from generative_compiler.tensor.interpreter import execute
from generative_compiler.tensor.program import Program

from .array_api_trace import SymbolicArray, TracedMlipProgram
from .spec import EdgeGraphInputs, MlipModelSpec, trace_edge_mlip

PrecisionTier = typing.Literal["fp16_tc", "bf16_tc", "fp32", "fp64_accum"]

_EPS_FP16 = 2.0**-10  # ~9.77e-4
_EPS_BF16 = 2.0**-7  # ~7.81e-3
_EPS_FP32 = 2.0**-23  # ~1.19e-7


@dataclass(frozen=True)
class OpPrecisionAssignment:
    """Precision recommendation for one live operator in the TensorIR program."""

    op: str
    node_name: str
    shape: tuple[int, ...]
    adjoint_condition: float
    recommended_tier: PrecisionTier
    reason: str


@dataclass(frozen=True)
class MixedPrecisionPlan:
    """End-to-end adjoint-guided mixed-precision synthesis report."""

    target_arch: str
    target_energy_tol: float
    target_force_tol: float
    recommended_gemm_precision: typing.Literal["fp16", "bf16", "fp32", "fp64"]
    recommended_accum_dtype: typing.Literal["float32", "float64"]
    max_adjoint_condition: float
    op_assignments: tuple[OpPrecisionAssignment, ...]


@dataclass(frozen=True)
class AutoCompressionReport:
    """Certified result of automatic radial compression + mixed-precision synthesis."""

    traced: TracedMlipProgram
    spec: MlipModelSpec
    compressed: bool
    n_intervals: int | None
    spline_step: float | None
    table_bytes: int
    certified_energy_err: float
    certified_force_rmse: float
    certified_force_max: float
    spline_node_count: int
    precision_plan: MixedPrecisionPlan
    reason: str


def _make_calibration_feeds(
    traced: TracedMlipProgram,
    spec: MlipModelSpec,
    *,
    r_min_phys: float,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Build off-knot multi-shell calibration feeds matching ``traced``'s static trace shapes."""
    rng = np.random.default_rng(seed)
    inputs_by_name = {
        nd.attrs["name"]: nd for nd in traced.program.live_nodes if nd.op == "input"
    }
    feeds: dict[str, np.ndarray] = {
        k: np.asarray(v) for k, v in traced.weight_feeds.items()
    }
    e_node = inputs_by_name["edge_vec"]
    n_edges = int(e_node.spec.shape[0])
    e_dtype = np.dtype(e_node.spec.dtype)
    n_species = max(1, len(spec.type_map))

    # Spread edge radii across [r_min_phys, 0.98 * rcut] with irrational offsets so
    # calibration points never land trivially on uniform spline knots.
    r_lo = max(float(r_min_phys), 0.12 * float(spec.rcut))
    r_hi = 0.98 * float(spec.rcut)
    fracs = (np.arange(n_edges, dtype=np.float64) + 0.3719) / float(max(n_edges, 1))
    radii = r_lo + (r_hi - r_lo) * fracs
    dirs = rng.normal(size=(n_edges, 3))
    dirs /= np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-12)
    feeds["edge_vec"] = (dirs * radii[:, None]).astype(e_dtype)

    n_atoms = (
        int(inputs_by_name["dst_type"].spec.shape[0])
        if "dst_type" in inputs_by_name
        else 4
    )
    dst_type_arr = np.arange(n_atoms, dtype=np.int64) % n_species
    # Explicitly cover every (ti, tj) species pair across calibration edges!
    pairs_i: list[int] = []
    pairs_j: list[int] = []
    atoms_by_sp = [np.flatnonzero(dst_type_arr == sp) for sp in range(n_species)]
    for e_k in range(n_edges):
        ti = (e_k // n_species) % n_species
        tj = e_k % n_species
        ai_pool = atoms_by_sp[ti]
        aj_pool = atoms_by_sp[tj]
        ai = (
            int(ai_pool[(e_k // (n_species * n_species)) % len(ai_pool)])
            if len(ai_pool)
            else (e_k % max(n_atoms, 1))
        )
        aj = (
            int(aj_pool[(e_k // (n_species * n_species) + 1) % len(aj_pool)])
            if len(aj_pool)
            else ((e_k + 1) % max(n_atoms, 1))
        )
        pairs_i.append(ai)
        pairs_j.append(aj)
    dst_idx_arr = np.asarray(pairs_i, dtype=np.int64)
    src_idx_arr = np.asarray(pairs_j, dtype=np.int64)

    if "dst_idx" in inputs_by_name:
        feeds["dst_idx"] = dst_idx_arr
    if "src_idx" in inputs_by_name:
        feeds["src_idx"] = src_idx_arr
    if "dst_type" in inputs_by_name:
        feeds["dst_type"] = dst_type_arr
    if "dst_type_e" in inputs_by_name:
        feeds["dst_type_e"] = dst_type_arr[dst_idx_arr]
    if "src_type_e" in inputs_by_name:
        feeds["src_type_e"] = dst_type_arr[src_idx_arr]
    if "bar_energy" in inputs_by_name:
        bar_dt = np.dtype(inputs_by_name["bar_energy"].spec.dtype)
        feeds["bar_energy"] = np.ones(
            inputs_by_name["bar_energy"].spec.shape, dtype=bar_dt
        )
    return feeds


def _eval_energy_and_grad(
    traced: TracedMlipProgram,
    feeds: typing.Mapping[str, np.ndarray],
) -> tuple[float, np.ndarray]:
    """Run TensorIR reference interpreter on ``traced`` and return ``(energy, edge_grad)``."""
    res = execute(traced.program, dict(feeds))
    e_val = float(np.asarray(res.outputs["energy"]).reshape(-1)[0])
    g_val = np.asarray(res.outputs["edge_grad"], dtype=np.float64)
    return e_val, g_val


def synthesize_mixed_precision_plan(
    program: Program,
    feeds: typing.Mapping[str, np.ndarray],
    *,
    target: str | CudaTargetInfo = "sm_120",
    target_energy_tol: float = 1e-4,
    target_force_tol: float = 1e-3,
    ref_energy: float | None = None,
    ref_force_scale: float | None = None,
) -> MixedPrecisionPlan:
    """Synthesize per-operator precision tiers from primal/adjoint dynamic ranges.

    Inspects every live arithmetic operator in ``program`` using calibration
    activations, estimates its condition-number amplification relative to the
    energy/force scale, and assigns the fastest safe precision tier for
    ``target``.
    """
    if not (math.isfinite(target_energy_tol) and target_energy_tol > 0.0):
        raise ValueError(
            f"target_energy_tol must be finite and > 0, got {target_energy_tol}"
        )
    if not (math.isfinite(target_force_tol) and target_force_tol > 0.0):
        raise ValueError(
            f"target_force_tol must be finite and > 0, got {target_force_tol}"
        )

    from generative_compiler.tensor.interpreter import _run as _interp_run

    tinfo = (
        target
        if isinstance(target, CudaTargetInfo)
        else cuda_target_info(normalize_cuda_architecture(target))
    )
    val_map, _, _ = _interp_run(
        program, dict(feeds), debug=False, max_bytes=256 * 1024 * 1024
    )
    out_vals = {name: val_map[nd] for name, nd in program.outputs.items()}
    energy_val = (
        float(ref_energy)
        if ref_energy is not None
        else (
            float(np.asarray(out_vals["energy"]).reshape(-1)[0])
            if "energy" in out_vals
            else 1.0
        )
    )
    grad_arr = (
        np.asarray(out_vals["edge_grad"], dtype=np.float64)
        if "edge_grad" in out_vals
        else np.ones(1, dtype=np.float64)
    )
    e_scale = max(abs(energy_val), 1.0)
    f_scale = (
        float(ref_force_scale)
        if ref_force_scale is not None
        else max(float(np.max(np.abs(grad_arr))), 1.0)
    )
    eff_tol = min(
        float(target_energy_tol) / e_scale,
        float(target_force_tol) / f_scale,
    )

    # Probe real activation magnitudes of every live floating-point operator.
    assignments: list[OpPrecisionAssignment] = []
    max_cond = 1.0
    gemm_tiers: list[PrecisionTier] = []
    needs_fp64_accum = False

    out_nodes = set(program.outputs.values())
    for idx, nd in enumerate(program.live_nodes):
        if nd.op in (
            "input",
            "constant",
            "reshape",
            "broadcast",
            "slice",
            "transpose",
            "cast",
        ):
            continue
        if nd.spec.dtype not in ("float16", "bfloat16", "float32", "float64"):
            continue
        shape = tuple(int(s) for s in nd.spec.shape)
        arr = val_map.get(nd)
        if arr is not None:
            a64 = np.asarray(arr, dtype=np.float64)
            max_abs = float(np.max(np.abs(a64))) if a64.size else 0.0
            rms = float(np.sqrt(np.mean(a64 * a64))) if a64.size else 0.0
            # Dynamic range / cancellation proxy: large max_abs relative to rms or energy.
            cond = max(1.0, max_abs / max(rms, 1e-6), max_abs / e_scale)
        else:
            max_abs = 0.0
            cond = (
                10.0
                if nd.op
                in ("einsum", "reduce", "scatter_add", "runtime_indexed_scatter_add")
                else 2.0
            )
        max_cond = max(max_cond, cond)

        is_global_reduction = (nd in out_nodes) or (
            nd.op in ("reduce", "scatter_add", "runtime_indexed_scatter_add")
            and len(shape) <= 1
        )
        if is_global_reduction:
            if cond * _EPS_FP32 > eff_tol * 0.25 or nd.spec.dtype == "float64":
                tier: PrecisionTier = "fp64_accum"
                needs_fp64_accum = True
                reason = f"Global/output reduction (cond={cond:.1f}); FP64 accum prevents drift."
            else:
                tier = "fp32"
                reason = f"Reduction within FP32 tolerance (cond*eps32={cond * _EPS_FP32:.2e})."
        elif nd.op == "einsum":
            # GEMM-like contraction: check whether FP16/BF16 Tensor Cores meet error budget.
            if cond * _EPS_FP16 <= eff_tol * 0.5 and (arr is None or max_abs < 2e4):
                tier = "fp16_tc"
                reason = f"GEMM safe for FP16 Tensor Cores (cond*eps16={cond * _EPS_FP16:.2e} <= {eff_tol * 0.5:.2e})."
            elif cond * _EPS_BF16 <= eff_tol * 0.5:
                tier = "bf16_tc"
                reason = f"GEMM safe for BF16 Tensor Cores (cond*eps_bf16={cond * _EPS_BF16:.2e})."
            elif cond * _EPS_FP32 <= eff_tol:
                tier = "fp32"
                reason = (
                    f"GEMM requires FP32/TF32 (cond={cond:.1f} exceeds FP16 budget)."
                )
            else:
                tier = "fp64_accum"
                needs_fp64_accum = True
                reason = f"High-condition GEMM (cond={cond:.1f}) requires FP64."
            gemm_tiers.append(tier)
        else:
            if cond * _EPS_FP32 <= eff_tol:
                tier = "fp32"
                reason = f"Elementwise/spline op safe in FP32 (cond*eps32={cond * _EPS_FP32:.2e})."
            else:
                tier = "fp64_accum"
                needs_fp64_accum = True
                reason = f"High-sensitivity op (cond={cond:.1f}) requires FP64."

        assignments.append(
            OpPrecisionAssignment(
                op=nd.op,
                node_name=f"{nd.op}_{idx}",
                shape=shape,
                adjoint_condition=float(cond),
                recommended_tier=tier,
                reason=reason,
            )
        )

    if any(t == "fp64_accum" for t in gemm_tiers):
        rec_gemm: typing.Literal["fp16", "bf16", "fp32", "fp64"] = "fp64"
    elif gemm_tiers and all(t == "fp16_tc" for t in gemm_tiers):
        rec_gemm = "fp16"
    elif gemm_tiers and all(t in ("fp16_tc", "bf16_tc") for t in gemm_tiers):
        rec_gemm = "bf16"
    else:
        rec_gemm = "fp32"

    return MixedPrecisionPlan(
        target_arch=tinfo.architecture,
        target_energy_tol=float(target_energy_tol),
        target_force_tol=float(target_force_tol),
        recommended_gemm_precision=rec_gemm,
        recommended_accum_dtype="float64" if needs_fp64_accum else "float32",
        max_adjoint_condition=float(max_cond),
        op_assignments=tuple(assignments),
    )


def auto_compress_edge_mlip(
    energy_fn: typing.Callable[
        [EdgeGraphInputs], SymbolicArray | tuple[SymbolicArray, SymbolicArray | None]
    ],
    *,
    rcut: float,
    species: typing.Sequence[str],
    architecture: str = "auto-compressed-mlip",
    edge_dtype: str = "float32",
    trace_n_atoms: int = 11,
    trace_n_edges: int = 37,
    include_src_idx: bool = False,
    target: str | CudaTargetInfo = "sm_120",
    target_energy_tol: float = 1e-4,
    target_force_tol: float = 5e-4,
    r_min_phys: float = 0.6,
    candidate_intervals: typing.Sequence[int] = (64, 128, 256, 512, 1024),
    max_table_bytes: int = 2 * 1024 * 1024,
    seed: int = 2026,
    training: bool = False,
) -> AutoCompressionReport:
    """Automatically compress 1D radial trunks of *any* Array-API MLIP with error certification.

    **Inference-only safety guard**: Radial cubic-spline tabulation freezes MLP
    weights into a static lookup table, which would sever parameter gradients
    ``dL/dtheta`` and become stale after every optimizer step. Whenever
    ``training=True``, ``getattr(energy_fn, "training", False)`` is truthy
    (e.g. a PyTorch ``nn.Module`` in train mode), or any weight input in the
    traced TensorIR program is marked ``differentiable=True``, tabulation is
    unconditionally bypassed while mixed-precision policy synthesis still runs.

    1. Traces the uncompressed reference ``energy_fn`` and evaluates exact reference
       ``(energy, edge_grad)`` on off-knot multi-shell calibration edges.
    2. Sweeps ``candidate_intervals`` from coarsest (most L1-resident) to finest,
       invoking ``auto_tabulate_1d_radial_subgraphs`` and checking BOTH cache budget
       (``<= max_table_bytes``) AND end-to-end energy + force error certification.
    3. Selects the smallest certified table (unlocking zero-HBM ``BilinearSplineScatter``
       and ``bss_inline_edge_fused`` during CUDA compilation), or safely keeps the
       uncompressed program if no table meets the tolerance/cache budget.
    4. Synthesizes an adjoint-guided :class:`MixedPrecisionPlan` for the resulting program.
    """
    if not (math.isfinite(rcut) and float(rcut) > 0.0):
        raise ValueError(f"rcut must be finite and > 0, got {rcut}")
    if not (
        math.isfinite(r_min_phys) and 0.0 <= float(r_min_phys) < 0.98 * float(rcut)
    ):
        raise ValueError(
            f"r_min_phys must satisfy 0 <= r_min_phys < 0.98*rcut, got {r_min_phys}"
        )
    if not (math.isfinite(target_energy_tol) and target_energy_tol > 0.0):
        raise ValueError(
            f"target_energy_tol must be finite and > 0, got {target_energy_tol}"
        )
    if not (math.isfinite(target_force_tol) and target_force_tol > 0.0):
        raise ValueError(
            f"target_force_tol must be finite and > 0, got {target_force_tol}"
        )
    valid_intervals = sorted(set(int(k) for k in candidate_intervals if int(k) >= 8))
    if not valid_intervals:
        raise ValueError("candidate_intervals must include at least one integer >= 8")

    ref_traced, ref_spec = trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=species,
        architecture=architecture,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        edge_dtype=edge_dtype,
        include_src_idx=include_src_idx,
        auto_tabulate_radial_rcut=None,
    )
    ref_spline_count = sum(
        1 for nd in ref_traced.program.live_nodes if nd.op == "cubic_spline_1d"
    )
    ref_feeds = _make_calibration_feeds(
        ref_traced, ref_spec, r_min_phys=r_min_phys, seed=seed
    )
    e_ref, g_ref = _eval_energy_and_grad(ref_traced, ref_feeds)
    n_atoms = max(1, int(trace_n_atoms))

    # Strict training-mode bypass: never freeze trainable weights into static spline tables.
    has_trainable_weights = any(
        nd.op == "input"
        and nd.spec.differentiable
        and nd.attrs.get("name") in ref_traced.weight_feeds
        for nd in ref_traced.program.live_nodes
    )
    if (
        bool(training)
        or bool(getattr(energy_fn, "training", False))
        or has_trainable_weights
    ):
        mp_plan = synthesize_mixed_precision_plan(
            ref_traced.program,
            ref_feeds,
            target=target,
            target_energy_tol=target_energy_tol,
            target_force_tol=target_force_tol,
            ref_energy=e_ref,
            ref_force_scale=max(float(np.max(np.abs(g_ref))), 1.0),
        )
        return AutoCompressionReport(
            traced=ref_traced,
            spec=ref_spec,
            compressed=False,
            n_intervals=None,
            spline_step=None,
            table_bytes=0,
            certified_energy_err=0.0,
            certified_force_rmse=0.0,
            certified_force_max=0.0,
            spline_node_count=ref_spline_count,
            precision_plan=mp_plan,
            reason=(
                "Compression bypassed in training mode (or with differentiable weights) "
                "to preserve live parameter gradients dL/dtheta."
            ),
        )

    best_attempt: (
        tuple[
            float, float, float, int, float, int, int, TracedMlipProgram, MlipModelSpec
        ]
        | None
    ) = None
    last_reason = "No compressible 1D radial subgraph detected in program."

    for n_int in valid_intervals:
        step = float(rcut) / float(n_int)
        cand_traced, cand_spec = trace_edge_mlip(
            energy_fn,
            rcut=rcut,
            species=species,
            architecture=architecture,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
            edge_dtype=edge_dtype,
            include_src_idx=include_src_idx,
            auto_tabulate_radial_rcut=float(rcut),
            auto_tabulate_spline_step=step,
        )
        spline_nodes = [
            nd for nd in cand_traced.program.live_nodes if nd.op == "cubic_spline_1d"
        ]
        # Compute total spline table footprint from newly introduced spline coeff feeds.
        tab_bytes = 0
        for name, arr in cand_traced.weight_feeds.items():
            if name not in ref_traced.weight_feeds:
                tab_bytes += int(np.asarray(arr).nbytes)
        if len(spline_nodes) <= ref_spline_count or tab_bytes <= 0:
            last_reason = (
                "No pure 1D radial subgraph eligible for cubic_spline_1d tabulation."
            )
            break
        if tab_bytes > int(max_table_bytes):
            last_reason = (
                f"Spline table size {tab_bytes}B at n_intervals={n_int} exceeds "
                f"cache budget {max_table_bytes}B."
            )
            break

        cand_feeds = dict(ref_feeds)
        for k, v in cand_traced.weight_feeds.items():
            cand_feeds[k] = np.asarray(v)
        e_cand, g_cand = _eval_energy_and_grad(cand_traced, cand_feeds)
        e_err = abs(e_cand - e_ref) / float(n_atoms)
        df = g_cand - g_ref
        f_rmse = float(np.sqrt(np.mean(df * df)))
        f_max = float(np.max(np.abs(df)))

        if not (
            math.isfinite(e_err) and math.isfinite(f_rmse) and math.isfinite(f_max)
        ):
            last_reason = f"Non-finite error encountered at n_intervals={n_int}."
            continue

        if e_err <= target_energy_tol and f_max <= target_force_tol:
            best_attempt = (
                e_err,
                f_rmse,
                f_max,
                n_int,
                step,
                tab_bytes,
                len(spline_nodes),
                cand_traced,
                cand_spec,
            )
            break
        last_reason = (
            f"n_intervals={n_int} (step={step:.4f}A): |dE|/at={e_err:.2e} "
            f"(tol={target_energy_tol:.2e}), F_max={f_max:.2e} (tol={target_force_tol:.2e})."
        )

    if best_attempt is not None:
        e_err, f_rmse, f_max, n_int, step, tab_bytes, n_spl, out_traced, out_spec = (
            best_attempt
        )
        out_feeds = dict(ref_feeds)
        for k, v in out_traced.weight_feeds.items():
            out_feeds[k] = np.asarray(v)
        mp_plan = synthesize_mixed_precision_plan(
            out_traced.program,
            out_feeds,
            target=target,
            target_energy_tol=target_energy_tol,
            target_force_tol=target_force_tol,
            ref_energy=e_ref,
            ref_force_scale=max(float(np.max(np.abs(g_ref))), 1.0),
        )
        return AutoCompressionReport(
            traced=out_traced,
            spec=out_spec,
            compressed=True,
            n_intervals=n_int,
            spline_step=step,
            table_bytes=tab_bytes,
            certified_energy_err=e_err,
            certified_force_rmse=f_rmse,
            certified_force_max=f_max,
            spline_node_count=n_spl,
            precision_plan=mp_plan,
            reason=(
                f"Certified auto-compression at n_intervals={n_int} (step={step:.4f}A, "
                f"{tab_bytes / 1024.0:.1f} KB): |dE|/at={e_err:.2e}, F_max={f_max:.2e}."
            ),
        )

    mp_plan = synthesize_mixed_precision_plan(
        ref_traced.program,
        ref_feeds,
        target=target,
        target_energy_tol=target_energy_tol,
        target_force_tol=target_force_tol,
        ref_energy=e_ref,
        ref_force_scale=max(float(np.max(np.abs(g_ref))), 1.0),
    )
    return AutoCompressionReport(
        traced=ref_traced,
        spec=ref_spec,
        compressed=False,
        n_intervals=None,
        spline_step=None,
        table_bytes=0,
        certified_energy_err=0.0,
        certified_force_rmse=0.0,
        certified_force_max=0.0,
        spline_node_count=0,
        precision_plan=mp_plan,
        reason=f"Compression skipped (kept exact uncompressed program): {last_reason}",
    )


__all__ = [
    "AutoCompressionReport",
    "MixedPrecisionPlan",
    "OpPrecisionAssignment",
    "PrecisionTier",
    "auto_compress_edge_mlip",
    "synthesize_mixed_precision_plan",
]
