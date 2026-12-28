"""DeePMD and MLIP compiler optimizations: radial tabulation, shared force/virial AD,
3D Morton spatial reordering, zero-padding CSR neighbor packing, flash neighbor
attention, conservative mixed-precision policies, and dual-stream short/long fusion.

All TensorIR transformations in this module emit standard dynamic-extent TensorIR
programs that lower directly through the existing CPU/CUDA dynamic emitters
(including ``cuda_dynamic_bss_inline_edge``, ``cuda_dynamic_mlp_fusion``, and
multi-stream ``cuda_dag_schedule``) without introducing new IR primitives.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Node,
    Program,
    TensorSpec,
    add,
    broadcast,
    cast,
    constant,
    cubic_spline_1d,
    divide,
    einsum,
    execute,
    exp,
    input_tensor,
    linearize,
    multiply,
    optimize,
    runtime_indexed_max,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    stop_gradient,
    transpose_program,
)

if typing.TYPE_CHECKING:
    from collections.abc import Mapping


# ---------------------------------------------------------------------------
# 1. Compile-time Automatic Radial MLP Tabulation (C^1 Cubic Hermite Spline)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TabulatedRadialResult:
    """Result of compiling a smooth 1D radial MLP into a ``cubic_spline_1d`` table."""

    program: Program
    coeffs: np.ndarray
    x_min: float
    x_max: float
    inv_step: float
    max_abs_value_error: float
    max_abs_deriv_error: float
    coeffs_input_name: str


def fit_hermite_cubic_table(
    values: np.ndarray,
    derivs: np.ndarray,
    step: float,
) -> np.ndarray:
    """Build exact C^1 cubic Hermite interval coefficients ``(M, W, 4)``.

    Given samples ``values`` of shape ``(M + 1, W)`` and derivatives ``derivs``
    of shape ``(M + 1, W)`` on a uniform grid with spacing ``step``, returns
    ``coeffs`` of shape ``(M, W, 4)`` storing ``(a0, a1, a2, a3)`` such that
    ``P_m(dt) = a0 + dt * (a1 + dt * (a2 + dt * a3))`` for ``dt in [0, 1]``
    matches both function value and first derivative at interval endpoints.
    """
    y0 = np.asarray(values[:-1], dtype=np.float64)
    y1 = np.asarray(values[1:], dtype=np.float64)
    m0 = np.asarray(derivs[:-1], dtype=np.float64) * float(step)
    m1 = np.asarray(derivs[1:], dtype=np.float64) * float(step)
    a0 = y0
    a1 = m0
    a2 = 3.0 * (y1 - y0) - 2.0 * m0 - m1
    a3 = 2.0 * (y0 - y1) + m0 + m1
    return np.stack([a0, a1, a2, a3], axis=-1)


def tabulate_radial_mlp_program(
    program: Program,
    *,
    radial_input: str,
    target_output: str,
    x_min: float,
    x_max: float,
    n_intervals: int,
    weight_feeds: Mapping[str, typing.Any] | None = None,
    coeffs_input_name: str = "tabulated_radial_coeffs",
    max_value_tol: float | None = None,
    max_deriv_tol: float | None = None,
) -> TabulatedRadialResult:
    """Compile a smooth 1D radial MLP ``Program`` into a C^1 ``cubic_spline_1d`` program.

    Evaluates the original TensorIR radial program and its exact analytical
    first derivative (via :func:`linearize`) across ``n_intervals + 1`` uniform
    grid knots, fits exact C^1 cubic Hermite coefficients ``(M, W, 4)``, verifies
    midpoint value and derivative error against the original MLP, and emits a
    tabulated :class:`Program` ready for ``cubic_spline_1d`` / BSS edge fusion.
    """
    if n_intervals < 1:
        raise ValueError("n_intervals must be >= 1")
    if not (x_max > x_min):
        raise ValueError(f"Require x_max > x_min, got [{x_min}, {x_max}]")

    in_node = next(
        (
            nd
            for nd in program.live_nodes
            if nd.op == "input" and nd.attrs["name"] == radial_input
        ),
        None,
    )
    if in_node is None:
        raise KeyError(f"Radial input {radial_input!r} not found in program")
    out_node = program.outputs[target_output]
    if len(out_node.spec.shape) != len(in_node.spec.shape) + 1:
        raise ValueError(
            "tabulate_radial_mlp_program expects target_output shape (*lead, W) "
            f"for radial_input shape {in_node.spec.shape}, got {out_node.spec.shape}"
        )
    dtype = out_node.spec.dtype
    width = int(out_node.spec.shape[-1])
    batch_len = int(math.prod(in_node.spec.shape)) if in_node.spec.shape else 1

    # Enable differentiation on the radial input for exact analytical knot slopes.
    from generative_compiler.tensor import ad_program as _adp

    diff_in = input_tensor(
        radial_input,
        TensorSpec(
            in_node.spec.indices,
            dtype=in_node.spec.dtype,
            role="parameter",
            differentiable=True,
        ),
    )
    diff_prog = _adp._rebuild(program, {in_node: diff_in})
    jvp = linearize(
        diff_prog,
        (radial_input,),
        outputs=(target_output,),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    d_in_name = f"d_{radial_input}"
    d_out_name = f"d_{target_output}"

    # Sample knots and midpoints in batches matching in_node's static trace shape.
    step = (x_max - x_min) / float(n_intervals)
    inv_step_frac = Fraction(n_intervals, 1) / Fraction(str(x_max - x_min))
    lower_frac = Fraction(str(x_min))

    knots = np.linspace(x_min, x_max, n_intervals + 1, dtype=np.float64)
    mids = x_min + (np.arange(n_intervals, dtype=np.float64) + 0.5) * step
    base_feeds = {k: np.asarray(v) for k, v in (weight_feeds or {}).items()}

    def _eval_batch_1d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_pts = len(pts)
        vals = np.empty((n_pts, width), dtype=np.float64)
        slopes = np.empty((n_pts, width), dtype=np.float64)
        ones_t = np.ones(in_node.spec.shape, dtype=np.dtype(in_node.spec.dtype))
        for start in range(0, n_pts, batch_len):
            end = min(start + batch_len, n_pts)
            chunk = np.empty(batch_len, dtype=np.dtype(in_node.spec.dtype))
            chunk[: end - start] = pts[start:end]
            chunk[end - start :] = pts[end - 1]
            x_arr = chunk.reshape(in_node.spec.shape)
            p_out = execute(program, {**base_feeds, radial_input: x_arr}).outputs[target_output]
            j_out = execute(
                jvp.program, {**base_feeds, radial_input: x_arr, d_in_name: ones_t}
            ).outputs[d_out_name]
            vals[start:end] = np.asarray(p_out, dtype=np.float64).reshape(batch_len, width)[
                : end - start
            ]
            slopes[start:end] = np.asarray(j_out, dtype=np.float64).reshape(batch_len, width)[
                : end - start
            ]
        return vals, slopes

    knot_vals, knot_slopes = _eval_batch_1d(knots)
    coeffs64 = fit_hermite_cubic_table(knot_vals, knot_slopes, step)
    coeffs = np.asarray(coeffs64, dtype=np.dtype(dtype))

    # Measure midpoint error using the actual emitted coefficient precision.
    mid_vals, mid_slopes = _eval_batch_1d(mids)
    coeffs_eval = np.asarray(coeffs, dtype=np.float64)
    dt = 0.5
    spline_mid_v = (
        coeffs_eval[:, :, 0]
        + dt * (coeffs_eval[:, :, 1] + dt * (coeffs_eval[:, :, 2] + dt * coeffs_eval[:, :, 3]))
    )
    spline_mid_d = (
        coeffs_eval[:, :, 1] + dt * (2.0 * coeffs_eval[:, :, 2] + 3.0 * dt * coeffs_eval[:, :, 3])
    ) / step
    max_val_err = float(np.max(np.abs(spline_mid_v - mid_vals)))
    max_der_err = float(np.max(np.abs(spline_mid_d - mid_slopes)))
    if max_value_tol is not None and max_val_err > max_value_tol:
        raise ValueError(
            f"Tabulated value error {max_val_err:.3e} exceeds tolerance {max_value_tol:.3e}; "
            "increase n_intervals"
        )
    if max_deriv_tol is not None and max_der_err > max_deriv_tol:
        raise ValueError(
            f"Tabulated derivative error {max_der_err:.3e} exceeds tolerance {max_deriv_tol:.3e}; "
            "increase n_intervals"
        )

    # Emit tabulated Program using cubic_spline_1d.
    m_idx = Index("m", IndexSpace("spline_intervals", "matrix", n_intervals))
    w_idx = Index("w", IndexSpace("spline_width", "matrix", width))
    c_idx = Index("c", IndexSpace("spline_poly", "matrix", 4))
    x_new = input_tensor(radial_input, in_node.spec)
    coeffs_in = input_tensor(
        coeffs_input_name,
        TensorSpec((m_idx, w_idx, c_idx), dtype=dtype, role="input"),
    )
    y_tab = cubic_spline_1d(x_new, coeffs_in, lower_frac, inv_step_frac, deriv=0)
    tab_prog = Program({target_output: y_tab})
    return TabulatedRadialResult(
        program=tab_prog,
        coeffs=coeffs,
        x_min=float(x_min),
        x_max=float(x_max),
        inv_step=float(inv_step_frac),
        max_abs_value_error=max_val_err,
        max_abs_deriv_error=max_der_err,
        coeffs_input_name=coeffs_input_name,
    )


# ---------------------------------------------------------------------------
# 2. Single-Pass Shared Force & Virial Backward Program (Half/Full Neighbor List)
# ---------------------------------------------------------------------------


def build_mlip_energy_force_virial_program(
    edge_energy_program: Program,
    *,
    edge_vec_name: str = "dr",
    src_index_name: str = "edge_src",
    dst_index_name: str = "edge_dst",
    energy_output: str = "energy",
    n_atoms_index: Index,
    half_neighbor_list: bool = True,
    virial_dtype: str | None = None,
    include_atom_virial: bool = False,
) -> Program:
    """Fuse energy, atomic forces, and 3x3 virial into a SINGLE backward pass.

    Given an edge-vector energy program ``E(dr)`` where ``dr[e] = R[dst[e]] - R[src[e]]``
    has shape ``(E, 3)``:
    - Computes ``g_e = dE / d(dr_e)`` via one :func:`transpose_program`;
    - Atomic forces: ``F[dst[e]] -= g_e`` and ``F[src[e]] += g_e``;
    - Stress/Virial tensor: ``W_{ab} = -sum_e dr_{e,a} * g_{e,b}`` directly
      from the same ``g_e`` tensor — avoiding a second differentiation w.r.t.
      the cell matrix ``h``.

    By the chain rule, both half and full neighbor lists share prefactor ``1``
    whenever ``E(dr)`` already represents the total potential energy (including
    any ``1/2`` pair-counting factor or per-atom energy sum ``E = sum_i E_i``).
    """
    from generative_compiler.tensor import ad_program as _adp

    dr_node = next(
        (
            nd
            for nd in edge_energy_program.live_nodes
            if nd.op == "input" and nd.attrs["name"] == edge_vec_name
        ),
        None,
    )
    if dr_node is None:
        raise KeyError(f"Edge vector input {edge_vec_name!r} not found")
    if len(dr_node.spec.shape) != 2 or dr_node.spec.shape[1] != 3:
        raise ValueError(f"Expected edge vector shape (E, 3), got {dr_node.spec.shape}")

    e_idx, xyz_idx = dr_node.spec.indices
    dtype = dr_node.spec.dtype
    out_dt = virial_dtype or dtype

    diff_dr = input_tensor(
        edge_vec_name,
        TensorSpec((e_idx, xyz_idx), dtype=dtype, role="parameter", differentiable=True),
    )
    diff_prog = _adp._rebuild(edge_energy_program, {dr_node: diff_dr})
    vjp = transpose_program(
        diff_prog,
        (energy_output,),
        inputs=(edge_vec_name,),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    bar_in_name = next(iter(vjp.input_map))
    g_out_name = next(k for k, v in vjp.output_map.items() if v == edge_vec_name)

    # Replace scalar cotangent input bar_energy with exact constant 1.
    bar_node = next(
        nd for nd in vjp.program.live_nodes if nd.op == "input" and nd.attrs["name"] == bar_in_name
    )
    one_s = constant(1, TensorSpec(dtype=bar_node.spec.dtype, role="constant"))
    g_prog = _adp._rebuild(vjp.program, {bar_node: one_s})
    g_dr = g_prog.outputs[g_out_name]  # dE / d(dr_e), shape (E, 3)

    # Share the primal energy node with the exact same input graph.
    # By the chain rule, dE/dR and -dE/d(strain) always have prefactor 1 for any
    # E(dr) that represents the total energy (half or full neighbor list).
    _ = half_neighbor_list
    e_node = diff_prog.outputs[energy_output]
    scale = Fraction(1, 1)

    src_in = input_tensor(src_index_name, TensorSpec((e_idx,), dtype="int64", role="input"))
    dst_in = input_tensor(dst_index_name, TensorSpec((e_idx,), dtype="int64", role="input"))

    # f_dst = -scale * g_dr, f_src = +scale * g_dr
    zero_e = constant(0, TensorSpec(dtype=dtype, role="constant"))
    zero_eb = broadcast(zero_e, (e_idx, xyz_idx), ())
    f_src = add(zero_eb, g_dr, coefficients=(0, scale))
    f_dst = add(zero_eb, g_dr, coefficients=(0, -scale))
    forces_src = runtime_indexed_scatter_add(f_src, ((0, src_in),), (n_atoms_index, xyz_idx))
    forces_dst = runtime_indexed_scatter_add(f_dst, ((0, dst_in),), (n_atoms_index, xyz_idx))
    forces = add(forces_src, forces_dst)

    # Virial W_{ab} = -scale * sum_e dr_{e,a} * g_{e,b}
    dr_w = diff_dr if out_dt == dtype else cast(diff_dr, out_dt)
    g_w = g_dr if out_dt == dtype else cast(g_dr, out_dt)
    virial = einsum("ea,eb->ab", dr_w, g_w, coefficient=-scale)

    energy_out = e_node if out_dt == e_node.spec.dtype else cast(e_node, out_dt)
    outputs: dict[str, Node] = {"energy": energy_out, "forces": forces, "virial": virial}
    if include_atom_virial:
        # Per-atom virial W_{i,ab} = sum_{e incident to i} (-0.5 * scale) * dr_{e,a} * g_{e,b}.
        # Guarantees exact conservation: sum_i atom_virial[i] == virial.
        half_w_edge = einsum("ea,eb->eab", dr_w, g_w, coefficient=-scale / 2)
        xyz_b = Index("c2", xyz_idx.space)
        av_src = runtime_indexed_scatter_add(
            half_w_edge, ((0, src_in),), (n_atoms_index, xyz_idx, xyz_b)
        )
        av_dst = runtime_indexed_scatter_add(
            half_w_edge, ((0, dst_in),), (n_atoms_index, xyz_idx, xyz_b)
        )
        outputs["atom_virial"] = add(av_src, av_dst)
    return optimize(Program(outputs))


# ---------------------------------------------------------------------------
# 3. 3D Morton (Z-Order) Spatial Reordering & Zero-Padding CSR Neighbor List
# ---------------------------------------------------------------------------


def _part1by2_u32(n: np.ndarray) -> np.ndarray:
    """Spread 10-bit integers so two zero bits sit between every consecutive bit."""
    x = n.astype(np.uint32) & np.uint32(0x3FF)
    x = (x ^ (x << np.uint32(16))) & np.uint32(0xFF0000FF)
    x = (x ^ (x << np.uint32(8))) & np.uint32(0x0300F00F)
    x = (x ^ (x << np.uint32(4))) & np.uint32(0x030C30C3)
    x = (x ^ (x << np.uint32(2))) & np.uint32(0x09249249)
    return x


def morton_reorder_atoms(
    positions: np.ndarray,
    box: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reorder atoms along a 3D Morton (Z-order) space-filling curve for L2 cache locality.

    Returns ``(perm, inv_perm, sorted_positions)`` such that
    ``sorted_positions = positions[perm]`` and ``sorted_positions[inv_perm] == positions``.
    """
    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"Expected positions of shape (N, 3), got {pos.shape}")
    n = pos.shape[0]
    if n <= 1:
        idx = np.arange(n, dtype=np.int64)
        return idx, idx.copy(), pos.copy()

    if box is not None:
        box_arr = np.asarray(box, dtype=np.float64)
        if box_arr.shape == (3,):
            frac = np.mod(pos / np.where(box_arr > 0, box_arr, 1.0), 1.0)
        elif box_arr.shape == (3, 3):
            frac = np.mod(pos @ np.linalg.inv(box_arr), 1.0)
        else:
            raise ValueError(f"Expected box shape (3,) or (3, 3), got {box_arr.shape}")
    else:
        lo = pos.min(axis=0)
        span = np.maximum(pos.max(axis=0) - lo, 1e-12)
        frac = (pos - lo) / span

    grid = np.clip(np.floor(frac * 1023.0), 0, 1023).astype(np.uint32)
    codes = (
        _part1by2_u32(grid[:, 0])
        | (_part1by2_u32(grid[:, 1]) << np.uint32(1))
        | (_part1by2_u32(grid[:, 2]) << np.uint32(2))
    )
    perm = np.argsort(codes, kind="mergesort").astype(np.int64)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(n, dtype=np.int64)
    return perm, inv_perm, pos[perm]


@dataclass(frozen=True)
class CsrNeighborList:
    """Zero-padding CSR neighbor graph with optional species-pair buckets."""

    edge_src: np.ndarray
    edge_dst: np.ndarray
    edge_vec: np.ndarray
    edge_dist: np.ndarray
    csr_offsets: np.ndarray
    type_buckets: dict[tuple[int, int], np.ndarray] | None = None


def pack_csr_neighbors(
    positions: np.ndarray,
    cutoff: float,
    *,
    box: np.ndarray | None = None,
    types: np.ndarray | None = None,
    half_list: bool = True,
    type_bucketed: bool = False,
) -> CsrNeighborList:
    """Build a zero-padding CSR neighbor list with optional PBC and species-pair buckets.

    Eliminates DeePMD's padded ``(N, nnei_max)`` empty neighbor slots by packing
    only true edges within ``cutoff`` into contiguous CSR segments.
    """
    pos = np.asarray(positions, dtype=np.float64)
    n = pos.shape[0]
    if n == 0:
        return CsrNeighborList(
            edge_src=np.zeros((0,), dtype=np.int64),
            edge_dst=np.zeros((0,), dtype=np.int64),
            edge_vec=np.zeros((0, 3), dtype=np.float64),
            edge_dist=np.zeros((0,), dtype=np.float64),
            csr_offsets=np.zeros((1,), dtype=np.int64),
            type_buckets={} if type_bucketed else None,
        )

    diff = pos[None, :, :] - pos[:, None, :]  # dr[i, j] = r_j - r_i
    if box is not None:
        box_arr = np.asarray(box, dtype=np.float64)
        if box_arr.shape == (3,):
            diff -= np.round(diff / box_arr[None, None, :]) * box_arr[None, None, :]
        elif box_arr.shape == (3, 3):
            inv_h = np.linalg.inv(box_arr)
            frac = diff @ inv_h
            diff = (frac - np.round(frac)) @ box_arr
        else:
            raise ValueError(f"Expected box shape (3,) or (3, 3), got {box_arr.shape}")

    dist2 = np.sum(diff * diff, axis=-1)
    rc2 = float(cutoff) * float(cutoff)
    if half_list:
        i_idx, j_idx = np.where(np.triu(dist2 < rc2, k=1))
    else:
        mask = dist2 < rc2
        np.fill_diagonal(mask, False)
        i_idx, j_idx = np.where(mask)

    # Sort by source atom so edges form contiguous CSR segments per atom.
    order = np.lexsort((j_idx, i_idx))
    src = i_idx[order].astype(np.int64)
    dst = j_idx[order].astype(np.int64)
    vec = diff[src, dst]
    dist = np.sqrt(np.maximum(dist2[src, dst], 0.0))

    counts = np.bincount(src, minlength=n)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])

    buckets: dict[tuple[int, int], np.ndarray] | None = None
    if type_bucketed:
        if types is None:
            raise ValueError("type_bucketed=True requires atom `types` array")
        t_arr = np.asarray(types, dtype=np.int64)
        buckets = {}
        t_src = t_arr[src]
        t_dst = t_arr[dst]
        uniq = sorted(set(t_arr.tolist()))
        for ti in uniq:
            for tj in uniq:
                edge_ids = np.nonzero((t_src == ti) & (t_dst == tj))[0].astype(np.int64)
                if edge_ids.size > 0:
                    buckets[(ti, tj)] = edge_ids

    return CsrNeighborList(
        edge_src=src,
        edge_dst=dst,
        edge_vec=vec,
        edge_dist=dist,
        csr_offsets=offsets,
        type_buckets=buckets,
    )


# ---------------------------------------------------------------------------
# 4. Flash-Style Online-Softmax Neighbor Attention (O(E) Memory, Zero Padding)
# ---------------------------------------------------------------------------


def build_flash_neighbor_attention_program(
    *,
    n_atoms: int,
    n_edges: int,
    n_heads: int,
    head_dim: int,
    dtype: str = "float32",
) -> Program:
    """Build an O(E)-memory online-softmax CSR neighbor attention TensorIR Program.

    Computes multi-head neighbor attention (DPA-1 / DPA-2 / Equiformer):
        ``scores[e, h] = (q[src[e], h] · k[e, h]) / sqrt(head_dim)``
        ``alpha[e, h]  = softmax_{e in N(i)}(scores[e, h])``
        ``out[i, h, d] = sum_{e in N(i)} alpha[e, h] * v[e, h, d]``

    Uses ``runtime_indexed_max`` + ``runtime_segment_broadcast`` +
    ``runtime_segment_sum`` over contiguous CSR neighbor segments, never
    materializing padded ``(N, H, nnei, nnei)`` tensors. Fully differentiable
    via :func:`transpose_program` / :func:`linearize` and directly compilable
    for dynamic ``(N, E)`` on CPU and CUDA.
    """
    n_idx = Index("n", IndexSpace("atoms", "atom", n_atoms))
    e_idx = Index("e", IndexSpace("edges", "pair", n_edges))
    h_idx = Index("h", IndexSpace("heads", "matrix", n_heads))
    d_idx = Index("d", IndexSpace("dim", "matrix", head_dim))

    q_edge = input_tensor(
        "q_edge",
        TensorSpec((e_idx, h_idx, d_idx), dtype=dtype, role="parameter", differentiable=True),
    )
    k_edge = input_tensor(
        "k_edge",
        TensorSpec((e_idx, h_idx, d_idx), dtype=dtype, role="parameter", differentiable=True),
    )
    v_edge = input_tensor(
        "v_edge",
        TensorSpec((e_idx, h_idx, d_idx), dtype=dtype, role="parameter", differentiable=True),
    )
    edge_src = input_tensor("edge_src", TensorSpec((e_idx,), dtype="int64", role="input"))

    inv_sqrt_d = Fraction(1.0 / math.sqrt(float(head_dim))).limit_denominator(10**9)
    scores = einsum("ehd,ehd->eh", q_edge, k_edge, coefficient=inv_sqrt_d)

    # Numerically stable segment-wise max subtraction (online-softmax invariant).
    # Softmax is shift-invariant (d softmax(x - c) / dc == 0), so detaching
    # max_on_edge is mathematically exact and keeps both JVP and VJP clean.
    neg_big = constant(-1000000, TensorSpec(dtype=dtype, role="constant"))
    init_max = broadcast(neg_big, (n_idx, h_idx), ())
    max_per_atom = runtime_indexed_max(init_max, scores, ((0, edge_src),))
    max_on_edge = stop_gradient(runtime_indexed_select(max_per_atom, ((0, edge_src),), e_idx))

    shifted = add(scores, max_on_edge, coefficients=(1, -1))
    weights = exp(shifted)  # (E, H)
    denom_atom = runtime_indexed_scatter_add(weights, ((0, edge_src),), (n_idx, h_idx))
    eps_c = constant(Fraction(1, 10**12), TensorSpec(dtype=dtype, role="constant"))
    safe_denom = add(denom_atom, broadcast(eps_c, (n_idx, h_idx), ()))

    weighted_v = multiply(broadcast(weights, (e_idx, h_idx, d_idx), (0, 1)), v_edge)
    num_atom = runtime_indexed_scatter_add(weighted_v, ((0, edge_src),), (n_idx, h_idx, d_idx))
    out = divide(num_atom, broadcast(safe_denom, (n_idx, h_idx, d_idx), (0, 1)))
    return optimize(Program({"out": out}))


# ---------------------------------------------------------------------------
# 5. Conservative Mixed-Precision Policy & Dual-Stream Short/Long Overlap
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConservativeAmpPlan:
    """Conservative mixed-precision execution settings preserving NVE energy stability."""

    program: Program
    gemm_precision: str
    weight_storage_dtype: str
    energy_dtype: str
    force_dtype: str


def apply_conservative_amp_policy(
    program: Program,
    *,
    compute_precision: typing.Literal["fp16", "tf32", "fp32"] = "tf32",
    weight_storage_dtype: typing.Literal["float16", "float32"] = "float32",
    energy_outputs: typing.Sequence[str] = ("energy", "virial"),
    force_outputs: typing.Sequence[str] = ("forces",),
) -> ConservativeAmpPlan:
    """Wrap an MLIP program with conservative mixed-precision output casts and GEMM policy.

    Promotes energy and virial outputs to ``float64`` (preventing NVE drift) while
    allowing hidden GEMMs/MLPs to execute in ``fp16`` or ``tf32`` on Tensor Cores.
    """
    new_outs: dict[str, Node] = {}
    for name, node in program.outputs.items():
        if name in energy_outputs and node.spec.dtype != "float64":
            new_outs[name] = cast(node, "float64")
        elif name in force_outputs and node.spec.dtype not in ("float32", "float64"):
            new_outs[name] = cast(node, "float32")
        else:
            new_outs[name] = node
    energy_dt = next(
        (new_outs[nm].spec.dtype for nm in energy_outputs if nm in new_outs),
        "float64",
    )
    force_dt = next(
        (new_outs[nm].spec.dtype for nm in force_outputs if nm in new_outs),
        "float32",
    )
    return ConservativeAmpPlan(
        program=Program(new_outs, program.definitions),
        gemm_precision=compute_precision,
        weight_storage_dtype=weight_storage_dtype,
        energy_dtype=energy_dt,
        force_dtype=force_dt,
    )


def build_dual_stream_short_long_program(
    short_range: Program,
    long_range: Program,
    *,
    energy_output: str = "energy",
    forces_output: str = "forces",
) -> Program:
    """Fuse independent short-range MLIP and long-range electrostatic Programs into one DAG.

    Because the two branches share inputs only and have no inter-branch data
    dependencies until the final summation, ``cuda_dag_schedule`` automatically
    schedules short-range Tensor Core work and long-range PME/electrostatic work
    onto concurrent CUDA streams.
    """
    e_short = short_range.outputs[energy_output]
    e_long = long_range.outputs[energy_output]
    if e_short.spec.dtype != e_long.spec.dtype:
        target_e = "float64" if "float64" in (e_short.spec.dtype, e_long.spec.dtype) else e_short.spec.dtype
        e_short = e_short if e_short.spec.dtype == target_e else cast(e_short, target_e)
        e_long = e_long if e_long.spec.dtype == target_e else cast(e_long, target_e)
    total_e = add(e_short, e_long)

    outputs: dict[str, Node] = {
        energy_output: total_e,
        f"{energy_output}_short": e_short,
        f"{energy_output}_long": e_long,
    }
    if forces_output in short_range.outputs and forces_output in long_range.outputs:
        f_short = short_range.outputs[forces_output]
        f_long = long_range.outputs[forces_output]
        if f_short.spec.dtype != f_long.spec.dtype:
            target_f = "float64" if "float64" in (f_short.spec.dtype, f_long.spec.dtype) else f_short.spec.dtype
            f_short = f_short if f_short.spec.dtype == target_f else cast(f_short, target_f)
            f_long = f_long if f_long.spec.dtype == target_f else cast(f_long, target_f)
        outputs[forces_output] = add(f_short, f_long)
    return Program(outputs)


__all__ = [
    "ConservativeAmpPlan",
    "CsrNeighborList",
    "TabulatedRadialResult",
    "apply_conservative_amp_policy",
    "build_dual_stream_short_long_program",
    "build_flash_neighbor_attention_program",
    "build_mlip_energy_force_virial_program",
    "fit_hermite_cubic_table",
    "morton_reorder_atoms",
    "pack_csr_neighbors",
    "tabulate_radial_mlp_program",
]
