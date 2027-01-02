"""General compile-time symbolic static-support analysis and linear-chain compaction.

Propagates exact element-level symbolic affine structure through shape, index,
concatenation, gather, scatter, and linear algebraic operations without importing
NumPy (safe for AOT compiler boundary checks).

Each static element of a tracked tensor is represented as either:
  - ``None`` (opaque runtime expression), or
  - ``AffineEntry(const, terms)`` where ``const`` is a ``Fraction`` and ``terms`` is
    a canonical sorted tuple of ``(src_id, src_flat_idx, coeff)`` references to
    earlier backing tensors.

This representation strictly generalizes tri-state ``{ZERO, ONE, DYN}`` masks and
enables three model-agnostic optimizations:
  1. **Direct source-backed sparse contractions**: read nonzero matrix entries
     directly from compact backing tensors, dead-code-eliminating dense sparse
     assembly chains (``concat``/``gather``/``scatter_add``/``transpose``) and
     automatically partitioning ``(M, K)`` into bipartite connected blocks.
  2. **Static linear-chain compaction**: collapse wide intermediate linear
     scatter/add/transpose graphs feeding narrower projections directly into
     compact ``indexed_gather``/``scatter_add`` expressions on leaf sources,
     eliminating wide dense cotangent buffers in reverse-mode AD.
  3. **Exact demand masks**: backward liveness propagation through static-map
     ``runtime_indexed_select`` and static ``indexed_gather``/``scatter_add``.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from fractions import Fraction

from ..ir import ir as tensor_ir
from ..ir.dynamic_symbolic import DynamicAxisSpec, SymDim
from ..ir.types import IndexSpace

# Tri-state sparsity codes compatible with CUDA emitter consumers.
SP_ZERO = 0
SP_ONE = 1
SP_DYN = 2

_FRAC_ZERO = Fraction(0, 1)
_FRAC_ONE = Fraction(1, 1)
_FRAC_NEG_ONE = Fraction(-1, 1)
# Sub-ULP relative zero tolerance for immutable float32 weights: 1e-12 * max_abs
# is five orders of magnitude below float32 machine epsilon (~1.19e-7), cleanly
# filtering floating-point orthogonalization/trig round-off noise (~1e-16..1e-13)
# without affecting any representable float32 contribution.
_F32_ZERO_REL_TOL = 1e-12


def _is_effectively_zero_float(value: float, max_abs: float, dtype: str) -> bool:
    """Return True if ``value`` is exact zero or sub-ULP float32 round-off noise."""
    if value == 0.0:
        return True
    if dtype == "float32" and max_abs > 0.0:
        return abs(value) <= max_abs * _F32_ZERO_REL_TOL
    return False


@dataclass(frozen=True)
class SparseStaticMatrix2D:
    """Compact CSC/CSR and bipartite connected-block decomposition of a sparse 2D matrix."""

    rows: int
    cols: int
    nnz: int
    density: float
    # CSC (column-major nonzero lists): for Y[e, c] = sum_{q} X[e, row_idx[q]] * col_vals[q]
    col_ptr: tuple[int, ...]
    row_idx: tuple[int, ...]
    col_vals: tuple[float, ...]
    # Flat source offsets (r * cols + c) for each CSC entry, used to pack weights at load time.
    col_src_flat: tuple[int, ...]
    active_rows: tuple[int, ...]
    active_cols: tuple[int, ...]
    connected_blocks: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]


def analyze_sparse_static_matrix_2d(
    values: typing.Any,
    rows: int,
    cols: int,
    *,
    dtype: str = "float32",
    max_density: float = 0.60,
    transpose: bool = False,
) -> SparseStaticMatrix2D | None:
    """Analyze a 2D static matrix for structural or sub-ULP-zero sparsity.

    Pure Python (no NumPy import required) so it is safe across AOT compiler
    boundaries. When ``transpose=True``, analyzes the transposed ``(cols, rows)``
    view while keeping ``col_src_flat`` mapped to the original flat storage layout.
    Returns ``None`` if the matrix is empty, all-zero, or denser than ``max_density``.
    """
    total = rows * cols
    if rows <= 0 or cols <= 0 or total <= 0:
        return None
    flat_raw = _flatten_host_values(values)
    if len(flat_raw) != total:
        return None
    fvals = [float(v) for v in flat_raw]
    if not all(math.isfinite(v) for v in fvals):
        return None
    max_abs = max((abs(v) for v in fvals), default=0.0)
    if max_abs == 0.0:
        return None

    out_rows = cols if transpose else rows
    out_cols = rows if transpose else cols
    col_entries: list[list[tuple[int, float, int]]] = [[] for _ in range(out_cols)]
    row_adj: list[list[int]] = [[] for _ in range(out_rows)]
    col_adj: list[list[int]] = [[] for _ in range(out_cols)]
    nnz = 0
    for r_orig in range(rows):
        base_orig = r_orig * cols
        for c_orig in range(cols):
            src_flat = base_orig + c_orig
            v = fvals[src_flat]
            if _is_effectively_zero_float(v, max_abs, dtype):
                continue
            r_eff = c_orig if transpose else r_orig
            c_eff = r_orig if transpose else c_orig
            col_entries[c_eff].append((r_eff, v, src_flat))
            row_adj[r_eff].append(c_eff)
            col_adj[c_eff].append(r_eff)
            nnz += 1

    density = nnz / float(total)
    if nnz == 0 or density > max_density:
        return None

    col_ptr: list[int] = [0]
    row_idx: list[int] = []
    col_vals: list[float] = []
    col_src_flat: list[int] = []
    for c_eff in range(out_cols):
        entries_c = col_entries[c_eff]
        if transpose:
            entries_c.sort(key=lambda item: item[0])
        for r_eff, v, sf in entries_c:
            row_idx.append(r_eff)
            col_vals.append(v)
            col_src_flat.append(sf)
        col_ptr.append(len(row_idx))

    # Bipartite connected components of nonzero entries.
    vis_r = [False] * out_rows
    vis_c = [False] * out_cols
    blocks: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for r0 in range(out_rows):
        if vis_r[r0] or not row_adj[r0]:
            continue
        rb: list[int] = []
        cb: list[int] = []
        stack: list[tuple[bool, int]] = [(True, r0)]
        vis_r[r0] = True
        while stack:
            is_r, idx_v = stack.pop()
            if is_r:
                rb.append(idx_v)
                for c_n in row_adj[idx_v]:
                    if not vis_c[c_n]:
                        vis_c[c_n] = True
                        stack.append((False, c_n))
            else:
                cb.append(idx_v)
                for r_n in col_adj[idx_v]:
                    if not vis_r[r_n]:
                        vis_r[r_n] = True
                        stack.append((True, r_n))
        blocks.append((tuple(sorted(rb)), tuple(sorted(cb))))

    active_rows = tuple(r for r in range(out_rows) if row_adj[r])
    active_cols = tuple(c for c in range(out_cols) if col_adj[c])
    return SparseStaticMatrix2D(
        rows=out_rows,
        cols=out_cols,
        nnz=nnz,
        density=density,
        col_ptr=tuple(col_ptr),
        row_idx=tuple(row_idx),
        col_vals=tuple(col_vals),
        col_src_flat=tuple(col_src_flat),
        active_rows=active_rows,
        active_cols=active_cols,
        connected_blocks=tuple(blocks),
    )


T = typing.TypeVar("T")


@dataclass(frozen=True)
class AffineEntry:
    """Exact compile-time affine expression for one static element of a tensor.

    Represents ``const + sum_{(src_id, src_flat, coeff) in terms} coeff * src[src_flat]``.
    """

    const: Fraction
    terms: tuple[tuple[int, int, Fraction], ...] = ()

    @property
    def is_zero(self) -> bool:
        return self.const == _FRAC_ZERO and not self.terms

    @property
    def is_one(self) -> bool:
        return self.const == _FRAC_ONE and not self.terms

    @property
    def is_const(self) -> bool:
        return not self.terms

    @property
    def single_term(self) -> tuple[int, int, Fraction] | None:
        if self.const == _FRAC_ZERO and len(self.terms) == 1:
            return self.terms[0]
        return None


ZERO_ENTRY = AffineEntry(_FRAC_ZERO, ())
ONE_ENTRY = AffineEntry(_FRAC_ONE, ())


def const_entry(value: Fraction) -> AffineEntry:
    if value == _FRAC_ZERO:
        return ZERO_ENTRY
    if value == _FRAC_ONE:
        return ONE_ENTRY
    return AffineEntry(value, ())


def src_entry(src_id: int, src_flat: int, coeff: Fraction = _FRAC_ONE) -> AffineEntry:
    if coeff == _FRAC_ZERO:
        return ZERO_ENTRY
    return AffineEntry(_FRAC_ZERO, ((src_id, src_flat, coeff),))


def scale_affine(entry: AffineEntry | None, factor: Fraction) -> AffineEntry | None:
    """Scale an ``AffineEntry`` by an exact rational factor (IEEE-754 conservative)."""
    if factor == _FRAC_ONE:
        return entry
    if entry is None:
        return None
    if factor == _FRAC_ZERO:
        return ZERO_ENTRY if entry.is_const else None
    new_const = entry.const * factor
    new_terms = tuple((sid, sflat, cf * factor) for sid, sflat, cf in entry.terms)
    if not new_terms:
        return const_entry(new_const)
    return AffineEntry(new_const, new_terms)


def add_affine(
    items: typing.Sequence[tuple[AffineEntry | None, Fraction]],
    *,
    max_terms: int = 8,
) -> AffineEntry | None:
    """Compute ``sum_k coeff_k * entry_k``; returns ``None`` if opaque or too wide."""
    acc_const = _FRAC_ZERO
    acc_terms: dict[tuple[int, int], Fraction] = {}
    for entry, coeff in items:
        if coeff == _FRAC_ZERO:
            continue
        if entry is None:
            return None
        acc_const += entry.const * coeff
        for sid, sflat, cf in entry.terms:
            key = (sid, sflat)
            nv = acc_terms.get(key, _FRAC_ZERO) + cf * coeff
            if nv == _FRAC_ZERO:
                acc_terms.pop(key, None)
            else:
                acc_terms[key] = nv
                if len(acc_terms) > max_terms:
                    return None
    if not acc_terms:
        return const_entry(acc_const)
    sorted_terms = tuple(
        (sid, sflat, cf) for (sid, sflat), cf in sorted(acc_terms.items())
    )
    return AffineEntry(acc_const, sorted_terms)


def mul_affine(a: AffineEntry | None, b: AffineEntry | None) -> AffineEntry | None:
    """IEEE-754-conservative multiply: never folds ``DYN * 0 -> 0`` in case of NaN/Inf."""
    if a is None or b is None:
        return None
    if a.is_zero and b.is_zero:
        return ZERO_ENTRY
    if a.is_one:
        return b
    if b.is_one:
        return a
    if a.is_const and b.is_const:
        return const_entry(a.const * b.const)
    if a.is_const and a.const != _FRAC_ZERO:
        return scale_affine(b, a.const)
    if b.is_const and b.const != _FRAC_ZERO:
        return scale_affine(a, b.const)
    return None


@dataclass(frozen=True)
class StaticSupport:
    """Symbolic per-element affine support for a tensor with <= 1 dynamic axis."""

    sym: str | None
    sym_ax: int | None
    static_shape: tuple[int, ...]
    entries: tuple[AffineEntry | None, ...]

    def tri_mask(self) -> list[int]:
        """Project to tri-state ``{SP_ZERO, SP_ONE, SP_DYN}`` mask."""
        return [
            SP_ZERO
            if (e is not None and e.is_zero)
            else (SP_ONE if (e is not None and e.is_one) else SP_DYN)
            for e in self.entries
        ]

    def has_tri_sparsity(self) -> bool:
        return any(e is not None and (e.is_zero or e.is_one) for e in self.entries)

    def source_ids(self) -> frozenset[int]:
        out: set[int] = set()
        for e in self.entries:
            if e is not None:
                for sid, _, _ in e.terms:
                    out.add(sid)
        return frozenset(out)

    def grid_2d(
        self, m: int, k: int, *, transpose: bool = False
    ) -> list[list[AffineEntry | None]]:
        """View flat entries as an ``(m, k)`` 2D grid (optionally transposed)."""
        if transpose:
            return [[self.entries[bk * m + am] for bk in range(k)] for am in range(m)]
        return [list(self.entries[am * k : (am + 1) * k]) for am in range(m)]

    def connected_blocks_2d(
        self, m: int, k: int, *, transpose: bool = False
    ) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
        """Discover bipartite connected components ``(rows, cols)`` of nonzero entries.

        Automatically uncovers block-diagonal and permuted-block-diagonal
        matrix structure without requiring contiguous index ranges.
        """
        grid = self.grid_2d(m, k, transpose=transpose)
        row_adj: list[list[int]] = [[] for _ in range(m)]
        col_adj: list[list[int]] = [[] for _ in range(k)]
        for r in range(m):
            for c in range(k):
                e = grid[r][c]
                if e is None or not e.is_zero:
                    row_adj[r].append(c)
                    col_adj[c].append(r)
        vis_r = [False] * m
        vis_c = [False] * k
        blocks: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        for r0 in range(m):
            if vis_r[r0] or not row_adj[r0]:
                continue
            rows_b: list[int] = []
            cols_b: list[int] = []
            stack: list[tuple[bool, int]] = [(True, r0)]
            vis_r[r0] = True
            while stack:
                is_r, idx = stack.pop()
                if is_r:
                    rows_b.append(idx)
                    for c in row_adj[idx]:
                        if not vis_c[c]:
                            vis_c[c] = True
                            stack.append((False, c))
                else:
                    cols_b.append(idx)
                    for r in col_adj[idx]:
                        if not vis_r[r]:
                            vis_r[r] = True
                            stack.append((True, r))
            blocks.append((tuple(sorted(rows_b)), tuple(sorted(cols_b))))
        return blocks


# ---------------------------------------------------------------------------
# Generic pure-Python N-D array helpers (no NumPy dependency)
# ---------------------------------------------------------------------------


def nd_strides(sh: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(sh)
    for k in range(len(sh) - 2, -1, -1):
        strides[k] = strides[k + 1] * sh[k + 1]
    return tuple(strides)


def nd_transpose(
    vals: typing.Sequence[T],
    sh: tuple[int, ...],
    perm: typing.Sequence[int],
) -> tuple[list[T], tuple[int, ...]]:
    out_sh = tuple(sh[a] for a in perm)
    in_st = nd_strides(sh)
    out_st = nd_strides(out_sh)
    n = math.prod(out_sh) if out_sh else 1
    out: list[T] = []
    rank = len(out_sh)
    for flat in range(n):
        rem = flat
        src_flat = 0
        for ax in range(rank):
            c = rem // out_st[ax]
            rem -= c * out_st[ax]
            src_flat += c * in_st[perm[ax]]
        out.append(vals[src_flat])
    return out, out_sh


def nd_slice(
    vals: typing.Sequence[T],
    sh: tuple[int, ...],
    ranges: typing.Sequence[tuple[int, int]],
) -> tuple[list[T], tuple[int, ...]]:
    out_sh = tuple(int(e) - int(s) for s, e in ranges)
    in_st = nd_strides(sh)
    out_st = nd_strides(out_sh)
    n = math.prod(out_sh) if out_sh else 1
    out: list[T] = []
    rank = len(out_sh)
    for flat in range(n):
        rem = flat
        src_flat = 0
        for ax in range(rank):
            c = rem // out_st[ax]
            rem -= c * out_st[ax]
            src_flat += (c + int(ranges[ax][0])) * in_st[ax]
        out.append(vals[src_flat])
    return out, out_sh


def nd_take(
    vals: typing.Sequence[T],
    sh: tuple[int, ...],
    positions: typing.Sequence[int],
    axis: int,
) -> tuple[list[T], tuple[int, ...]]:
    out_sh = tuple(len(positions) if ax == axis else sh[ax] for ax in range(len(sh)))
    outer = math.prod(sh[:axis]) if axis > 0 else 1
    inner = math.prod(sh[axis + 1 :]) if axis + 1 < len(sh) else 1
    dim_in = sh[axis]
    out: list[T] = []
    for o in range(outer):
        base_o = o * dim_in * inner
        for p in positions:
            p_i = int(p) % dim_in
            start = base_o + p_i * inner
            out.extend(vals[start : start + inner])
    return out, out_sh


def nd_concat(
    parts: typing.Sequence[tuple[typing.Sequence[T], tuple[int, ...]]],
    axis: int,
) -> tuple[list[T], tuple[int, ...]]:
    sh0 = parts[0][1]
    out_sh = tuple(
        sum(p[1][axis] for p in parts) if ax == axis else sh0[ax]
        for ax in range(len(sh0))
    )
    outer = math.prod(sh0[:axis]) if axis > 0 else 1
    inner = math.prod(sh0[axis + 1 :]) if axis + 1 < len(sh0) else 1
    out: list[T] = []
    for o in range(outer):
        for p_vals, p_sh in parts:
            chunk = p_sh[axis] * inner
            start = o * chunk
            out.extend(p_vals[start : start + chunk])
    return out, out_sh


def nd_broadcast(
    vals: typing.Sequence[T], sh: tuple[int, ...], dst_sh: tuple[int, ...]
) -> list[T]:
    if not dst_sh:
        return [vals[0]]
    pad = len(dst_sh) - len(sh)
    sh_p = (1,) * pad + sh
    in_st = nd_strides(sh_p)
    out_st = nd_strides(dst_sh)
    n = math.prod(dst_sh)
    out: list[T] = []
    rank = len(dst_sh)
    for flat in range(n):
        rem = flat
        src_flat = 0
        for ax in range(rank):
            c = rem // out_st[ax]
            rem -= c * out_st[ax]
            if sh_p[ax] > 1:
                src_flat += c * in_st[ax]
        out.append(vals[src_flat])
    return out


def nd_scatter_add_affine(
    vals: typing.Sequence[AffineEntry | None],
    sh: tuple[int, ...],
    positions: typing.Sequence[int],
    axis: int,
    out_dim: int,
    *,
    max_terms: int = 8,
) -> tuple[list[AffineEntry | None], tuple[int, ...]]:
    """Scatter-accumulate ``AffineEntry`` slices along ``axis`` into ``out_dim``."""
    out_sh = tuple(out_dim if ax == axis else sh[ax] for ax in range(len(sh)))
    outer = math.prod(sh[:axis]) if axis > 0 else 1
    inner = math.prod(sh[axis + 1 :]) if axis + 1 < len(sh) else 1
    dim_in = sh[axis]
    out_sz = math.prod(out_sh) if out_sh else 1
    buckets: list[list[tuple[AffineEntry | None, Fraction]]] = [
        [] for _ in range(out_sz)
    ]
    for o in range(outer):
        src_o = o * dim_in * inner
        dst_o = o * out_dim * inner
        for src_k, dst_p in enumerate(positions):
            p_i = int(dst_p)
            if 0 <= p_i < out_dim:
                s_base = src_o + src_k * inner
                d_base = dst_o + p_i * inner
                for j in range(inner):
                    e = vals[s_base + j]
                    if e is None or not e.is_zero:
                        buckets[d_base + j].append((e, _FRAC_ONE))
    out: list[AffineEntry | None] = []
    for b in buckets:
        if not b:
            out.append(ZERO_ENTRY)
        elif len(b) == 1:
            out.append(b[0][0])
        else:
            out.append(add_affine(b, max_terms=max_terms))
    return out, out_sh


def _flatten_host_values(val: typing.Any) -> list[typing.Any]:
    if hasattr(val, "flat"):
        return list(val.flat)
    if hasattr(val, "tolist"):
        val = val.tolist()
    if isinstance(val, (list, tuple)):
        out: list[typing.Any] = []
        for item in val:
            if isinstance(item, (list, tuple)):
                out.extend(_flatten_host_values(item))
            else:
                out.append(item)
        return out
    return [val]


def _decode_const_fractions(nd: tensor_ir.Node) -> list[Fraction] | None:
    vals = nd.attrs.get("values")
    if vals is not None:
        out: list[Fraction] = []
        for v in vals:
            if isinstance(v, tuple) and len(v) == 2:
                out.append(Fraction(int(v[0]), int(v[1])))
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                out.append(Fraction(v))
            else:
                return None
        return out
    v_single = nd.attrs.get("value")
    if isinstance(v_single, tuple) and len(v_single) == 2:
        return [Fraction(int(v_single[0]), int(v_single[1]))]
    if isinstance(v_single, (int, float)) and not isinstance(v_single, bool):
        return [Fraction(v_single)]
    return None


def _decode_const_ints(nd: tensor_ir.Node) -> list[int] | None:
    vals = nd.attrs.get("values")
    if vals is not None:
        out: list[int] = []
        for v in vals:
            if isinstance(v, tuple) and len(v) == 2 and int(v[1]) == 1:
                out.append(int(v[0]))
            elif isinstance(v, int) and not isinstance(v, bool):
                out.append(int(v))
            else:
                return None
        return out
    v_single = nd.attrs.get("value")
    if isinstance(v_single, int) and not isinstance(v_single, bool):
        return [int(v_single)]
    return None


def _split_sym_shape(
    sh: tuple[SymDim, ...], max_static_elems: int = 4096
) -> tuple[str | None, int | None, tuple[int, ...]] | None:
    sym: str | None = None
    sym_ax: int | None = None
    st_dims: list[int] = []
    for ax, d in enumerate(sh):
        if d.is_static:
            st_dims.append(int(d.factor))
        else:
            if sym is not None or int(d.factor) != 1:
                return None
            sym = d.sym
            sym_ax = ax
    prod = math.prod(st_dims) if st_dims else 1
    if prod <= 0 or prod > max_static_elems:
        return None
    return sym, sym_ax, tuple(st_dims)


# ---------------------------------------------------------------------------
# Core forward symbolic static-support propagator (shared by Plan & Program)
# ---------------------------------------------------------------------------


def _propagate_support_over_steps(
    nodes: typing.Sequence[tensor_ir.Node],
    step_inputs: typing.Sequence[tuple[int, ...]],
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    depends_on_runtime_input: typing.Sequence[bool],
    weight_feeds: typing.Mapping[str, typing.Any] | None,
    *,
    max_static_elems: int = 4096,
    max_terms: int = 8,
) -> tuple[
    dict[int, StaticSupport],
    dict[int, tuple[list[int], tuple[int, ...]]],
    dict[int, frozenset[int]],
]:
    """Propagate ``StaticSupport`` forward across a topological step sequence."""
    static_int_arrs: dict[int, tuple[list[int], tuple[int, ...]]] = {}
    static_int_sets: dict[int, frozenset[int]] = {}
    support_map: dict[int, StaticSupport] = {}

    def _entries_of(
        ch: int,
        expected_sym: str | None,
        expected_ax: int | None,
    ) -> tuple[tuple[int, ...], list[AffineEntry | None]] | None:
        if ch in support_map:
            sup = support_map[ch]
            if sup.sym == expected_sym and sup.sym_ax == expected_ax:
                return sup.static_shape, list(sup.entries)
            return None
        if nodes[ch].spec.dtype not in ("float32", "float64"):
            return None
        sp = _split_sym_shape(sym_shapes[ch], max_static_elems=max_static_elems)
        if sp is None or sp[0] != expected_sym or sp[1] != expected_ax:
            return None
        sz = math.prod(sp[2]) if sp[2] else 1
        return sp[2], [src_entry(ch, j) for j in range(sz)]

    for i, nd in enumerate(nodes):
        ins = step_inputs[i]
        op_i = nd.op
        sh_i = sym_shapes[i]
        dt_i = nd.spec.dtype

        # --- Static integer index tracking ---
        if dt_i in ("int64", "int32"):
            try:
                if op_i == "constant" and not depends_on_runtime_input[i]:
                    raw_i = _decode_const_ints(nd)
                    if raw_i is not None and all(d.is_static for d in sh_i):
                        out_sh = tuple(int(d.factor) for d in sh_i)
                        if 0 < len(raw_i) <= 4096 and len(raw_i) == (
                            math.prod(out_sh) if out_sh else 1
                        ):
                            static_int_arrs[i] = (raw_i, out_sh)
                            static_int_sets[i] = frozenset(raw_i)
                elif (
                    op_i == "input"
                    and not depends_on_runtime_input[i]
                    and weight_feeds
                    and nd.attrs.get("name", "") in weight_feeds
                    and all(d.is_static for d in sh_i)
                ):
                    out_sh = tuple(int(d.factor) for d in sh_i)
                    flat_w = _flatten_host_values(weight_feeds[nd.attrs["name"]])
                    if (
                        0 < len(flat_w) <= 4096
                        and len(flat_w) == (math.prod(out_sh) if out_sh else 1)
                        and all(
                            isinstance(x, int) and not isinstance(x, bool)
                            for x in flat_w
                        )
                    ):
                        vals_i = [int(x) for x in flat_w]
                        static_int_arrs[i] = (vals_i, out_sh)
                        static_int_sets[i] = frozenset(vals_i)
                elif ins and all(ch in static_int_arrs for ch in ins):
                    in_a = [static_int_arrs[ch] for ch in ins]
                    if op_i in ("reshape", "stop_gradient") and all(
                        d.is_static for d in sh_i
                    ):
                        out_sh = tuple(int(d.factor) for d in sh_i)
                        static_int_arrs[i] = (in_a[0][0], out_sh)
                        static_int_sets[i] = static_int_sets[ins[0]]
                    elif op_i == "transpose" and all(d.is_static for d in sh_i):
                        vals_r, sh_r = nd_transpose(
                            in_a[0][0], in_a[0][1], nd.attrs["axes"]
                        )
                        static_int_arrs[i] = (vals_r, sh_r)
                        static_int_sets[i] = static_int_sets[ins[0]]
                    elif op_i == "slice" and all(d.is_static for d in sh_i):
                        vals_r, sh_r = nd_slice(
                            in_a[0][0], in_a[0][1], nd.attrs["ranges"]
                        )
                        static_int_arrs[i] = (vals_r, sh_r)
                        static_int_sets[i] = frozenset(vals_r)
                    elif op_i == "concat" and all(d.is_static for d in sh_i):
                        vals_r, sh_r = nd_concat(in_a, int(nd.attrs["axis"]))
                        static_int_arrs[i] = (vals_r, sh_r)
                        static_int_sets[i] = frozenset(vals_r)
                    elif op_i in ("gather", "indexed_gather") and nd.attrs.get(
                        "positions"
                    ):
                        vals_r, sh_r = nd_take(
                            in_a[0][0],
                            in_a[0][1],
                            nd.attrs["positions"],
                            int(nd.attrs["axis"]),
                        )
                        static_int_arrs[i] = (vals_r, sh_r)
                        static_int_sets[i] = frozenset(vals_r)
                    elif op_i == "broadcast":
                        static_int_sets[i] = static_int_sets[ins[0]]
                elif (
                    op_i in ("broadcast", "reshape", "stop_gradient", "transpose")
                    and len(ins) == 1
                    and ins[0] in static_int_sets
                ):
                    static_int_sets[i] = static_int_sets[ins[0]]
            except (ValueError, KeyError, IndexError, TypeError):
                pass
            continue

        if dt_i not in ("float32", "float64"):
            continue

        sp_i = _split_sym_shape(sh_i, max_static_elems=max_static_elems)
        if sp_i is None:
            continue
        d_sym, d_sym_ax, d_st_sh = sp_i
        d_st_sz = math.prod(d_st_sh) if d_st_sh else 1

        def _store(
            entries: typing.Sequence[AffineEntry | None],
            *,
            _i: int = i,
            _sym: str | None = d_sym,
            _ax: int | None = d_sym_ax,
            _sh: tuple[int, ...] = d_st_sh,
        ) -> None:
            # Store whenever at least one entry is non-opaque (constant or
            # references an earlier backing source).
            if any(e is not None for e in entries):
                support_map[_i] = StaticSupport(
                    sym=_sym,
                    sym_ax=_ax,
                    static_shape=_sh,
                    entries=tuple(entries),
                )

        try:
            if op_i == "constant" and d_sym is None and not depends_on_runtime_input[i]:
                raw_f = _decode_const_fractions(nd)
                if raw_f is not None and len(raw_f) == d_st_sz:
                    _store([const_entry(fr) for fr in raw_f])
            elif (
                op_i == "input"
                and d_sym is None
                and not depends_on_runtime_input[i]
                and weight_feeds
                and nd.attrs.get("name", "") in weight_feeds
            ):
                flat_w = _flatten_host_values(weight_feeds[nd.attrs["name"]])
                if len(flat_w) == d_st_sz and all(
                    isinstance(x, (int, float))
                    and not isinstance(x, bool)
                    and math.isfinite(float(x))
                    for x in flat_w
                ):
                    f_w = [float(x) for x in flat_w]
                    max_abs_w = max((abs(v) for v in f_w), default=0.0)
                    _store(
                        [
                            ZERO_ENTRY
                            if _is_effectively_zero_float(v, max_abs_w, dt_i)
                            else const_entry(Fraction(v))
                            for v in f_w
                        ]
                    )
            elif op_i == "stop_gradient" and len(ins) == 1:
                ch = ins[0]
                ch_info = _entries_of(ch, d_sym, d_sym_ax)
                if ch_info is not None and ch_info[0] == d_st_sh:
                    _store(ch_info[1])
            elif op_i == "reshape" and len(ins) == 1:
                ch = ins[0]
                sp_c = _split_sym_shape(
                    sym_shapes[ch], max_static_elems=max_static_elems
                )
                if (
                    sp_c is not None
                    and sp_c[0] == d_sym
                    and nodes[ch].spec.dtype in ("float32", "float64")
                ):
                    s_sym, s_ax, s_sh = sp_c
                    s_sz = math.prod(s_sh) if s_sh else 1
                    if s_sz == d_st_sz:
                        ok_r = True
                        if s_sym is not None:
                            assert s_ax is not None and d_sym_ax is not None
                            sh_c = sym_shapes[ch]
                            pre_c = math.prod(int(d.factor) for d in sh_c[:s_ax])
                            pre_d = math.prod(int(d.factor) for d in sh_i[:d_sym_ax])
                            post_c = math.prod(int(d.factor) for d in sh_c[s_ax + 1 :])
                            post_d = math.prod(
                                int(d.factor) for d in sh_i[d_sym_ax + 1 :]
                            )
                            ok_r = pre_c == pre_d and post_c == post_d
                        if ok_r:
                            ch_info = _entries_of(ch, s_sym, s_ax)
                            if ch_info is not None:
                                _store(ch_info[1])
            elif op_i == "transpose" and len(ins) == 1:
                ch = ins[0]
                sp_c = _split_sym_shape(
                    sym_shapes[ch], max_static_elems=max_static_elems
                )
                if (
                    sp_c is not None
                    and sp_c[0] == d_sym
                    and nodes[ch].spec.dtype in ("float32", "float64")
                ):
                    s_sym, s_ax, s_sh = sp_c
                    ch_info = _entries_of(ch, s_sym, s_ax)
                    if ch_info is not None:
                        axes = tuple(int(a) for a in nd.attrs["axes"])
                        if s_sym is None and d_sym is None:
                            v_t, _ = nd_transpose(ch_info[1], s_sh, axes)
                            _store(v_t)
                        elif (
                            s_sym == d_sym
                            and s_ax is not None
                            and d_sym_ax is not None
                            and axes[d_sym_ax] == s_ax
                        ):
                            st_perm = [
                                (a - 1 if a > s_ax else a) for a in axes if a != s_ax
                            ]
                            v_t, _ = nd_transpose(ch_info[1], s_sh, st_perm)
                            _store(v_t)
            elif op_i == "slice" and len(ins) == 1:
                ch = ins[0]
                ch_info = _entries_of(ch, d_sym, d_sym_ax)
                if ch_info is not None:
                    ranges = nd.attrs["ranges"]
                    if d_sym_ax is None or int(ranges[d_sym_ax][0]) == 0:
                        st_ranges = [
                            (int(s0), int(s1))
                            for ax, (s0, s1) in enumerate(ranges)
                            if ax != d_sym_ax
                        ]
                        v_sl, _ = nd_slice(ch_info[1], ch_info[0], st_ranges)
                        _store(v_sl)
            elif op_i == "broadcast" and len(ins) == 1:
                ch = ins[0]
                sp_c = _split_sym_shape(
                    sym_shapes[ch], max_static_elems=max_static_elems
                )
                if (
                    sp_c is not None
                    and nodes[ch].spec.dtype == "float32"
                    and (
                        ch in support_map or (sp_c[0] == d_sym and sp_c[0] is not None)
                    )
                ):
                    s_sym, s_ax, s_sh = sp_c
                    ch_info = _entries_of(ch, s_sym, s_ax)
                    b_axes = tuple(int(a) for a in nd.attrs["axes"])
                    if ch_info is not None and (
                        s_sym is None
                        or (
                            s_sym == d_sym
                            and s_ax is not None
                            and d_sym_ax is not None
                            and b_axes[s_ax] == d_sym_ax
                        )
                    ):
                        dst_st_axes: list[int] = []
                        ok_b = True
                        for k in range(len(s_sh)):
                            src_full = k + (1 if s_ax is not None and k >= s_ax else 0)
                            dst_full = b_axes[src_full]
                            if d_sym_ax is not None and dst_full == d_sym_ax:
                                ok_b = False
                                break
                            dst_st_axes.append(
                                dst_full
                                - (
                                    1
                                    if d_sym_ax is not None and dst_full > d_sym_ax
                                    else 0
                                )
                            )
                        if ok_b:
                            if dst_st_axes:
                                order = sorted(
                                    range(len(dst_st_axes)),
                                    key=lambda x: dst_st_axes[x],
                                )
                                if order != list(range(len(dst_st_axes))):
                                    v_ord, sh_ord = nd_transpose(
                                        ch_info[1], s_sh, order
                                    )
                                else:
                                    v_ord, sh_ord = ch_info[1], s_sh
                                exp_sh = [1] * len(d_st_sh)
                                for pos_k, orig_k in enumerate(order):
                                    exp_sh[dst_st_axes[orig_k]] = sh_ord[pos_k]
                                m_b = nd_broadcast(v_ord, tuple(exp_sh), d_st_sh)
                            else:
                                m_b = nd_broadcast(ch_info[1], (), d_st_sh)
                            _store(m_b)
            elif op_i == "concat" and ins:
                ax_c = int(nd.attrs["axis"])
                if d_sym_ax is None or ax_c != d_sym_ax:
                    st_ax_c = ax_c - (
                        1 if d_sym_ax is not None and ax_c > d_sym_ax else 0
                    )
                    parts_c: list[tuple[list[AffineEntry | None], tuple[int, ...]]] = []
                    ok_cc = True
                    for ch in ins:
                        ch_info = _entries_of(ch, d_sym, d_sym_ax)
                        if ch_info is None:
                            ok_cc = False
                            break
                        parts_c.append((ch_info[1], ch_info[0]))
                    if ok_cc and parts_c:
                        v_cc, _ = nd_concat(parts_c, st_ax_c)
                        _store(v_cc)
            elif op_i in ("gather", "indexed_gather") and ins:
                ch = ins[0]
                ax_g = int(nd.attrs["axis"])
                positions = nd.attrs.get("positions")
                if (
                    positions is not None
                    and len(positions) > 0
                    and (d_sym_ax is None or ax_g != d_sym_ax)
                ):
                    ch_info = _entries_of(ch, d_sym, d_sym_ax)
                    if ch_info is not None:
                        st_ax_g = ax_g - (
                            1 if d_sym_ax is not None and ax_g > d_sym_ax else 0
                        )
                        v_g, _ = nd_take(ch_info[1], ch_info[0], positions, st_ax_g)
                        _store(v_g)
            elif op_i == "scatter_add" and ins:
                ch = ins[0]
                ax_sc = int(nd.attrs["axis"])
                positions = nd.attrs.get("positions")
                if (
                    positions is not None
                    and len(positions) > 0
                    and (d_sym_ax is None or ax_sc != d_sym_ax)
                ):
                    ch_info = _entries_of(ch, d_sym, d_sym_ax)
                    if ch_info is not None:
                        st_ax_sc = ax_sc - (
                            1 if d_sym_ax is not None and ax_sc > d_sym_ax else 0
                        )
                        v_sc, _ = nd_scatter_add_affine(
                            ch_info[1],
                            ch_info[0],
                            positions,
                            st_ax_sc,
                            d_st_sh[st_ax_sc],
                            max_terms=max_terms,
                        )
                        _store(v_sc)
            elif op_i == "runtime_indexed_scatter_add" and len(ins) == 2:
                src_s, map_s = ins
                sc_axes = tuple(int(a) for a in nd.attrs["axes"])
                if len(sc_axes) == 1 and (d_sym_ax is None or sc_axes[0] != d_sym_ax):
                    st_ax_sc = sc_axes[0] - (
                        1 if d_sym_ax is not None and sc_axes[0] > d_sym_ax else 0
                    )
                    dim_sc = d_st_sh[st_ax_sc]
                    if map_s in static_int_arrs:
                        pos_arr, pos_sh = static_int_arrs[map_s]
                        ch_info = _entries_of(src_s, d_sym, d_sym_ax)
                        if (
                            len(pos_sh) == 1
                            and ch_info is not None
                            and ch_info[0][st_ax_sc] == len(pos_arr)
                        ):
                            v_sc, _ = nd_scatter_add_affine(
                                ch_info[1],
                                ch_info[0],
                                pos_arr,
                                st_ax_sc,
                                dim_sc,
                                max_terms=max_terms,
                            )
                            _store(v_sc)
                            continue
                    if map_s in static_int_sets:
                        valid_set = {
                            d_idx
                            for d_idx in static_int_sets[map_s]
                            if 0 <= d_idx < dim_sc
                        }
                        if len(valid_set) < dim_sc:
                            inner_sc = (
                                math.prod(d_st_sh[st_ax_sc + 1 :])
                                if st_ax_sc + 1 < len(d_st_sh)
                                else 1
                            )
                            m_sc: list[AffineEntry | None] = [
                                None
                                if ((idx // inner_sc) % dim_sc) in valid_set
                                else ZERO_ENTRY
                                for idx in range(d_st_sz)
                            ]
                            _store(m_sc)
            elif op_i == "runtime_indexed_select" and len(ins) == 2:
                src_s, map_s = ins
                sel_axes = tuple(int(a) for a in nd.attrs["axes"])
                if (
                    len(sel_axes) == 1
                    and map_s in static_int_arrs
                    and (d_sym_ax is None or sel_axes[0] != d_sym_ax)
                ):
                    pos_arr, pos_sh = static_int_arrs[map_s]
                    st_ax_sel = sel_axes[0] - (
                        1 if d_sym_ax is not None and sel_axes[0] > d_sym_ax else 0
                    )
                    ch_info = _entries_of(src_s, d_sym, d_sym_ax)
                    if (
                        len(pos_sh) == 1
                        and ch_info is not None
                        and all(0 <= p < ch_info[0][st_ax_sel] for p in pos_arr)
                    ):
                        v_sel, _ = nd_take(ch_info[1], ch_info[0], pos_arr, st_ax_sel)
                        _store(v_sel)
            elif op_i == "add" and ins and any(ch in support_map for ch in ins):
                coeffs_a = [Fraction(*cf) for cf in nd.attrs["coefficients"]]
                in_lists: list[tuple[list[AffineEntry | None], Fraction]] = []
                ok_add = True
                for ch, cf in zip(ins, coeffs_a, strict=True):
                    if cf == _FRAC_ZERO:
                        continue
                    ch_info = _entries_of(ch, d_sym, d_sym_ax)
                    if ch_info is None or ch_info[0] != d_st_sh:
                        ok_add = False
                        break
                    in_lists.append((ch_info[1], cf))
                if ok_add:
                    if not in_lists:
                        _store([ZERO_ENTRY] * d_st_sz)
                    else:
                        out_e = [
                            add_affine(
                                [(lst[j], cf) for lst, cf in in_lists],
                                max_terms=max_terms,
                            )
                            for j in range(d_st_sz)
                        ]
                        _store(out_e)
            elif op_i == "neg" and len(ins) == 1 and ins[0] in support_map:
                sup_c = support_map[ins[0]]
                if (
                    sup_c.sym == d_sym
                    and sup_c.sym_ax == d_sym_ax
                    and sup_c.static_shape == d_st_sh
                ):
                    _store([scale_affine(e, _FRAC_NEG_ONE) for e in sup_c.entries])
            elif op_i == "scale" and len(ins) == 1 and ins[0] in support_map:
                sup_c = support_map[ins[0]]
                if (
                    sup_c.sym == d_sym
                    and sup_c.sym_ax == d_sym_ax
                    and sup_c.static_shape == d_st_sh
                ):
                    fac = Fraction(*nd.attrs["factor"])
                    _store([scale_affine(e, fac) for e in sup_c.entries])
            elif (
                op_i == "multiply"
                and len(ins) == 2
                and (ins[0] in support_map or ins[1] in support_map)
            ):
                m_pair: list[list[AffineEntry | None]] = []
                ok_mul = True
                for ch in ins:
                    ch_info = _entries_of(ch, d_sym, d_sym_ax)
                    if ch_info is None or ch_info[0] != d_st_sh:
                        ok_mul = False
                        break
                    m_pair.append(ch_info[1])
                if ok_mul:
                    m0, m1 = m_pair
                    _store([mul_affine(a0, a1) for a0, a1 in zip(m0, m1, strict=True)])
        except (ValueError, KeyError, IndexError, TypeError):
            continue

    return support_map, static_int_arrs, static_int_sets


# ---------------------------------------------------------------------------
# Plan-level analysis (used by CUDA emitter for direct sparse contractions
# and backward demand masks)
# ---------------------------------------------------------------------------


def analyze_plan_static_support(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    depends_on_runtime_input: list[bool],
    weight_feeds: typing.Mapping[str, typing.Any] | None,
    output_step_set: typing.AbstractSet[int] = frozenset(),
    *,
    max_static_elems: int = 4096,
    max_terms: int = 8,
) -> tuple[
    dict[int, StaticSupport],
    dict[int, tuple[str | None, int | None, tuple[int, ...], list[int]]],
    dict[int, tuple[str | None, int | None, tuple[int, ...], list[int]]],
]:
    """Run forward ``StaticSupport`` propagation and backward demand analysis on a ``TensorPlan``.

    Returns ``(support_map, struct_masks, demand_masks)``.
    """
    nodes = [st.node for st in plan.steps]
    step_inputs = [tuple(st.inputs) for st in plan.steps]
    support_map, static_int_arrs, static_int_sets = _propagate_support_over_steps(
        nodes,
        step_inputs,
        sym_shapes,
        depends_on_runtime_input,
        weight_feeds,
        max_static_elems=max_static_elems,
        max_terms=max_terms,
    )
    struct_masks: dict[
        int, tuple[str | None, int | None, tuple[int, ...], list[int]]
    ] = {}
    for sid, sup in support_map.items():
        if sup.has_tri_sparsity():
            struct_masks[sid] = (
                sup.sym,
                sup.sym_ax,
                sup.static_shape,
                sup.tri_mask(),
            )

    # Backward element-level demand propagation.
    consumers_of: dict[int, list[int]] = {}
    for c_idx, st_c in enumerate(plan.steps):
        for ch_c in st_c.inputs:
            consumers_of.setdefault(ch_c, []).append(c_idx)

    demand_masks: dict[
        int, tuple[str | None, int | None, tuple[int, ...], list[int]]
    ] = {}
    for i in range(len(plan.steps) - 1, -1, -1):
        if i in output_step_set:
            continue
        st_i = plan.steps[i]
        if st_i.node.spec.dtype != "float32":
            continue
        sp_i = _split_sym_shape(sym_shapes[i], max_static_elems=max_static_elems)
        if sp_i is None:
            continue
        i_sym, i_ax, i_st_sh = sp_i
        i_st_sz = math.prod(i_st_sh) if i_st_sh else 1
        cons = consumers_of.get(i)
        if not cons:
            continue
        agg_dem = [0] * i_st_sz
        all_live = False
        for c in cons:
            st_c = plan.steps[c]
            nd_c = st_c.node
            op_c = nd_c.op
            sp_c = _split_sym_shape(sym_shapes[c], max_static_elems=max_static_elems)
            if sp_c is None:
                all_live = True
                break
            c_sym, c_ax, c_st_sh = sp_c
            c_st_sz = math.prod(c_st_sh) if c_st_sh else 1
            c_has_dem = c in demand_masks
            out_dem = demand_masks[c][3] if c_has_dem else None
            try:
                if op_c in ("stop_gradient", "add", "neg", "scale"):
                    if (
                        not c_has_dem
                        or c_sym != i_sym
                        or c_ax != i_ax
                        or c_st_sh != i_st_sh
                    ):
                        all_live = True
                        break
                    assert out_dem is not None
                    for k_idx in range(i_st_sz):
                        if out_dem[k_idx]:
                            agg_dem[k_idx] = 1
                elif op_c == "reshape":
                    if not c_has_dem or c_sym != i_sym or c_st_sz != i_st_sz:
                        all_live = True
                        break
                    if i_sym is not None:
                        assert i_ax is not None and c_ax is not None
                        sh_in = sym_shapes[i]
                        sh_out = sym_shapes[c]
                        if math.prod(int(d.factor) for d in sh_in[:i_ax]) != math.prod(
                            int(d.factor) for d in sh_out[:c_ax]
                        ) or math.prod(
                            int(d.factor) for d in sh_in[i_ax + 1 :]
                        ) != math.prod(int(d.factor) for d in sh_out[c_ax + 1 :]):
                            all_live = True
                            break
                    assert out_dem is not None
                    for k_idx in range(i_st_sz):
                        if out_dem[k_idx]:
                            agg_dem[k_idx] = 1
                elif op_c == "transpose":
                    if not c_has_dem or c_sym != i_sym:
                        all_live = True
                        break
                    assert out_dem is not None
                    axes_t = tuple(int(a) for a in nd_c.attrs["axes"])
                    if i_sym is None:
                        inv_t = [0] * len(axes_t)
                        for o_a, i_a in enumerate(axes_t):
                            inv_t[i_a] = o_a
                        in_d, _ = nd_transpose(out_dem, c_st_sh, inv_t)
                    else:
                        assert i_ax is not None and c_ax is not None
                        if axes_t[c_ax] != i_ax:
                            all_live = True
                            break
                        st_perm = [
                            (a - 1 if a > i_ax else a) for a in axes_t if a != i_ax
                        ]
                        inv_p = [0] * len(st_perm)
                        for o_a, i_a in enumerate(st_perm):
                            inv_p[i_a] = o_a
                        in_d, _ = nd_transpose(out_dem, c_st_sh, inv_p)
                    for k_idx in range(i_st_sz):
                        if in_d[k_idx]:
                            agg_dem[k_idx] = 1
                elif op_c == "slice":
                    if c_sym != i_sym or c_ax != i_ax:
                        all_live = True
                        break
                    ranges_s = nd_c.attrs["ranges"]
                    if i_ax is not None and int(ranges_s[i_ax][0]) != 0:
                        all_live = True
                        break
                    st_ranges = [
                        (int(s0), int(s1))
                        for ax, (s0, s1) in enumerate(ranges_s)
                        if ax != i_ax
                    ]
                    src_d = out_dem if out_dem is not None else [1] * c_st_sz
                    in_st = nd_strides(i_st_sh)
                    out_st = nd_strides(c_st_sh)
                    rank_s = len(c_st_sh)
                    for flat_c in range(c_st_sz):
                        if not src_d[flat_c]:
                            continue
                        rem = flat_c
                        dst_flat = 0
                        for ax in range(rank_s):
                            cc = rem // out_st[ax]
                            rem -= cc * out_st[ax]
                            dst_flat += (cc + st_ranges[ax][0]) * in_st[ax]
                        agg_dem[dst_flat] = 1
                elif op_c in ("gather", "indexed_gather"):
                    ax_g = int(nd_c.attrs["axis"])
                    positions_g = nd_c.attrs.get("positions")
                    if (
                        c_sym != i_sym
                        or c_ax != i_ax
                        or positions_g is None
                        or len(positions_g) == 0
                        or (i_ax is not None and ax_g == i_ax)
                    ):
                        all_live = True
                        break
                    st_ax_g = ax_g - (1 if i_ax is not None and ax_g > i_ax else 0)
                    src_d = out_dem if out_dem is not None else [1] * c_st_sz
                    outer_g = math.prod(i_st_sh[:st_ax_g]) if st_ax_g > 0 else 1
                    inner_g = (
                        math.prod(i_st_sh[st_ax_g + 1 :])
                        if st_ax_g + 1 < len(i_st_sh)
                        else 1
                    )
                    dim_in_g = i_st_sh[st_ax_g]
                    dim_out_g = c_st_sh[st_ax_g]
                    for o_i in range(outer_g):
                        for o_k, s_p in enumerate(positions_g):
                            p_i = int(s_p)
                            if 0 <= p_i < dim_in_g:
                                src_base = (o_i * dim_out_g + o_k) * inner_g
                                dst_base = (o_i * dim_in_g + p_i) * inner_g
                                for k_in in range(inner_g):
                                    if src_d[src_base + k_in]:
                                        agg_dem[dst_base + k_in] = 1
                elif op_c == "scatter_add":
                    ax_sc = int(nd_c.attrs["axis"])
                    positions_sc = nd_c.attrs.get("positions")
                    if (
                        not c_has_dem
                        or c_sym != i_sym
                        or c_ax != i_ax
                        or positions_sc is None
                        or len(positions_sc) == 0
                        or (i_ax is not None and ax_sc == i_ax)
                    ):
                        all_live = True
                        break
                    assert out_dem is not None
                    st_ax_sc = ax_sc - (1 if i_ax is not None and ax_sc > i_ax else 0)
                    in_d, _ = nd_take(out_dem, c_st_sh, positions_sc, st_ax_sc)
                    for k_idx in range(i_st_sz):
                        if in_d[k_idx]:
                            agg_dem[k_idx] = 1
                elif (
                    op_c == "runtime_indexed_select"
                    and len(st_c.inputs) == 2
                    and st_c.inputs[0] == i
                ):
                    map_s = st_c.inputs[1]
                    sel_axes = tuple(int(a) for a in nd_c.attrs["axes"])
                    if (
                        len(sel_axes) != 1
                        or (
                            map_s not in static_int_arrs
                            and map_s not in static_int_sets
                        )
                        or (i_ax is not None and sel_axes[0] == i_ax)
                    ):
                        all_live = True
                        break
                    st_ax_sel = sel_axes[0] - (
                        1 if i_ax is not None and sel_axes[0] > i_ax else 0
                    )
                    dim_sel = i_st_sh[st_ax_sel]
                    if map_s in static_int_arrs and len(static_int_arrs[map_s][1]) == 1:
                        pos_sel = static_int_arrs[map_s][0]
                        src_d = out_dem if out_dem is not None else [1] * c_st_sz
                        outer_sel = (
                            math.prod(i_st_sh[:st_ax_sel]) if st_ax_sel > 0 else 1
                        )
                        inner_sel = (
                            math.prod(i_st_sh[st_ax_sel + 1 :])
                            if st_ax_sel + 1 < len(i_st_sh)
                            else 1
                        )
                        dim_out_sel = c_st_sh[st_ax_sel]
                        for o_i in range(outer_sel):
                            for o_k, s_p in enumerate(pos_sel):
                                p_i = int(s_p)
                                if 0 <= p_i < dim_sel:
                                    src_base = (o_i * dim_out_sel + o_k) * inner_sel
                                    dst_base = (o_i * dim_sel + p_i) * inner_sel
                                    for k_in in range(inner_sel):
                                        if src_d[src_base + k_in]:
                                            agg_dem[dst_base + k_in] = 1
                    else:
                        valid_set = {
                            d_idx
                            for d_idx in static_int_sets[map_s]
                            if 0 <= d_idx < dim_sel
                        }
                        if valid_set:
                            inner_sel = (
                                math.prod(i_st_sh[st_ax_sel + 1 :])
                                if st_ax_sel + 1 < len(i_st_sh)
                                else 1
                            )
                            for k_idx in range(i_st_sz):
                                if ((k_idx // inner_sel) % dim_sel) in valid_set:
                                    agg_dem[k_idx] = 1
                elif op_c == "concat":
                    ax_cc = int(nd_c.attrs["axis"])
                    if (
                        not c_has_dem
                        or c_sym != i_sym
                        or c_ax != i_ax
                        or (i_ax is not None and ax_cc == i_ax)
                    ):
                        all_live = True
                        break
                    assert out_dem is not None
                    st_ax_cc = ax_cc - (1 if i_ax is not None and ax_cc > i_ax else 0)
                    cur_off = 0
                    for ch_cc in st_c.inputs:
                        ext_cc = int(sym_shapes[ch_cc][ax_cc].factor)
                        if ch_cc == i:
                            sl_ranges = [
                                (cur_off, cur_off + ext_cc)
                                if ax == st_ax_cc
                                else (0, c_st_sh[ax])
                                for ax in range(len(c_st_sh))
                            ]
                            in_d, _ = nd_slice(out_dem, c_st_sh, sl_ranges)
                            for k_idx in range(i_st_sz):
                                if in_d[k_idx]:
                                    agg_dem[k_idx] = 1
                        cur_off += ext_cc
                else:
                    all_live = True
                    break
            except (ValueError, KeyError, IndexError, TypeError):
                all_live = True
                break
        if not all_live and not all(agg_dem):
            demand_masks[i] = (i_sym, i_ax, i_st_sh, agg_dem)

    return support_map, struct_masks, demand_masks


# ---------------------------------------------------------------------------
# TensorIR Program-level linear structural compaction
# ---------------------------------------------------------------------------


def _program_sym_shapes(
    program: typing.Any,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    index_target_symbols: typing.Mapping[str, str] | None = None,
) -> list[tuple[SymDim, ...]]:
    """Lightweight symbolic-shape propagation directly on a ``Program``."""
    node_to_id = {nd: i for i, nd in enumerate(program.nodes)}
    # Propagate through a minimal plan-like proxy using the shared symbolic rules.
    from ..ir.dynamic_symbolic import (
        _parse_dynamic_axis_spec,
        propagate_symbolic_shapes,
    )

    class _StepProxy:
        __slots__ = ("inputs", "node")

        def __init__(self, nd: tensor_ir.Node, ins: tuple[int, ...]) -> None:
            self.node = nd
            self.inputs = ins

    class _PlanProxy:
        __slots__ = ("inputs", "steps")

        def __init__(self, steps: list[_StepProxy]) -> None:
            self.steps = steps
            self.inputs = tuple(
                i for i, st in enumerate(steps) if st.node.op == "input"
            )

    steps = [
        _StepProxy(nd, tuple(node_to_id[c] for c in nd.inputs)) for nd in program.nodes
    ]
    sym_order_set: list[str] = []
    for ax_map in dynamic_axes.values():
        for spec in ax_map.values():
            sym_nm, _ = _parse_dynamic_axis_spec(spec)
            if sym_nm not in sym_order_set:
                sym_order_set.append(sym_nm)
    if index_target_symbols:
        for s in index_target_symbols.values():
            if s not in sym_order_set:
                sym_order_set.append(s)
    sym_shapes, _ = propagate_symbolic_shapes(
        _PlanProxy(steps),
        dynamic_axes,
        sym_order_set,
        index_target_symbols=index_target_symbols,
    )
    return sym_shapes


def analyze_primal_sparse_matrix_pairs(
    program: typing.Any,
    relevant: typing.AbstractSet[typing.Any],
    *,
    max_static_elems: int = 4096,
    max_density: float = 0.75,
) -> dict[typing.Any, tuple[tuple[int, ...], tuple[int, ...]]]:
    """Identify primal 2D/batched-2D matrix operands of active einsums with sparse non-constant support.

    Uses ``_propagate_support_over_steps`` directly on the primal ``Program``
    before reverse-mode AD expands dense matrix cotangents. Any entry whose
    ``AffineEntry`` is compile-time constant (including structural zeros and
    constant ones) carries zero derivative w.r.t. every differentiable input
    and is excluded from the returned ``(row_indices, col_indices)`` pairs.
    """
    nodes = program.nodes
    if not nodes:
        return {}
    node_to_id = {nd: i for i, nd in enumerate(nodes)}
    step_inputs = [tuple(node_to_id[c] for c in nd.inputs) for nd in nodes]

    # Collect candidate matrix operands of binary relevant einsums.
    cand_ids: set[int] = set()
    batch_extents: set[int] = set()
    for nd in relevant:
        if nd.op != "einsum" or len(nd.inputs) != 2:
            continue
        for op_nd in nd.inputs:
            if (
                op_nd in relevant
                and len(op_nd.spec.shape) >= 2
                and op_nd.spec.dtype in ("float32", "float64")
                and not op_nd.spec.symmetries
            ):
                m_e, n_e = op_nd.spec.shape[-2], op_nd.spec.shape[-1]
                if m_e * n_e >= 8 and m_e * n_e <= max_static_elems:
                    cand_ids.add(node_to_id[op_nd])
                    if len(op_nd.spec.shape) == 3 and op_nd.spec.shape[0] > 1:
                        batch_extents.add(int(op_nd.spec.shape[0]))
    if not cand_ids:
        return {}

    # Build symbolic shapes: treat leading axis 0 as a symbolic batch axis `_B`
    # when inputs share a candidate batch extent so trailing (M, N) matrices up
    # to `max_static_elems` stay compact regardless of trace batch size.
    dyn_axes: dict[str, dict[int, str]] = {}
    if len(batch_extents) == 1:
        b_ext = next(iter(batch_extents))
        for nd in nodes:
            if nd.op == "input" and nd.spec.shape and int(nd.spec.shape[0]) == b_ext:
                dyn_axes[nd.attrs["name"]] = {0: "_B"}
    try:
        sym_shapes = _program_sym_shapes(program, dyn_axes)
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError):
        sym_shapes = [
            tuple(SymDim(None, int(d)) for d in nd.spec.shape) for nd in nodes
        ]
    dep_rt = [False] * len(nodes)
    for i, nd in enumerate(nodes):
        if nd.op == "input":
            dep_rt[i] = True
        else:
            dep_rt[i] = any(dep_rt[c] for c in step_inputs[i])

    support_map, _, _ = _propagate_support_over_steps(
        nodes,
        step_inputs,
        sym_shapes,
        dep_rt,
        {},
        max_static_elems=max_static_elems,
    )
    out: dict[typing.Any, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    for cid in cand_ids:
        sup = support_map.get(cid)
        if sup is None:
            continue
        nd = nodes[cid]
        m_e, n_e = int(nd.spec.shape[-2]), int(nd.spec.shape[-1])
        total = m_e * n_e
        if len(sup.entries) != total:
            continue
        # Only entries that are NOT compile-time constants can carry gradients.
        rows_l: list[int] = []
        cols_l: list[int] = []
        for flat_i, entry in enumerate(sup.entries):
            if entry is None or not entry.is_const:
                rows_l.append(flat_i // n_e)
                cols_l.append(flat_i % n_e)
        if 0 < len(rows_l) <= int(max_density * total):
            out[nd] = (tuple(rows_l), tuple(cols_l))
    return out


def compact_static_linear_chains(
    program: typing.Any,
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
    index_target_symbols: typing.Mapping[str, str] | None = None,
    max_static_elems: int = 4096,
    max_terms: int = 32,
) -> typing.Any:
    """Collapse wide intermediate static scatter/add/transpose graphs into compact gathers.

    When a narrow projection (e.g. ``indexed_gather``, ``gather``, ``slice``, or
    ``scatter_add``) reads from a strictly wider linear assembly graph (such as
    reverse-AD ``scatter_add`` -> ``add`` -> ``transpose`` -> ``indexed_gather``),
    rebuilds the output directly from the leaf ``StaticSupport`` sources using
    minimal compact ``indexed_gather`` (+ ``scatter_add`` / ``add``) nodes.

    This eliminates dense wide intermediate tensors (both SMEM and HBM) and
    lets the scheduler compact sparse NT contraction outputs immediately at
    their producer site.
    """
    nodes = program.nodes
    if not nodes:
        return program
    node_to_id = {nd: i for i, nd in enumerate(nodes)}
    step_inputs = [tuple(node_to_id[c] for c in nd.inputs) for nd in nodes]
    sym_shapes = _program_sym_shapes(
        program, dynamic_axes, index_target_symbols=index_target_symbols
    )
    weights = weight_feeds or {}
    dep_rt = [False] * len(nodes)
    for i, nd in enumerate(nodes):
        if nd.op == "input":
            nm = nd.attrs.get("name", "")
            dep_rt[i] = (nm in dynamic_axes) or (nm not in weights)
        else:
            dep_rt[i] = any(dep_rt[c] for c in step_inputs[i])

    support_map, _, _ = _propagate_support_over_steps(
        nodes,
        step_inputs,
        sym_shapes,
        dep_rt,
        weights,
        max_static_elems=max_static_elems,
        max_terms=max_terms,
    )

    # Stage 0: Demand-driven sparse contraction compaction.
    # When a dense binary batched-NT einsum `(*batch, M, K) @ (*batch, N, K) -> (*batch, M, N)`
    # has a backward StaticSupport demand mask with <= 75% live entries, rewrite it
    # directly into a compact `sampled_contract` + `scatter_add` -> `reshape`.
    # The linear-chain compaction loop immediately below then collapses the
    # `scatter_add` and downstream gather/add chains directly onto the compact Q-wide output.
    class _StepProxyC:
        __slots__ = ("inputs", "node")

        def __init__(self, nd: tensor_ir.Node, ins: tuple[int, ...]) -> None:
            self.node = nd
            self.inputs = ins

    class _PlanProxyC:
        __slots__ = ("inputs", "steps")

        def __init__(self, st_list: list[_StepProxyC]) -> None:
            self.steps = st_list
            self.inputs = tuple(
                idx for idx, st in enumerate(st_list) if st.node.op == "input"
            )

    _plan_p = _PlanProxyC(
        [_StepProxyC(nd, step_inputs[idx]) for idx, nd in enumerate(nodes)]
    )
    _, _, demand_masks = analyze_plan_static_support(
        _plan_p,
        sym_shapes,
        dep_rt,
        weight_feeds=weights,
        max_static_elems=max_static_elems,
    )
    if demand_masks:
        return _compact_with_optional_sampled_contracts(
            program,
            dynamic_axes=dynamic_axes,
            weights=weights,
            index_target_symbols=index_target_symbols,
            max_static_elems=max_static_elems,
            max_terms=max_terms,
            demand_masks=demand_masks,
            excluded_sc_ids=frozenset(),
        )
    if not support_map:
        return program
    compacted = _compact_stage1_linear_chains(
        program,
        nodes=nodes,
        step_inputs=step_inputs,
        sym_shapes=sym_shapes,
        support_map=support_map,
        max_static_elems=max_static_elems,
    )
    return _compact_stage2_block_sparse_einsums(
        compacted,
        dynamic_axes=dynamic_axes,
        weights=weights,
        index_target_symbols=index_target_symbols,
        max_static_elems=max_static_elems,
        max_terms=max_terms,
    )


def _compact_with_optional_sampled_contracts(
    program: typing.Any,
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    weights: typing.Mapping[str, typing.Any],
    index_target_symbols: typing.Mapping[str, str] | None,
    max_static_elems: int,
    max_terms: int,
    demand_masks: typing.Mapping[
        int, tuple[str | None, int | None, tuple[int, ...], typing.Sequence[int]]
    ],
    excluded_sc_ids: frozenset[int],
) -> typing.Any:
    """Stage 0 + Stage 1 compaction with zero-surviving-wrapper guarantee.

    Rewrites demand-masked dense NT ``einsum`` nodes into compact
    ``sampled_contract`` + temporary ``scatter_add``/``reshape`` bridges, then
    runs Stage 1 linear-chain compaction. Any Stage-0 rewrite whose temporary
    ``scatter_add`` bridge was NOT completely eliminated by Stage 1 is rolled
    back so ``sampled_contract`` never leaves extra dense scatter kernels.
    """
    from ..ir.program import Program
    from .optimize import optimize

    orig_nodes = program.nodes
    orig_sym_shapes = _program_sym_shapes(
        program, dynamic_axes, index_target_symbols=index_target_symbols
    )
    sc_repl: dict[tensor_ir.Node, tensor_ir.Node] = {}
    sc_new_nodes: list[tensor_ir.Node] = []
    sc_wrapper_to_orig: dict[tensor_ir.Node, int] = {}
    sc_changed = False
    for i, nd in enumerate(orig_nodes):
        cur_in = tuple(sc_repl.get(c, c) for c in nd.inputs)
        rewritten_sc: tensor_ir.Node | None = None
        if (
            i not in excluded_sc_ids
            and nd.op == "einsum"
            and i in demand_masks
            and len(cur_in) == 2
            and nd.spec.dtype in ("float32", "float64")
            and not nd.spec.symmetries
            and len(nd.spec.shape) >= 2
        ):
            lbls = nd.attrs["labels"]
            out_l = nd.attrs["output"]
            l0, l1 = lbls[0], lbls[1]
            lhs_n: tensor_ir.Node = cur_in[0]
            rhs_n: tensor_ir.Node = cur_in[1]
            if (
                len(l0) == len(out_l)
                and len(l1) == len(out_l)
                and l0[:-2] == out_l[:-2]
                and l1[:-2] == out_l[:-2]
                and l0[-1] == l1[-1]
                and l0[-1] not in out_l
                and lhs_n.spec.shape[-1] >= 4
            ):
                matched_sc = True
                if out_l[-2] == l0[-2] and out_l[-1] == l1[-2]:
                    pass
                elif out_l[-2] == l1[-2] and out_l[-1] == l0[-2]:
                    lhs_n, rhs_n = rhs_n, lhs_n
                else:
                    matched_sc = False
                if matched_sc:
                    _dsym, _dax, _dsh, _dvals = demand_masks[i]
                    m_sc = int(nd.spec.shape[-2])
                    n_sc = int(nd.spec.shape[-1])
                    if len(_dvals) == m_sc * n_sc and m_sc * n_sc <= max_static_elems:
                        live_flat = [q for q, v in enumerate(_dvals) if bool(v)]
                        if 0 < len(live_flat) <= int(0.75 * m_sc * n_sc):
                            r_idx = tuple(q // n_sc for q in live_flat)
                            c_idx = tuple(q % n_sc for q in live_flat)
                            q_len = len(live_flat)
                            q_ind = tensor_ir.Index(
                                f"sc_q_{i}",
                                IndexSpace(
                                    f"_static_support_dim_{q_len}",
                                    "auxiliary",
                                    q_len,
                                ),
                            )
                            flat_ind = tensor_ir.Index(
                                f"sc_flat_{i}",
                                IndexSpace(
                                    f"_static_support_dim_{m_sc * n_sc}",
                                    "auxiliary",
                                    m_sc * n_sc,
                                ),
                            )
                            sc_nd = tensor_ir.sampled_contract(
                                lhs_n,
                                rhs_n,
                                r_idx,
                                c_idx,
                                q_ind,
                                coefficient=Fraction(*nd.attrs["coefficient"]),
                            )
                            sc_new_nodes.append(sc_nd)
                            sc_ax = len(sc_nd.spec.indices) - 1
                            sc_sc = tensor_ir.scatter_add(
                                sc_nd, sc_ax, tuple(live_flat), flat_ind
                            )
                            sc_new_nodes.append(sc_sc)
                            sc_rs = tensor_ir.reshape(sc_sc, nd.spec.indices)
                            sc_new_nodes.append(sc_rs)
                            sc_wrapper_to_orig[sc_sc] = i
                            rewritten_sc = sc_rs
        if rewritten_sc is not None:
            sc_repl[nd] = rewritten_sc
            sc_changed = True
        elif cur_in != nd.inputs:
            rebuilt_sc = tensor_ir.Node(nd.op, cur_in, nd.spec, nd.attributes)
            sc_repl[nd] = rebuilt_sc
            sc_new_nodes.append(rebuilt_sc)
        else:
            sc_new_nodes.append(nd)

    work_prog = (
        optimize(
            Program(
                {k: sc_repl.get(v, v) for k, v in program.outputs.items()},
                tuple(dict.fromkeys(sc_new_nodes)),
            )
        )
        if sc_changed
        else program
    )
    nodes = work_prog.nodes
    node_to_id = {nd: idx for idx, nd in enumerate(nodes)}
    step_inputs = [tuple(node_to_id[c] for c in nd.inputs) for nd in nodes]
    sym_shapes = (
        _program_sym_shapes(
            work_prog, dynamic_axes, index_target_symbols=index_target_symbols
        )
        if sc_changed
        else orig_sym_shapes
    )
    dep_rt = [False] * len(nodes)
    for idx, nd in enumerate(nodes):
        if nd.op == "input":
            nm = nd.attrs.get("name", "")
            dep_rt[idx] = (nm in dynamic_axes) or (nm not in weights)
        else:
            dep_rt[idx] = any(dep_rt[c] for c in step_inputs[idx])
    support_map, _, _ = _propagate_support_over_steps(
        nodes,
        step_inputs,
        sym_shapes,
        dep_rt,
        weights,
        max_static_elems=max_static_elems,
        max_terms=max_terms,
    )
    if not support_map:
        return program if sc_changed else work_prog
    compacted = _compact_stage1_linear_chains(
        work_prog,
        nodes=nodes,
        step_inputs=step_inputs,
        sym_shapes=sym_shapes,
        support_map=support_map,
        max_static_elems=max_static_elems,
    )
    if sc_changed:
        final_set = set(compacted.nodes)
        surviving = {
            orig_id
            for sc_wrap, orig_id in sc_wrapper_to_orig.items()
            if sc_wrap in final_set
        }
        if surviving:
            return _compact_with_optional_sampled_contracts(
                program,
                dynamic_axes=dynamic_axes,
                weights=weights,
                index_target_symbols=index_target_symbols,
                max_static_elems=max_static_elems,
                max_terms=max_terms,
                demand_masks=demand_masks,
                excluded_sc_ids=excluded_sc_ids | surviving,
            )
    return _compact_stage2_block_sparse_einsums(
        compacted,
        dynamic_axes=dynamic_axes,
        weights=weights,
        index_target_symbols=index_target_symbols,
        max_static_elems=max_static_elems,
        max_terms=max_terms,
    )


def _compact_stage1_linear_chains(
    program: typing.Any,
    *,
    nodes: tuple[tensor_ir.Node, ...],
    step_inputs: list[tuple[int, ...]],
    sym_shapes: list[tuple[SymDim, ...]],
    support_map: dict[int, StaticSupport],
    max_static_elems: int,
) -> typing.Any:
    from ..ir.program import Program
    from .optimize import optimize

    consumers_of: dict[int, list[int]] = {}
    for i, ins in enumerate(step_inputs):
        for c in ins:
            consumers_of.setdefault(c, []).append(i)

    linear_ops = frozenset(
        (
            "indexed_gather",
            "gather",
            "slice",
            "scatter_add",
            "add",
            "neg",
            "scale",
            "reshape",
            "transpose",
            "concat",
            "stop_gradient",
        )
    )
    projection_ops = frozenset(("indexed_gather", "gather", "scatter_add"))
    nonview_wide_ops = frozenset(
        ("scatter_add", "add", "transpose", "concat", "runtime_indexed_scatter_add")
    )

    def _static_size(idx: int) -> int:
        sp = _split_sym_shape(sym_shapes[idx], max_static_elems=max_static_elems)
        if sp is None:
            return -1
        return math.prod(sp[2]) if sp[2] else 1

    # Track the maximum static width of any non-view linear op (scatter_add, add,
    # transpose, concat) along each node's affine chain back to its StaticSupport
    # leaf sources. Pure contiguous slices / direct gathers from a leaf are never
    # rewritten so float4 slice vectorization and BSS CSR matchers remain intact.
    max_nonview_anc_width: dict[int, int] = {}
    for i, nd in enumerate(nodes):
        if i not in support_map or nd.op not in linear_ops:
            continue
        sup_i = support_map[i]
        leaf_ids = sup_i.source_ids()
        best_w = 0
        for c in step_inputs[i]:
            if c in leaf_ids:
                continue
            if nodes[c].op in nonview_wide_ops:
                wc = _static_size(c)
                best_w = max(best_w, wc)
            if c in max_nonview_anc_width and max_nonview_anc_width[c] > best_w:
                best_w = max_nonview_anc_width[c]
        max_nonview_anc_width[i] = best_w

    def _fresh_idx(name: str, extent: int, used: set[str]) -> tensor_ir.Index:
        cand = name
        sfx = 0
        while cand in used:
            cand = f"{name}_{sfx}"
            sfx += 1
        used.add(cand)
        return tensor_ir.Index(
            cand, IndexSpace(f"_static_support_dim_{extent}", "auxiliary", extent)
        )

    repl: dict[tensor_ir.Node, tensor_ir.Node] = {}
    new_nodes: list[tensor_ir.Node] = []
    changed = False

    def _get(nd: tensor_ir.Node) -> tensor_ir.Node:
        return repl.get(nd, nd)

    # Cache flat (sym, flat_sz) views of leaf source nodes to share reshapes.
    flat_cache: dict[int, tensor_ir.Node] = {}

    def _flat_source(src_id: int, expect_sym_ax: int | None) -> tensor_ir.Node:
        if src_id in flat_cache:
            return flat_cache[src_id]
        src_nd = _get(nodes[src_id])
        sp_s = _split_sym_shape(sym_shapes[src_id], max_static_elems=max_static_elems)
        assert sp_s is not None
        s_sz = math.prod(sp_s[2]) if sp_s[2] else 1
        if expect_sym_ax is None:
            target_idxs = (
                src_nd.spec.indices
                if len(src_nd.spec.indices) == 1
                else (
                    tensor_ir.Index(
                        f"sflat_{src_id}",
                        IndexSpace(f"_static_support_dim_{s_sz}", "auxiliary", s_sz),
                    ),
                )
            )
        else:
            assert expect_sym_ax == 0
            if len(src_nd.spec.indices) == 2:
                target_idxs = src_nd.spec.indices
            else:
                lead = src_nd.spec.indices[0]
                used = {lead.name}
                target_idxs = (lead, _fresh_idx(f"sflat_{src_id}", s_sz, used))
        if src_nd.spec.indices != target_idxs:
            flat_nd = tensor_ir.reshape(src_nd, target_idxs)
            new_nodes.append(flat_nd)
        else:
            flat_nd = src_nd
        flat_cache[src_id] = flat_nd
        return flat_nd

    for i, nd in enumerate(nodes):
        cur_in = tuple(_get(c) for c in nd.inputs)
        rewritten: tensor_ir.Node | None = None
        if (
            nd.op in projection_ops
            and i in support_map
            and not nd.spec.symmetries
            and nd.spec.dtype == "float32"
        ):
            sup = support_map[i]
            # Only compact outputs with leading dynamic axis (sym_ax == 0) or static.
            if (
                sup.sym_ax in (None, 0)
                and all(e is not None for e in sup.entries)
                and all(e is not None and e.const == _FRAC_ZERO for e in sup.entries)
            ):
                out_sz = len(sup.entries)
                leaf_ids = sup.source_ids()
                # Require a strictly wider non-view linear intermediate along the
                # chain (e.g. scatter_add/add/transpose of width 81 -> 25/9, or
                # 49 -> 13) and all leaves compatible with leading sym_ax.
                anc_w = max_nonview_anc_width.get(i, 0)
                # Also allow compacting when parent is an intermediate linear chain
                # (len >= 2 hops from leaves) that crosses a wider tensor than out_sz.
                direct_ins = set(step_inputs[i])
                has_non_leaf_in = bool(direct_ins - leaf_ids)
                leaves_ok = (
                    bool(leaf_ids)
                    and len(leaf_ids) <= 32
                    and all(
                        not nodes[lid].spec.symmetries
                        and (
                            split := _split_sym_shape(
                                sym_shapes[lid], max_static_elems=max_static_elems
                            )
                        )
                        is not None
                        and split[0] == sup.sym
                        and split[1] == sup.sym_ax
                        for lid in leaf_ids
                    )
                )
                if has_non_leaf_in and anc_w > out_sz and leaves_ok:
                    # Group terms by (src_id, coeff): list of (dst_q, src_flat).
                    grouped: dict[tuple[int, Fraction], list[tuple[int, int]]] = {}
                    for dst_q, entry in enumerate(sup.entries):
                        assert entry is not None
                        for sid, sflat, cf in entry.terms:
                            grouped.setdefault((sid, cf), []).append((dst_q, sflat))
                    # Only rewrite if total compact gather footprint is strictly
                    # smaller than the bypassed intermediate width (or breaks a
                    # multi-source wide scatter/add).
                    compact_axis = 0 if sup.sym_ax is None else 1
                    used_names: set[str] = (
                        {nd.spec.indices[0].name} if sup.sym_ax == 0 else set()
                    )
                    out_flat_idx = _fresh_idx(f"cflat_{i}", out_sz, used_names)
                    contribs: list[tuple[tensor_ir.Node, Fraction]] = []
                    for (sid, cf), pairs in sorted(grouped.items()):
                        src_flat = _flat_source(sid, sup.sym_ax)
                        # Check if pairs cover 0..out_sz-1 exactly once each (pure gather!).
                        if len(pairs) == out_sz and [dq for dq, _ in pairs] == list(
                            range(out_sz)
                        ):
                            pos_g = tuple(sp for _, sp in pairs)
                            if src_flat.spec.shape[
                                compact_axis
                            ] == out_sz and pos_g == tuple(range(out_sz)):
                                contribs.append((src_flat, cf))
                            else:
                                g_nd = tensor_ir.indexed_gather(
                                    src_flat, compact_axis, pos_g, out_flat_idx
                                )
                                new_nodes.append(g_nd)
                                contribs.append((g_nd, cf))
                        else:
                            # Compact gather of ONLY the live source elements, then
                            # scatter_add directly into out_sz (keeping cross-region
                            # gather buffers minimal!).
                            uniq_src = tuple(sp for _, sp in pairs)
                            dst_pos = tuple(dq for dq, _ in pairs)
                            mid_idx = _fresh_idx(
                                f"cmid_{i}_{sid}", len(uniq_src), used_names
                            )
                            g_nd = tensor_ir.indexed_gather(
                                src_flat, compact_axis, uniq_src, mid_idx
                            )
                            new_nodes.append(g_nd)
                            sc_nd = tensor_ir.scatter_add(
                                g_nd, compact_axis, dst_pos, out_flat_idx
                            )
                            new_nodes.append(sc_nd)
                            contribs.append((sc_nd, cf))
                    if contribs:
                        if len(contribs) == 1:
                            res_nd, cf0 = contribs[0]
                            if cf0 != _FRAC_ONE:
                                res_nd = tensor_ir.add(res_nd, coefficients=(cf0,))
                                new_nodes.append(res_nd)
                        else:
                            res_nd = tensor_ir.add(
                                *(c[0] for c in contribs),
                                coefficients=tuple(c[1] for c in contribs),
                            )
                            new_nodes.append(res_nd)
                        if res_nd.spec != nd.spec:
                            res_nd = tensor_ir.Node("reshape", (res_nd,), nd.spec)
                            new_nodes.append(res_nd)
                        rewritten = res_nd

        if rewritten is not None:
            repl[nd] = rewritten
            changed = True
        elif cur_in != nd.inputs:
            rebuilt = tensor_ir.Node(nd.op, cur_in, nd.spec, nd.attributes)
            repl[nd] = rebuilt
            new_nodes.append(rebuilt)
        else:
            new_nodes.append(nd)

    if not changed:
        return program
    out_map = {k: _get(v) for k, v in program.outputs.items()}
    return optimize(Program(out_map, tuple(dict.fromkeys(new_nodes))))


def _compact_stage2_block_sparse_einsums(
    program: typing.Any,
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    weights: typing.Mapping[str, typing.Any],
    index_target_symbols: typing.Mapping[str, str] | None,
    max_static_elems: int = 4096,
    max_terms: int = 32,
    max_density: float = 0.60,
) -> typing.Any:
    """Decompose dynamic-operand block-sparse ``einsum``s into compact sub-block GEMMs.

    When a binary batched 2D ``einsum`` contracts a dynamically assembled sparse
    operand ``A`` (via ``concat``/``scatter_add``/``gather``/``transpose``) whose
    ``StaticSupport`` reveals ``<= 60%`` nonzero block area via bipartite connected
    components (e.g. block-diagonal or zero-padded matrices with ``M * K >= 64``),
    rewrites the single dense contraction into compact per-block ``einsum`` nodes
    directly over leaf sources (dead-code-eliminating dense padded ``A`` buffers).
    """
    from ..ir.program import Program
    from .optimize import optimize

    nodes = program.nodes
    if not nodes:
        return program
    node_to_id = {nd: i for i, nd in enumerate(nodes)}
    step_inputs = [tuple(node_to_id[c] for c in nd.inputs) for nd in nodes]
    sym_shapes = _program_sym_shapes(
        program, dynamic_axes, index_target_symbols=index_target_symbols
    )
    dep_rt = [False] * len(nodes)
    for idx, nd in enumerate(nodes):
        if nd.op == "input":
            nm = nd.attrs.get("name", "")
            dep_rt[idx] = (nm in dynamic_axes) or (nm not in weights)
        else:
            dep_rt[idx] = any(dep_rt[c] for c in step_inputs[idx])
    support_map, _, _ = _propagate_support_over_steps(
        nodes,
        step_inputs,
        sym_shapes,
        dep_rt,
        weights,
        max_static_elems=max_static_elems,
        max_terms=max_terms,
    )
    if not support_map:
        return program

    def _fresh_idx(name: str, extent: int, used: set[str]) -> tensor_ir.Index:
        cand = name
        sfx = 0
        while cand in used:
            cand = f"{name}_{sfx}"
            sfx += 1
        used.add(cand)
        return tensor_ir.Index(
            cand, IndexSpace(f"_static_support_dim_{extent}", "auxiliary", extent)
        )

    repl: dict[tensor_ir.Node, tensor_ir.Node] = {}
    new_nodes: list[tensor_ir.Node] = []
    changed = False

    def _get(nd: tensor_ir.Node) -> tensor_ir.Node:
        return repl.get(nd, nd)

    for i, nd in enumerate(nodes):
        cur_in = tuple(_get(c) for c in nd.inputs)
        rewritten: tensor_ir.Node | None = None
        if (
            nd.op == "einsum"
            and len(cur_in) == 2
            and nd.spec.dtype in ("float32", "float64")
            and not nd.spec.symmetries
            and len(nd.spec.shape) == 3
        ):
            lbls = nd.attrs["labels"]
            out_l = nd.attrs["output"]
            l0, l1 = lbls[0], lbls[1]
            # Match batched 2D matrix contraction with leading dynamic batch axis:
            # `(B, M, K) @ (B, K, N) -> (B, M, N)` (and transposed variants on A/B).
            if (
                len(l0) == 3
                and len(l1) == 3
                and len(out_l) == 3
                and l0[0] == out_l[0]
                and l1[0] == out_l[0]
                and not sym_shapes[i][0].is_static
                and all(d.is_static for d in sym_shapes[i][1:])
            ):
                m_lbl, n_lbl = out_l[1], out_l[2]
                # Try both operand positions as the sparse dynamic operand.
                for sp_pos in (0, 1):
                    sp_orig_id = step_inputs[i][sp_pos]
                    sup_sp = support_map.get(sp_orig_id)
                    if (
                        sup_sp is None
                        or sup_sp.sym is None
                        or sup_sp.sym_ax != 0
                        or len(sup_sp.static_shape) != 2
                    ):
                        continue
                    sp_lbls = lbls[sp_pos]
                    dn_lbls = lbls[1 - sp_pos]
                    sp_tail = sp_lbls[1:]
                    dn_tail = dn_lbls[1:]
                    # Find contracted label k_lbl shared by sp_tail and dn_tail (not in out_l).
                    shared = [lb for lb in sp_tail if lb in dn_tail and lb not in out_l]
                    if len(shared) != 1:
                        continue
                    k_lbl = shared[0]
                    out_sp_lbls = [lb for lb in sp_tail if lb != k_lbl]
                    out_dn_lbls = [lb for lb in dn_tail if lb != k_lbl]
                    if len(out_sp_lbls) != 1 or len(out_dn_lbls) != 1:
                        continue
                    r_lbl = out_sp_lbls[0]
                    c_out_lbl = out_dn_lbls[0]
                    if {r_lbl, c_out_lbl} != {m_lbl, n_lbl}:
                        continue
                    # Logical view of sparse operand as (R_dim, K_dim)
                    sp_trans = sp_tail[0] == k_lbl
                    r_dim = (
                        sup_sp.static_shape[1] if sp_trans else sup_sp.static_shape[0]
                    )
                    k_dim = (
                        sup_sp.static_shape[0] if sp_trans else sup_sp.static_shape[1]
                    )
                    if r_dim * k_dim < 256:
                        continue
                    blocks = sup_sp.connected_blocks_2d(
                        r_dim, k_dim, transpose=sp_trans
                    )
                    if not blocks:
                        continue
                    blk_area = sum(len(rb) * len(cb) for rb, cb in blocks)
                    if blk_area > int(max_density * r_dim * k_dim):
                        continue
                    # Require meaningful structural reduction (multiple blocks or dead rows/cols).
                    all_r_cov = sum(len(rb) for rb, _ in blocks)
                    all_c_cov = sum(len(cb) for _, cb in blocks)
                    if len(blocks) < 2 and all_r_cov == r_dim and all_c_cov == k_dim:
                        continue
                    # Pre-check whether every block comes directly from a leaf source
                    # (eliminating the dense padded intermediate). Avoid exploding small
                    # SMEM-resident batched einsums (< 1024 elems) into extra gather/add
                    # steps when the dense operand cannot be dead-code-eliminated.
                    grid = sup_sp.grid_2d(r_dim, k_dim, transpose=sp_trans)
                    blk_leaf_info: list[tuple[int, list[int]] | None] = []
                    for rb, cb in blocks:
                        leaf_sid_p: int | None = None
                        leaf_flats_p: list[int] = []
                        direct_ok_p = True
                        for r_i in rb:
                            for c_i in cb:
                                ent = grid[r_i][c_i]
                                if ent is None or ent.single_term is None:
                                    direct_ok_p = False
                                    break
                                sid_e, sflat_e, cf_e = ent.single_term
                                if cf_e != _FRAC_ONE:
                                    direct_ok_p = False
                                    break
                                if leaf_sid_p is None:
                                    leaf_sid_p = sid_e
                                elif leaf_sid_p != sid_e:
                                    direct_ok_p = False
                                    break
                                leaf_flats_p.append(sflat_e)
                            if not direct_ok_p:
                                break
                        if (
                            direct_ok_p
                            and leaf_sid_p is not None
                            and not nodes[leaf_sid_p].spec.symmetries
                            and len(sym_shapes[leaf_sid_p]) >= 2
                            and sym_shapes[leaf_sid_p][0] == sym_shapes[i][0]
                            and all(d.is_static for d in sym_shapes[leaf_sid_p][1:])
                        ):
                            blk_leaf_info.append((leaf_sid_p, leaf_flats_p))
                        else:
                            blk_leaf_info.append(None)
                    all_direct_leaf = all(info is not None for info in blk_leaf_info)
                    if not all_direct_leaf and r_dim * k_dim < 1024:
                        continue
                    # Build compact per-block contractions.
                    sp_node = cur_in[sp_pos]
                    dn_node = cur_in[1 - sp_pos]
                    dn_k_ax = 1 if dn_tail[0] == k_lbl else 2
                    sp_r_ax = 2 if sp_trans else 1
                    sp_k_ax = 1 if sp_trans else 2
                    out_r_ax = 1 if r_lbl == m_lbl else 2
                    coeff_nd = Fraction(*nd.attrs["coefficient"])
                    used_names = (
                        {idx_o.name for idx_o in nd.spec.indices}
                        | {idx_o.name for idx_o in sp_node.spec.indices}
                        | {idx_o.name for idx_o in dn_node.spec.indices}
                    )
                    b_sp_idx = sp_node.spec.indices[0]
                    blk_outputs: list[tuple[tuple[int, ...], tensor_ir.Node]] = []
                    ok_blk = True
                    for b_idx, (rb, cb) in enumerate(blocks):
                        rb_idx = _fresh_idx(f"bsr_{i}_{b_idx}", len(rb), used_names)
                        cb_idx = _fresh_idx(f"bsk_{i}_{b_idx}", len(cb), used_names)
                        leaf_meta = blk_leaf_info[b_idx]
                        if leaf_meta is not None:
                            leaf_sid, leaf_flats = leaf_meta
                            leaf_nd = _get(nodes[leaf_sid])
                            used_names.update(
                                idx_o.name for idx_o in leaf_nd.spec.indices
                            )
                            leaf_st_sz = math.prod(
                                int(d.factor) for d in sym_shapes[leaf_sid][1:]
                            )
                            b_lead = leaf_nd.spec.indices[0]
                            lflat_idx = _fresh_idx(
                                f"bslf_{i}_{b_idx}", leaf_st_sz, used_names
                            )
                            if len(leaf_nd.spec.indices) != 2:
                                leaf_2d = tensor_ir.reshape(
                                    leaf_nd, (b_lead, lflat_idx)
                                )
                                new_nodes.append(leaf_2d)
                            else:
                                leaf_2d = leaf_nd
                            blk_flat_idx = _fresh_idx(
                                f"bsbf_{i}_{b_idx}", len(leaf_flats), used_names
                            )
                            a_g = tensor_ir.indexed_gather(
                                leaf_2d, 1, tuple(leaf_flats), blk_flat_idx
                            )
                            new_nodes.append(a_g)
                            a_blk = tensor_ir.reshape(a_g, (b_sp_idx, rb_idx, cb_idx))
                            new_nodes.append(a_blk)
                        else:
                            # Gather compact (rb, cb) submatrix directly from `sp_node`.
                            a_r = tensor_ir.indexed_gather(sp_node, sp_r_ax, rb, rb_idx)
                            new_nodes.append(a_r)
                            a_rk = tensor_ir.indexed_gather(a_r, sp_k_ax, cb, cb_idx)
                            new_nodes.append(a_rk)
                            if sp_trans:
                                a_blk = tensor_ir.transpose(a_rk, (0, 2, 1))
                                new_nodes.append(a_blk)
                            else:
                                a_blk = a_rk
                        b_blk = tensor_ir.indexed_gather(dn_node, dn_k_ax, cb, cb_idx)
                        new_nodes.append(b_blk)
                        # Build einsum equation for the compact block contraction.
                        dn_eq = "bkc" if dn_k_ax == 1 else "bck"
                        out_eq = "brc" if out_r_ax == 1 else "bcr"
                        y_blk = tensor_ir.einsum(
                            f"brk,{dn_eq}->{out_eq}",
                            a_blk,
                            b_blk,
                            coefficient=coeff_nd,
                        )
                        new_nodes.append(y_blk)
                        blk_outputs.append((rb, y_blk))

                    if not ok_blk or not blk_outputs:
                        continue
                    # Reassemble blocks along `out_r_ax` via `concat` (if contiguous
                    # partition of 0..r_dim-1) or `scatter_add` + `add`.
                    # Use a fresh axis name distinct from every input/output axis so
                    # `scatter_add` / `concat` never collides with `yb`'s other axes;
                    # the final reshape below restores `nd.spec` verbatim.
                    out_r_fresh = _fresh_idx(f"bso_{i}", r_dim, used_names)
                    sorted_blks = sorted(blk_outputs, key=lambda x: x[0][0])
                    is_contig_part = (
                        sum(len(rb) for rb, _ in sorted_blks) == r_dim
                        and all(
                            rb == tuple(range(rb[0], rb[0] + len(rb)))
                            for rb, _ in sorted_blks
                        )
                        and [rb[0] for rb, _ in sorted_blks]
                        == [
                            sum(len(sorted_blks[k][0]) for k in range(m))
                            for m in range(len(sorted_blks))
                        ]
                    )
                    can_concat = (
                        is_contig_part
                        and len(sorted_blks) > 1
                        and all(
                            all(
                                idx_x.space.kind == "generic"
                                for idx_x in yb.spec.indices
                            )
                            for _, yb in sorted_blks
                        )
                    )
                    if can_concat:
                        res_nd = tensor_ir.concat(
                            tuple(yb for _, yb in sorted_blks),
                            axis=out_r_ax,
                            index=out_r_fresh,
                        )
                        new_nodes.append(res_nd)
                    elif is_contig_part and len(sorted_blks) == 1:
                        res_nd = sorted_blks[0][1]
                    else:
                        sc_parts: list[tensor_ir.Node] = []
                        for rb, yb in sorted_blks:
                            sc_b = tensor_ir.scatter_add(yb, out_r_ax, rb, out_r_fresh)
                            new_nodes.append(sc_b)
                            sc_parts.append(sc_b)
                        if len(sc_parts) == 1:
                            res_nd = sc_parts[0]
                        else:
                            res_nd = tensor_ir.add(
                                *sc_parts,
                                coefficients=tuple(_FRAC_ONE for _ in sc_parts),
                            )
                            new_nodes.append(res_nd)
                    if res_nd.spec != nd.spec:
                        res_nd = tensor_ir.Node("reshape", (res_nd,), nd.spec)
                        new_nodes.append(res_nd)
                    rewritten = res_nd
                    break

        if rewritten is not None:
            repl[nd] = rewritten
            changed = True
        elif cur_in != nd.inputs:
            rebuilt = tensor_ir.Node(nd.op, cur_in, nd.spec, nd.attributes)
            repl[nd] = rebuilt
            new_nodes.append(rebuilt)
        else:
            new_nodes.append(nd)

    if not changed:
        return program
    out_map = {k: _get(v) for k, v in program.outputs.items()}
    return optimize(Program(out_map, tuple(dict.fromkeys(new_nodes))))
