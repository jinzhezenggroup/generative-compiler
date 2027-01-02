"""Planning, NodeLocal region fusion, SMEM interval packing, and CUDA index helpers.

Internal planning and scalar-expression layer backing
:mod:`generative_compiler.tensor.cuda_resident_dynamic_expr` and
:mod:`generative_compiler.tensor.cuda_resident_dynamic_emit`.
"""

from __future__ import annotations

import re
import typing
from dataclasses import dataclass
from fractions import Fraction

from generative_compiler.common.arena_pack import ArenaInterval, pack_arena_intervals

from ...backends.cpu.cpu_resident_emit import (
    _ctype,
)
from ...ir.dynamic_symbolic import (
    SymDim,
    _gemm_sym_dims,
    _sym_product,
    _sym_strides,
)
from ...opt.gemm_lowering import match_direct_gemm_axes
from ..rational_power import emit_rational_power_statements
from .cuda_dtype import scalar_type
from .cuda_gemm import gemm_contract


@dataclass(frozen=True)
class CudaResidentDynamicBundle:
    """Compiled dynamic-extent CUDA C++ source, external weight blob, and metadata."""

    cuda_source: str
    weights_blob: bytes
    manifest: dict[str, typing.Any]


@dataclass(frozen=True)
class _NodeLocalRegion:
    region_id: int
    steps: tuple[int, ...]
    external_outputs: frozenset[int]
    smem_offsets: dict[int, int]  # step_idx -> float offset inside per-row SMEM
    smem_floats: int
    is_vec_ew: bool
    vec_width: int
    sym_name: str = "N"
    remat_steps: tuple[int, ...] = ()
    smem_aliases: frozenset[int] = frozenset()
    smem_inlines: frozenset[int] = frozenset()
    smem_alias_targets: tuple[tuple[int, int], ...] = ()


def _leading_sym_axis(shape: tuple[SymDim, ...], node_sym: str) -> int | None:
    """Return axis index of ``node_sym`` if all preceding axes are static size 1
    and all following axes are static, else ``None``."""
    for ax, d in enumerate(shape):
        if d.sym == node_sym:
            return ax if all(x.is_static for x in shape[ax + 1 :]) else None
        if not (d.is_static and d.factor == 1):
            return None
    return None


def _single_sym_axis(shape: tuple[SymDim, ...], node_sym: str) -> int | None:
    """Return axis index of ``node_sym`` if it is the sole dynamic axis in
    ``shape``, all other axes are static, and either all preceding axes have
    size 1 (leading symbol) or the symbolic axis itself has factor 1
    (``(B_static, node_sym, W)`` layout)."""
    found: int | None = None
    pre_prod = 1
    for ax, d in enumerate(shape):
        if d.sym == node_sym:
            if found is not None:
                return None
            found = ax
        elif d.is_static:
            if found is None:
                pre_prod *= int(d.factor)
        else:
            return None
    if found is None:
        return None
    if pre_prod > 1 and int(shape[found].factor) != 1:
        return None
    return found


def _nonlead_sym_layout(
    shape: tuple[SymDim, ...], node_sym: str
) -> tuple[int, int] | None:
    """Return ``(b_static, w_tail)`` when ``node_sym`` is a non-leading axis
    with static outer batch ``b_static > 1`` and static trailing width
    ``w_tail >= 1`` (shape layout ``(b_static, node_sym, w_tail)``), else ``None``."""
    ax = _single_sym_axis(shape, node_sym)
    if ax is None:
        return None
    b_static = 1
    for d in shape[:ax]:
        b_static *= int(d.factor)
    if b_static <= 1:
        return None
    w_tail = 1
    for d in shape[ax + 1 :]:
        w_tail *= int(d.factor)
    return b_static, w_tail


def _hbm_node_offset_expr(
    node_var: str,
    flat_expr: str,
    shape: tuple[SymDim, ...],
    node_sym: str,
    sym_ids: typing.Mapping[str, int],
) -> str:
    """Return the global linear element offset expression in a row-major HBM
    buffer for local index ``flat_expr`` of node ``node_var``.

    Handles both leading-symbol ``(node_sym, W)`` layouts (``node_var * W + j``)
    and non-leading ``(B_static, node_sym, w_tail)`` layouts
    (``((j / w_tail) * sym + node_var) * w_tail + (j % w_tail)``).
    """
    nl = _nonlead_sym_layout(shape, node_sym)
    if nl is None:
        inner = int(_sym_product(shape).factor)
        flat_rhs = flat_expr if flat_expr.isidentifier() else f"({flat_expr})"
        return f"static_cast<size_t>({node_var}) * {inner}ULL + {flat_rhs}"
    _b_static, w_tail = nl
    sym_e = f"static_cast<size_t>(sym{sym_ids[node_sym]})"
    if w_tail == 1:
        return f"static_cast<size_t>({flat_expr}) * {sym_e} + static_cast<size_t>({node_var})"
    if (w_tail & (w_tail - 1)) == 0:
        sh = w_tail.bit_length() - 1
        mask = w_tail - 1
        return (
            f"(((static_cast<size_t>({flat_expr}) >> {sh}u) * {sym_e}"
            f" + static_cast<size_t>({node_var})) << {sh}u)"
            f" + (static_cast<size_t>({flat_expr}) & {mask}ULL)"
        )
    return (
        f"((static_cast<size_t>({flat_expr}) / {w_tail}ULL) * {sym_e}"
        f" + static_cast<size_t>({node_var})) * {w_tail}ULL"
        f" + (static_cast<size_t>({flat_expr}) % {w_tail}ULL)"
    )


def _is_order_preserving_transpose(
    in_shape: tuple[SymDim, ...], axes: typing.Sequence[int]
) -> bool:
    """Return True if ``transpose(axes)`` preserves the relative order of all
    non-unit axes (making it a zero-copy identity in flat row-major memory)."""
    non_unit_in = [
        ax for ax, d in enumerate(in_shape) if not (d.is_static and d.factor == 1)
    ]
    non_unit_perm = [
        int(ax)
        for ax in axes
        if not (in_shape[int(ax)].is_static and in_shape[int(ax)].factor == 1)
    ]
    return non_unit_perm == non_unit_in


def _local_eff_shape(
    shape: tuple[SymDim, ...], node_sym: str | None
) -> tuple[bool, tuple[SymDim, ...]]:
    """Return ``(is_local, eff_shape)`` replacing the single ``node_sym`` axis
    (leading or non-leading ``(B_static, node_sym, W)``) with its static factor."""
    if node_sym is None or not shape:
        return False, shape
    ax = _single_sym_axis(shape, node_sym)
    if ax is None:
        return False, shape
    return True, (*shape[:ax], SymDim(None, shape[ax].factor), *shape[ax + 1 :])


# ---------------------------------------------------------------------------
# Algebraic register-array subscript simplifier for unrolled NodeLocal loops
# ---------------------------------------------------------------------------

_REG_IDX_TOKEN_RE = re.compile(
    r"\s*(>>|<<|[+\-*/%&()]|[0-9]+(?:[uU][lL]{0,2}|[lL]{1,2})?|[A-Za-z_]\w*)"
)


def _parse_int_expr(text: str) -> tuple | None:
    """Parse a restricted unsigned C integer expression into a small AST."""
    tokens: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        if text[pos].isspace():
            pos += 1
            continue
        m = _REG_IDX_TOKEN_RE.match(text, pos)
        if m is None:
            return None
        tokens.append(m.group(1))
        pos = m.end()
    if not tokens:
        return None
    idx = [0]

    def peek() -> str | None:
        return tokens[idx[0]] if idx[0] < len(tokens) else None

    def parse_bitand() -> tuple | None:
        lhs = parse_shift()
        if lhs is None:
            return None
        while peek() == "&":
            idx[0] += 1
            rhs = parse_shift()
            if rhs is None:
                return None
            lhs = ("&", lhs, rhs)
        return lhs

    def parse_shift() -> tuple | None:
        lhs = parse_add()
        if lhs is None:
            return None
        while peek() in (">>", "<<"):
            op = tokens[idx[0]]
            idx[0] += 1
            rhs = parse_add()
            if rhs is None:
                return None
            lhs = (op, lhs, rhs)
        return lhs

    def parse_add() -> tuple | None:
        lhs = parse_mul()
        if lhs is None:
            return None
        while peek() in ("+", "-"):
            op = tokens[idx[0]]
            idx[0] += 1
            rhs = parse_mul()
            if rhs is None:
                return None
            lhs = (op, lhs, rhs)
        return lhs

    def parse_mul() -> tuple | None:
        lhs = parse_atom()
        if lhs is None:
            return None
        while peek() in ("*", "/", "%"):
            op = tokens[idx[0]]
            idx[0] += 1
            rhs = parse_atom()
            if rhs is None:
                return None
            lhs = (op, lhs, rhs)
        return lhs

    def parse_atom() -> tuple | None:
        tok = peek()
        if tok is None:
            return None
        if tok == "(":
            idx[0] += 1
            inner = parse_bitand()
            if inner is None or peek() != ")":
                return None
            idx[0] += 1
            return inner
        idx[0] += 1
        if tok[0].isdigit():
            digits = tok.rstrip("uUlL")
            return ("const", int(digits))
        if tok[0].isalpha() or tok[0] == "_":
            return ("var", tok)
        return None

    ast = parse_bitand()
    if ast is None or idx[0] != len(tokens):
        return None
    return ast


def _ast_const(node: tuple) -> int | None:
    return node[1] if node[0] == "const" else None


def _ast_add(a: tuple, b: tuple) -> tuple:
    ca, cb = _ast_const(a), _ast_const(b)
    if ca is not None and cb is not None:
        return ("const", ca + cb)
    if ca == 0:
        return b
    if cb == 0:
        return a
    return ("+", a, b)


def _ast_sub(a: tuple, b: tuple) -> tuple:
    ca, cb = _ast_const(a), _ast_const(b)
    if ca is not None and cb is not None and ca >= cb:
        return ("const", ca - cb)
    if cb == 0:
        return a
    return ("-", a, b)


def _ast_mul_const(a: tuple, c: int) -> tuple:
    if c == 0:
        return ("const", 0)
    if c == 1:
        return a
    ca = _ast_const(a)
    if ca is not None:
        return ("const", ca * c)
    return ("*", a, ("const", c))


def _ast_mod_const(a: tuple, m: int) -> tuple:
    if m == 1:
        return ("const", 0)
    ca = _ast_const(a)
    if ca is not None:
        return ("const", ca % m)
    if (m & (m - 1)) == 0:
        return ("&", a, ("const", m - 1))
    return ("%", a, ("const", m))


def _ast_to_cuda(node: tuple) -> str:
    kind = node[0]
    if kind == "const":
        return f"{node[1]}u"
    if kind == "var":
        return node[1]
    op, lhs, rhs = node
    return f"({_ast_to_cuda(lhs)} {op} {_ast_to_cuda(rhs)})"


def _decompose_divmod_pow2(
    node: tuple,
    *,
    row_node: tuple,
    lane_vars: frozenset[str],
    shift: int,
) -> tuple[tuple, tuple | None] | None:
    """Decompose non-negative integer AST ``node`` as ``q * W + r`` with
    ``W = 1 << shift`` and ``0 <= r < W``.

    Returns ``(q_ast, r_ast_or_lane)`` where ``r == ("const", 0)`` denotes an
    exact multiple of ``W``, ``r == ("const", c)`` denotes a known constant
    remainder ``0 <= c < W``, and ``r is None`` denotes an arbitrary runtime
    remainder strictly bounded in ``[0, W)`` (e.g. ``l_lane`` or ``x & (W-1)``).
    Returns ``None`` if the remainder cannot be proven to lie in ``[0, W)``.
    """
    w = 1 << shift
    mask = w - 1
    kind = node[0]
    if kind == "const":
        c = node[1]
        if c < 0:
            return None
        return ("const", c // w), ("const", c % w)
    if kind == "var":
        if node[1] in lane_vars:
            return row_node, None
        return None
    op, lhs, rhs = node
    if op == "+":
        dl = _decompose_divmod_pow2(
            lhs, row_node=row_node, lane_vars=lane_vars, shift=shift
        )
        dr = _decompose_divmod_pow2(
            rhs, row_node=row_node, lane_vars=lane_vars, shift=shift
        )
        if dl is None or dr is None:
            return None
        ql, rl = dl
        qr, rr = dr
        cl = _ast_const(rl) if rl is not None else None
        cr = _ast_const(rr) if rr is not None else None
        if cl == 0:
            return _ast_add(ql, qr), rr
        if cr == 0:
            return _ast_add(ql, qr), rl
        if cl is not None and cr is not None:
            s = cl + cr
            return _ast_add(_ast_add(ql, qr), ("const", s // w)), ("const", s % w)
        return None
    if op == "*":
        cl, cr = _ast_const(lhs), _ast_const(rhs)
        if cr is not None and cr > 0 and (cr % w) == 0:
            lhs_s = _simplify_shifts_in_ast(
                lhs, row_node=row_node, lane_vars=lane_vars, shift=shift
            )
            return _ast_mul_const(lhs_s, cr // w), ("const", 0)
        if cl is not None and cl > 0 and (cl % w) == 0:
            rhs_s = _simplify_shifts_in_ast(
                rhs, row_node=row_node, lane_vars=lane_vars, shift=shift
            )
            return _ast_mul_const(rhs_s, cl // w), ("const", 0)
        return None
    if op == "%":
        cr = _ast_const(rhs)
        if cr is not None and cr > 0 and (cr % w) == 0:
            dl = _decompose_divmod_pow2(
                lhs, row_node=row_node, lane_vars=lane_vars, shift=shift
            )
            if dl is None:
                return None
            ql, rl = dl
            return _ast_mod_const(ql, cr // w), rl
        return None
    if op == "&":
        cr = _ast_const(rhs)
        if cr is None:
            return None
        if cr == mask:
            return ("const", 0), None
        m = cr + 1
        if m > 0 and (m & (m - 1)) == 0 and m >= w:
            dl = _decompose_divmod_pow2(
                lhs, row_node=row_node, lane_vars=lane_vars, shift=shift
            )
            if dl is None:
                return None
            ql, rl = dl
            return _ast_mod_const(ql, m // w), rl
        return None
    if op == "<<":
        cr = _ast_const(rhs)
        if cr is not None and cr >= shift:
            lhs_s = _simplify_shifts_in_ast(
                lhs, row_node=row_node, lane_vars=lane_vars, shift=shift
            )
            return _ast_mul_const(lhs_s, 1 << (cr - shift)), ("const", 0)
        return None
    return None


def _simplify_shifts_in_ast(
    node: tuple,
    *,
    row_node: tuple,
    lane_vars: frozenset[str],
    shift: int,
) -> tuple:
    """Recursively simplify ``E >> shift`` subtrees inside an integer AST."""
    kind = node[0]
    if kind in ("const", "var"):
        return node
    op, lhs, rhs = node
    if op == ">>" and _ast_const(rhs) == shift:
        dec = _decompose_divmod_pow2(
            lhs, row_node=row_node, lane_vars=lane_vars, shift=shift
        )
        if dec is not None:
            return dec[0]
    lhs_s = _simplify_shifts_in_ast(
        lhs, row_node=row_node, lane_vars=lane_vars, shift=shift
    )
    rhs_s = _simplify_shifts_in_ast(
        rhs, row_node=row_node, lane_vars=lane_vars, shift=shift
    )
    if op == "+":
        return _ast_add(lhs_s, rhs_s)
    if op == "-":
        return _ast_sub(lhs_s, rhs_s)
    return (op, lhs_s, rhs_s)


def _simplify_reg_array_subscripts(
    code: str,
    *,
    row_var: str | None,
    lane_var: str = "j",
    shift: int = 5,
) -> str:
    """Algebraically simplify ``reg_s<id>[<expr>]`` subscripts inside an
    unrolled NodeLocal loop where ``lane_var == (row_var << shift) + l_lane``
    and ``0 <= l_lane < (1 << shift)`` (or ``row_var is None`` for ``0 <= j < 1<<shift``).

    Eliminates runtime-lane dependence inside register-array indices such as
    ``((j % 192u) >> 5u)`` -> ``(_r % 6u)`` so NVCC constant-folds every
    unrolled subscript and avoids spilling the register array to local stack.
    """
    if "reg_s" not in code or "[" not in code:
        return code
    # Collect local alias variables of `lane_var` (e.g. `const unsigned int z_0 = static_cast<unsigned int>(j);`).
    lane_aliases: set[str] = {lane_var}
    alias_pat = re.compile(
        r"const\s+unsigned\s+int\s+(z_\d+)\s*=\s*(?:static_cast<unsigned\s+int>\(\s*)?([A-Za-z_]\w*)\s*\)?\s*;"
    )
    for m_al in alias_pat.finditer(code):
        if m_al.group(2) in lane_aliases:
            lane_aliases.add(m_al.group(1))
    lane_vars = frozenset(lane_aliases)
    row_node: tuple = ("var", row_var) if row_var is not None else ("const", 0)
    sub_pat = re.compile(r"(reg_s\d+\[)([^\[\]]+)(\])")

    def _repl(match: re.Match[str]) -> str:
        prefix_s, expr_s, suffix_s = match.group(1), match.group(2), match.group(3)
        ast = _parse_int_expr(expr_s)
        if ast is None:
            return match.group(0)
        simp = _simplify_shifts_in_ast(
            ast, row_node=row_node, lane_vars=lane_vars, shift=shift
        )
        # Only replace if simplification eliminated `lane_vars` from the subscript
        # (proving compile-time unrollability without depending on runtime l_lane).
        rendered = _ast_to_cuda(simp)
        if rendered.startswith("(") and rendered.endswith(")"):
            # Strip one pair of redundant outer parentheses inside `[...]`.
            depth = 0
            balanced = True
            for ci, ch in enumerate(rendered):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and ci != len(rendered) - 1:
                        balanced = False
                        break
            if balanced:
                rendered = rendered[1:-1]
        if any(re.search(rf"\b{re.escape(lv)}\b", rendered) for lv in lane_vars):
            return match.group(0)
        return f"{prefix_s}{rendered}{suffix_s}"

    return sub_pat.sub(_repl, code)


def _emit_cuda_rational_power(
    v_expr: str,
    exponent: tuple[int, int] | Fraction,
    *,
    dtype: str,
    ty: str,
    preamble: list[str],
    tmp_counter: list[int],
) -> str:
    """Lower positive-base rational ``power`` to CUDA sqrt/cbrt/rsqrt ops."""
    tid = tmp_counter[0]
    tmp_counter[0] += 1
    base_var = f"pwb_{tid}"
    suf = "f" if dtype == "float32" else ""
    lowered = emit_rational_power_statements(
        base_var,
        exponent,
        ctype=ty,
        one_literal="1.0f" if dtype == "float32" else "1.0",
        mul=lambda lhs, rhs: f"(({lhs}) * ({rhs}))",
        div=lambda lhs, rhs: f"(({lhs}) / ({rhs}))",
        sqrt=lambda arg: f"sqrt{suf}({arg})",
        cbrt=lambda arg: f"cbrt{suf}({arg})",
        rsqrt=lambda arg: f"rsqrt{suf}({arg})",
        prefix=f"pw_{tid}",
    )
    if lowered is not None:
        setup_lines, expr = lowered
        if expr == base_var and not setup_lines:
            return v_expr
        if setup_lines or base_var in expr:
            preamble.append(f"const {ty} {base_var} = {v_expr};")
            preamble.extend(setup_lines)
        return expr
    fn = "powf" if dtype == "float32" else "pow"
    return f"{fn}({v_expr}, {_cuda_lit(dtype, exponent)})"


def _cuda_lit(dtype: str, value: typing.Any) -> str:
    """Spell a TensorIR scalar literal using the shared DFT ``cuda_dtype`` contract."""
    if dtype == "bool":
        return "true" if bool(value) else "false"
    if dtype == "int64":
        return f"{int(value)}LL"
    sc = scalar_type(dtype)
    if isinstance(value, tuple):
        return sc.literal(value)
    fval = float(value)
    if dtype == "float32":
        return f"{fval:.9e}{sc.suffix}"
    return f"{fval:.17e}{sc.suffix}"


def _cuda_cast(expr: str, src_dtype: str, dst_dtype: str) -> str:
    if src_dtype == dst_dtype:
        return expr
    return f"static_cast<{_ctype(dst_dtype)}>({expr})"


def _cuda_sym_expr(
    dim: SymDim, sym_ids: typing.Mapping[str, int], *, use_i32: bool = False
) -> str:
    if dim.sym is None:
        return f"{dim.factor}u" if use_i32 else f"{dim.factor}LL"
    sid = sym_ids[dim.sym]
    if use_i32:
        if dim.factor == 1:
            return f"static_cast<unsigned int>(sym{sid})"
        return f"({dim.factor}u * static_cast<unsigned int>(sym{sid}))"
    if dim.factor == 1:
        return f"sym{sid}"
    return f"({dim.factor}LL * sym{sid})"


def _cuda_div_nonneg(
    expr: str, dim: SymDim, sym_ids: typing.Mapping[str, int], *, use_i32: bool
) -> str:
    """Emit fast unsigned shift/magic-mul division for non-negative flat tensor indices."""
    if dim.is_static:
        f = dim.factor
        if f == 1:
            return f"({expr})"
        if f > 0 and (f & (f - 1)) == 0:
            sh = f.bit_length() - 1
            if use_i32:
                return f"(({expr}) >> {sh}u)"
            return f"static_cast<int64_t>(static_cast<uint64_t>({expr}) >> {sh}u)"
        if use_i32:
            return f"(({expr}) / {f}u)"
        return f"static_cast<int64_t>(static_cast<uint64_t>({expr}) / {f}ULL)"
    return f"(({expr}) / ({_cuda_sym_expr(dim, sym_ids, use_i32=use_i32)}))"


def _cuda_mod_nonneg(
    expr: str, dim: SymDim, sym_ids: typing.Mapping[str, int], *, use_i32: bool
) -> str:
    """Emit fast unsigned bitmask/magic-mul modulo for non-negative flat tensor indices."""
    if dim.is_static:
        f = dim.factor
        if f == 1:
            return "0" if use_i32 else "0LL"
        if f > 0 and (f & (f - 1)) == 0:
            mask = f - 1
            if use_i32:
                return f"(({expr}) & {mask}u)"
            return f"static_cast<int64_t>(static_cast<uint64_t>({expr}) & {mask}ULL)"
        if use_i32:
            return f"(({expr}) % {f}u)"
        return f"static_cast<int64_t>(static_cast<uint64_t>({expr}) % {f}ULL)"
    return f"(({expr}) % ({_cuda_sym_expr(dim, sym_ids, use_i32=use_i32)}))"


def _cuda_sym_coord(
    linear: str,
    shape: typing.Sequence[SymDim],
    axis: int,
    sym_ids: typing.Mapping[str, int],
    *,
    use_i32: bool = False,
) -> str:
    stride = _sym_product(shape[axis + 1 :])
    extent = shape[axis]
    if extent.is_static and extent.factor == 1:
        return "0" if use_i32 else "0LL"
    lead_unit = all(s.is_static and s.factor == 1 for s in shape[:axis])
    if axis == 0 or lead_unit:
        return _cuda_div_nonneg(linear, stride, sym_ids, use_i32=use_i32)
    if stride.is_static and stride.factor == 1:
        return _cuda_mod_nonneg(linear, extent, sym_ids, use_i32=use_i32)
    q = _cuda_div_nonneg(linear, stride, sym_ids, use_i32=use_i32)
    return _cuda_mod_nonneg(q, extent, sym_ids, use_i32=use_i32)


def _cuda_sym_flat(
    coordinates: typing.Sequence[str],
    shape: typing.Sequence[SymDim],
    sym_ids: typing.Mapping[str, int],
    *,
    use_i32: bool = False,
) -> str:
    terms: list[str] = []
    for coord, stride in zip(coordinates, _sym_strides(shape), strict=True):
        if coord in ("0", "0LL", "(0)", "(0LL)"):
            continue
        if stride.is_static and stride.factor == 1:
            terms.append(f"({coord})")
        else:
            terms.append(
                f"(({coord}) * ({_cuda_sym_expr(stride, sym_ids, use_i32=use_i32)}))"
            )
    return " + ".join(terms) or ("0" if use_i32 else "0LL")


@dataclass(frozen=True)
class DynamicSymbolRoles:
    """Topology-inferred dynamic symbol roles (name-agnostic).

    - ``primary_row_sym``: target symbol of cross-symbol scatter ops when
      present, otherwise the dominant leading dynamic symbol (falling back
      to ``sym_order[0]``). Replaces literal ``"N"`` checks.
    - ``scatter_src_sym``: source leading symbol of cross-symbol
      ``runtime_indexed_scatter_add`` / ``runtime_indexed_max`` ops (when
      ``src_sym != dst_sym``), or ``None`` for dense/single-symbol graphs.
      Replaces literal ``"E"`` checks.
    - ``canonical_dst_idx_step``: input step index of the canonical ``int64``
      scatter target-index array (preferring ``"dst_idx"`` when present, else
      the most frequent ``int64`` map input of cross-symbol scatters).
    """

    primary_row_sym: str | None
    scatter_src_sym: str | None
    canonical_dst_idx_step: int | None


def infer_dynamic_symbol_roles(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_order: typing.Sequence[str],
) -> DynamicSymbolRoles:
    """Infer ``(primary_row_sym, scatter_src_sym, canonical_dst_idx_step)`` from IR topology."""
    if not sym_order:
        return DynamicSymbolRoles(None, None, None)

    sym_rank = {s: idx for idx, s in enumerate(sym_order)}

    def _unwrap_idx_input(step_idx: int) -> int:
        cur = step_idx
        seen: set[int] = set()
        while cur not in seen:
            seen.add(cur)
            st_c = plan.steps[cur]
            if st_c.node.op in ("reshape", "stop_gradient") and len(st_c.inputs) == 1:
                cur = st_c.inputs[0]
                continue
            break
        return cur

    # 1. Inspect cross-symbol scatter_add / indexed_max edges (src_sym -> dst_sym).
    pair_votes: dict[tuple[str, str], int] = {}
    map_votes: dict[tuple[str, str, int], int] = {}
    for i, st in enumerate(plan.steps):
        if st.virtual:
            continue
        op = st.node.op
        if op not in ("runtime_indexed_scatter_add", "runtime_indexed_max"):
            continue
        if tuple(st.node.attrs.get("axes", ())) != (0,):
            continue
        if op == "runtime_indexed_scatter_add" and len(st.inputs) == 2:
            src_idx, map_idx = st.inputs
        elif op == "runtime_indexed_max" and len(st.inputs) == 3:
            _init_idx, src_idx, map_idx = st.inputs
        else:
            continue
        src_sh = sym_shapes[src_idx]
        dst_sh = sym_shapes[i]
        if not src_sh or not dst_sh:
            continue
        s_sym = src_sh[0].sym
        d_sym = dst_sh[0].sym
        if (
            s_sym is not None
            and d_sym is not None
            and s_sym != d_sym
            and src_sh[0].factor == 1
            and dst_sh[0].factor == 1
            and s_sym in sym_rank
            and d_sym in sym_rank
        ):
            pair_votes[(s_sym, d_sym)] = pair_votes.get((s_sym, d_sym), 0) + 1
            root_map = _unwrap_idx_input(map_idx)
            if (
                plan.steps[root_map].node.op == "input"
                and plan.steps[root_map].node.spec.dtype == "int64"
                and sym_shapes[root_map] == (SymDim(s_sym, 1),)
            ):
                key_m = (s_sym, d_sym, root_map)
                map_votes[key_m] = map_votes.get(key_m, 0) + 1

    # Also check cross-symbol runtime_indexed_select if no scatter was found (e.g.
    # pure gather graphs with two dynamic symbols).
    if not pair_votes:
        for i, st in enumerate(plan.steps):
            if st.virtual or st.node.op != "runtime_indexed_select":
                continue
            if tuple(st.node.attrs.get("axes", ())) != (0,) or len(st.inputs) != 2:
                continue
            tbl_idx, map_idx = st.inputs
            tbl_sh = sym_shapes[tbl_idx]
            out_sh = sym_shapes[i]
            if not tbl_sh or not out_sh:
                continue
            d_sym = tbl_sh[0].sym
            s_sym = out_sh[0].sym
            if (
                s_sym is not None
                and d_sym is not None
                and s_sym != d_sym
                and tbl_sh[0].factor == 1
                and out_sh[0].factor == 1
                and s_sym in sym_rank
                and d_sym in sym_rank
            ):
                pair_votes[(s_sym, d_sym)] = pair_votes.get((s_sym, d_sym), 0) + 1
                root_map = _unwrap_idx_input(map_idx)
                if (
                    plan.steps[root_map].node.op == "input"
                    and plan.steps[root_map].node.spec.dtype == "int64"
                    and sym_shapes[root_map] == (SymDim(s_sym, 1),)
                ):
                    key_m = (s_sym, d_sym, root_map)
                    map_votes[key_m] = map_votes.get(key_m, 0) + 1

    if pair_votes:
        # Prefer highest vote count; tie-break by ("E", "N") then sym_order.
        best_src, best_dst = max(
            pair_votes,
            key=lambda pair: (
                pair_votes[pair],
                1 if pair == ("E", "N") else 0,
                -sym_rank[pair[1]],
                -sym_rank[pair[0]],
            ),
        )
        # Prefer literal "dst_idx" if it matches (best_src, int64); otherwise pick
        # the highest-voted int64 index input for (best_src, best_dst), excluding
        # "src_idx" which denotes an unsorted reverse/source scatter index.
        cand_maps = [
            (
                cnt,
                1 if plan.steps[m_s].node.attrs.get("name") == "dst_idx" else 0,
                -m_s,
                m_s,
            )
            for (s_s, d_s, m_s), cnt in map_votes.items()
            if s_s == best_src
            and d_s == best_dst
            and plan.steps[m_s].node.attrs.get("name") != "src_idx"
        ]
        dst_idx_step = max(cand_maps)[3] if cand_maps else None
        if dst_idx_step is None:
            for inp_i in plan.inputs:
                st_in = plan.steps[inp_i]
                if (
                    st_in.node.attrs.get("name") == "dst_idx"
                    and st_in.node.spec.dtype == "int64"
                    and sym_shapes[inp_i] == (SymDim(best_src, 1),)
                ):
                    dst_idx_step = inp_i
                    break
        return DynamicSymbolRoles(
            primary_row_sym=best_dst,
            scatter_src_sym=best_src,
            canonical_dst_idx_step=dst_idx_step,
        )

    # 2. No cross-symbol scatter/select: pick the dominant leading dynamic symbol
    #    (preferring "N" only as a tie-breaker, then sym_order[0]).
    lead_votes: dict[str, int] = {s: 0 for s in sym_order}
    for i, st in enumerate(plan.steps):
        if st.virtual or not sym_shapes[i]:
            continue
        lead = sym_shapes[i][0]
        if lead.sym in lead_votes and lead.factor == 1:
            lead_votes[lead.sym] += 1
    best_row = max(
        sym_order,
        key=lambda s: (lead_votes[s], 1 if s == "N" else 0, -sym_rank[s]),
    )
    return DynamicSymbolRoles(
        primary_row_sym=best_row,
        scatter_src_sym="E" if "E" in sym_rank else None,
        canonical_dst_idx_step=None,
    )


def _is_cublas_gemm_step(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    absorbed: frozenset[int],
    *,
    uniform_constants: typing.Mapping[int, typing.Any]
    | typing.AbstractSet[int] = frozenset(),
    node_invariant_widths: typing.Mapping[int, int] | None = None,
    scatter_src_sym: str | None = "E",
    static_support_map: typing.Mapping[int, typing.Any] | None = None,
) -> bool:
    step = plan.steps[i]
    if step.virtual or i in absorbed or step.node.op != "einsum":
        return False
    if step.node.spec.dtype not in ("float32", "float64"):
        return False
    for ch in step.inputs:
        if plan.steps[ch].node.spec.dtype != step.node.spec.dtype:
            return False
        if plan.steps[ch].virtual or ch in uniform_constants:
            return False
    kind = str(getattr(step, "gemm", ""))
    if not kind.startswith("direct-"):
        return False
    g = gemm_contract(step.node)
    if g is None:
        return False
    b_dim, m_dim, n_dim, k_dim = _gemm_sym_dims(plan, i, sym_shapes)
    swapped = kind.startswith("direct-swap-")
    a_step, b_step = (
        (step.inputs[1], step.inputs[0])
        if swapped
        else (step.inputs[0], step.inputs[1])
    )
    if swapped:
        m_dim, n_dim = n_dim, m_dim
    a_niw = node_invariant_widths is not None and a_step in node_invariant_widths
    b_niw = node_invariant_widths is not None and b_step in node_invariant_widths
    if b_dim.is_static and (a_niw or b_niw):
        return False
    # Case 1: unbatched (B=1) -> cublasGemmEx.
    #   1a: dynamic M, static N & K (forward / activation-grad projections).
    #   1b: static M & N, dynamic K (training weight-gradient contractions A^T @ B
    #       over dynamic atom/edge axis N or E; avoids tiny-grid serial-K loops).
    #   1c: all-static M, N, K (e.g. weight-space / low-rank parameter contractions
    #       whose naive serial-K kernel under-occupies the GPU).
    if b_dim.is_static and b_dim.factor == 1:
        if m_dim.is_static and n_dim.is_static and k_dim.is_static:
            if _sym_product(sym_shapes[a_step]) != SymDim(
                None, m_dim.factor * k_dim.factor
            ) or _sym_product(sym_shapes[b_step]) != SymDim(
                None, k_dim.factor * n_dim.factor
            ):
                return False
            return (
                int(k_dim.factor) >= 32
                and (int(m_dim.factor) * int(n_dim.factor) * int(k_dim.factor)) >= 16384
            )
        if m_dim.is_static and n_dim.is_static and not k_dim.is_static:
            if _sym_product(sym_shapes[a_step]) != SymDim(
                k_dim.sym, m_dim.factor * k_dim.factor
            ) or _sym_product(sym_shapes[b_step]) != SymDim(
                k_dim.sym, k_dim.factor * n_dim.factor
            ):
                return False
            return (m_dim.factor * n_dim.factor) >= 8
        if m_dim.is_static or not n_dim.is_static or not k_dim.is_static:
            return False
        if _sym_product(sym_shapes[a_step]) != SymDim(
            m_dim.sym, m_dim.factor * k_dim.factor
        ) or _sym_product(sym_shapes[b_step]) != SymDim(
            None, k_dim.factor * n_dim.factor
        ):
            return False
        if scatter_src_sym is not None and m_dim.sym == scatter_src_sym:
            return (
                min(n_dim.factor, k_dim.factor) >= 4
                and (m_dim.factor * n_dim.factor * k_dim.factor) >= 256
            )
        return (
            min(n_dim.factor, k_dim.factor) >= 4
            and (m_dim.factor * n_dim.factor * k_dim.factor) >= 2048
        )
    # Case 2: static batch B > 1 -> cublasGemmStridedBatchedEx.
    #   2a: dynamic M, static N & K.
    #   2b: static M & N, dynamic K (batched training weight-gradient contractions).
    if b_dim.is_static and b_dim.factor > 1:
        if m_dim.is_static and n_dim.is_static and not k_dim.is_static:
            if _sym_product(sym_shapes[a_step]) != SymDim(
                k_dim.sym, b_dim.factor * m_dim.factor * k_dim.factor
            ) or _sym_product(sym_shapes[b_step]) != SymDim(
                k_dim.sym, b_dim.factor * k_dim.factor * n_dim.factor
            ):
                return False
            return (b_dim.factor * m_dim.factor * n_dim.factor) >= 8
        if m_dim.is_static or not n_dim.is_static or not k_dim.is_static:
            return False
        if _sym_product(sym_shapes[a_step]) != SymDim(
            m_dim.sym, b_dim.factor * m_dim.factor * k_dim.factor
        ) or _sym_product(sym_shapes[b_step]) != SymDim(
            None, b_dim.factor * k_dim.factor * n_dim.factor
        ):
            return False
        if scatter_src_sym is not None and m_dim.sym == scatter_src_sym:
            return (
                min(n_dim.factor, k_dim.factor) >= 4
                and (b_dim.factor * m_dim.factor * n_dim.factor * k_dim.factor) >= 512
            )
        return (b_dim.factor * n_dim.factor * k_dim.factor) >= 4096
    # Case 3: dynamic batch B, static M, N, K (e.g. Lebedev / multi-head contractions)
    # -> cublasGemmStridedBatchedEx (supports dynamic x dynamic operands on Tensor Cores!).
    # Require min(M, N, K) >= 16 and M*N*K >= 4096 so tiny/unaligned batched contractions
    # (e.g. 4x4 or 7x9 equivariant SO(2)/Wigner-D rotations with B=E) stay fused inside
    # warp-per-row NodeLocal kernels instead of falling back to low-occupancy align1 WMMA
    # + 2x FP32->FP16 cast launches.
    if not b_dim.is_static and m_dim.is_static and n_dim.is_static and k_dim.is_static:
        if a_niw and b_niw:
            return False
        if _sym_product(sym_shapes[a_step]) != SymDim(
            b_dim.sym, b_dim.factor * m_dim.factor * k_dim.factor
        ) or _sym_product(sym_shapes[b_step]) != SymDim(
            b_dim.sym, b_dim.factor * k_dim.factor * n_dim.factor
        ):
            return False
        if a_niw or b_niw:
            # Broadcast-batched (N, M, K) @ (K, N_out) via stride=0 on the
            # node-invariant operand (stored once in static_arena).
            return (
                min(m_dim.factor, n_dim.factor, k_dim.factor) >= 4
                and (m_dim.factor * n_dim.factor * k_dim.factor) >= 4096
            )
        if (
            static_support_map is not None
            and int(m_dim.factor) <= 32
            and int(k_dim.factor) <= 32
        ):
            # Keep structurally sparse <=32x32 dynamic-batch contractions
            # (e.g. block-diagonal 1+3+5+7=16 or 1+3+5+7+9=25 frames) inside
            # NodeLocal so direct_sparse_a / connected-block warp_matmul elides
            # dense materialization and skips provable structural zeros.
            _mk_area = int(m_dim.factor) * int(k_dim.factor)
            for _sp_cand in (a_step, b_step):
                _sup_c = static_support_map.get(_sp_cand)
                if _sup_c is not None and len(_sup_c.entries) == _mk_area:
                    _nnz_c = sum(
                        1 for e in _sup_c.entries if e is None or not e.is_zero
                    )
                    if _nnz_c <= int(0.50 * _mk_area):
                        return False
        return (
            min(m_dim.factor, n_dim.factor, k_dim.factor) >= 16
            and (m_dim.factor * n_dim.factor * k_dim.factor) >= 4096
        ) or (
            min(m_dim.factor, n_dim.factor, k_dim.factor) >= 4
            and max(m_dim.factor, n_dim.factor) >= 128
            and (m_dim.factor * n_dim.factor * k_dim.factor) >= 32768
        )
    return False


@dataclass(frozen=True)
class _BroadcastBatchedGemm:
    """Direct strided-batched GEMM where one operand is unbatched (stride=0).

    Represents row-major ``C[B, M, N] = alpha * op(A) @ op(B)`` where ``B`` is
    a leading dynamic batch axis present on ``C`` and on exactly one of ``A``
    or ``B``, while the other operand is static and broadcast across all ``B``
    slices via ``stride = 0`` in ``cublasGemmStridedBatchedEx``.
    """

    a_step: int
    b_step: int
    trans_a: bool
    trans_b: bool
    a_batched: bool
    b_batched: bool
    b_dim: SymDim
    m_dim: SymDim
    n_dim: SymDim
    k_dim: SymDim
    alpha: float


def _match_broadcast_batched_gemm(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    absorbed: frozenset[int],
    *,
    uniform_constants: typing.Mapping[int, typing.Any]
    | typing.AbstractSet[int] = frozenset(),
    node_invariant_widths: typing.Mapping[int, int] | None = None,
    scatter_src_sym: str | None = "E",
) -> _BroadcastBatchedGemm | None:
    """Match a binary einsum with a leading dynamic batch on one operand to cuBLAS."""
    step = plan.steps[i]
    if step.virtual or i in absorbed or step.node.op != "einsum":
        return None
    if len(step.inputs) != 2 or step.node.spec.dtype not in ("float32", "float64"):
        return None
    in0, in1 = step.inputs
    for ch in (in0, in1):
        if plan.steps[ch].node.spec.dtype != step.node.spec.dtype:
            return None
        if plan.steps[ch].virtual or ch in uniform_constants:
            return None
        if node_invariant_widths is not None and ch in node_invariant_widths:
            return None
    a_lbls, b_lbls = step.node.attrs["labels"]
    out_lbls = tuple(step.node.attrs["output"])
    if len(set(a_lbls)) != len(a_lbls) or len(set(b_lbls)) != len(b_lbls):
        return None
    a_set, b_set, out_set = set(a_lbls), set(b_lbls), set(out_lbls)
    if (a_set ^ b_set) - out_set:
        return None
    common = a_set & b_set
    k_set = common - out_set
    if not k_set:
        return None

    # Identify leading dynamic batch prefix on output that belongs to exactly one operand.
    out_shape = sym_shapes[i]
    if not out_shape or out_shape[0].is_static:
        return None
    b_lbl = out_lbls[0]
    b_dim = out_shape[0]
    if b_lbl in common:
        return None
    in0_batched = b_lbl in a_set
    in1_batched = b_lbl in b_set
    if in0_batched == in1_batched:
        return None
    if in0_batched and a_lbls[0] != b_lbl:
        return None
    if in1_batched and b_lbls[0] != b_lbl:
        return None

    # Strip the leading dynamic batch axis and verify all remaining dims are static.
    rem_a = a_lbls[1:] if in0_batched else a_lbls
    rem_b = b_lbls[1:] if in1_batched else b_lbls
    rem_c = out_lbls[1:]
    rem_sh_a = sym_shapes[in0][1:] if in0_batched else sym_shapes[in0]
    rem_sh_b = sym_shapes[in1][1:] if in1_batched else sym_shapes[in1]
    rem_sh_c = out_shape[1:]
    if not (
        all(d.is_static for d in rem_sh_a)
        and all(d.is_static for d in rem_sh_b)
        and all(d.is_static for d in rem_sh_c)
    ):
        return None

    rem_a_set, rem_b_set = set(rem_a), set(rem_b)
    m_lbls = tuple(l for l in rem_c if l in rem_a_set - rem_b_set)
    n_lbls = tuple(l for l in rem_c if l in rem_b_set - rem_a_set)
    k_lbls = tuple(l for l in rem_a if l in k_set)
    if not m_lbls or not n_lbls or not k_lbls:
        return None
    if (rem_a_set & rem_b_set) != k_set:
        return None

    matched = match_direct_gemm_axes(
        rem_a,
        rem_b,
        rem_c,
        (),
        m_lbls,
        n_lbls,
        k_lbls,
        allow_swap=True,
    )
    if matched is None:
        return None
    swapped, left_trans, right_trans, _b_ord, left_rows, right_cols, k_ord = matched
    dim_map: dict[int, int] = {}
    for l, d in zip(rem_a, rem_sh_a, strict=True):
        dim_map[l] = int(d.factor)
    for l, d in zip(rem_b, rem_sh_b, strict=True):
        dim_map[l] = int(d.factor)
    m_val = 1
    for l in left_rows:
        m_val *= dim_map[l]
    n_val = 1
    for l in right_cols:
        n_val *= dim_map[l]
    k_val = 1
    for l in k_ord:
        k_val *= dim_map[l]
    min_macs_bbg = (
        1024 if (scatter_src_sym is not None and b_dim.sym == scatter_src_sym) else 4096
    )
    if min(m_val, n_val, k_val) < 4 or (m_val * n_val * k_val) < min_macs_bbg:
        return None

    if swapped:
        a_step, b_step = in1, in0
        a_batched, b_batched = in1_batched, in0_batched
    else:
        a_step, b_step = in0, in1
        a_batched, b_batched = in0_batched, in1_batched
    alpha = scalar_type(step.node.spec.dtype).coefficient(
        step.node.attrs["coefficient"]
    )
    return _BroadcastBatchedGemm(
        a_step=a_step,
        b_step=b_step,
        trans_a=left_trans,
        trans_b=right_trans,
        a_batched=a_batched,
        b_batched=b_batched,
        b_dim=b_dim,
        m_dim=SymDim(None, m_val),
        n_dim=SymDim(None, n_val),
        k_dim=SymDim(None, k_val),
        alpha=alpha,
    )


@dataclass(frozen=True)
class _RunGroupedBatchedGemm:
    """Static-batch GEMM whose weight operand is a repeated-index gather view.

    Represents row-major ``C[B, M_dyn, N] = alpha * A[B, M_dyn, K] @ op(W[pos[b]])``
    where ``W`` is a compact materialized tensor ``(D, K, N)`` (or ``(D, N, K)``)
    indexed along axis 0 by contiguous runs ``(start_b, run_len, src_idx)``.
    Each contiguous run executes as one contiguous ``cublasGemmEx`` with
    ``M_run = run_len * M_dyn``, eliminating weight duplication while increasing
    Tensor Core arithmetic intensity.
    """

    a_step: int
    w_step: int
    trans_b: bool
    runs: tuple[tuple[int, int, int], ...]
    b_total: int
    m_dim: SymDim
    n_dim: SymDim
    k_dim: SymDim
    alpha: float


def _unwrap_run_grouped_weight(
    plan: typing.Any,
    step_idx: int,
    sym_shapes: list[tuple[SymDim, ...]],
) -> tuple[int, tuple[int, ...], bool] | None:
    """Unwrap virtual reshape/transpose wrappers over an axis-0 static gather.

    Returns ``(w_step, positions, transposed_inner)`` when ``step_idx`` is a
    3-axis view ``(B, R0, R1)`` (after flattening unit axes) backed by a
    materialized static tensor ``w_step`` indexed along axis 0 via ``gather`` or
    ``indexed_gather``, with ``transposed_inner=True`` iff the two non-unit
    inner dimensions of ``w_step`` are swapped relative to ``step_idx``.
    """
    cur = step_idx
    if not plan.steps[cur].virtual:
        return None
    cur_sh = sym_shapes[cur]
    if len(cur_sh) < 3 or not all(d.is_static for d in cur_sh):
        return None
    b_ext = int(cur_sh[0].factor)
    if b_ext <= 1:
        return None
    transposed_inner = False
    visited: set[int] = set()
    while plan.steps[cur].virtual:
        if cur in visited:
            return None
        visited.add(cur)
        st = plan.steps[cur]
        nd = st.node
        op = nd.op
        if op == "stop_gradient":
            cur = st.inputs[0]
            continue
        if op == "reshape":
            if len(st.inputs) != 1:
                return None
            inp = st.inputs[0]
            in_sh = sym_shapes[inp]
            if not in_sh or not all(d.is_static for d in in_sh):
                return None
            if int(in_sh[0].factor) != b_ext:
                return None
            cur = inp
            continue
        if op == "transpose":
            if len(st.inputs) != 1:
                return None
            axes = tuple(int(a) for a in nd.attrs["axes"])
            if not axes or axes[0] != 0:
                return None
            inp = st.inputs[0]
            in_sh = sym_shapes[inp]
            if not all(d.is_static for d in in_sh):
                return None
            non_unit_perm = [ax for ax in axes[1:] if int(in_sh[ax].factor) > 1]
            if len(non_unit_perm) <= 1:
                pass
            elif len(non_unit_perm) == 2:
                if non_unit_perm[0] > non_unit_perm[1]:
                    transposed_inner = not transposed_inner
            else:
                return None
            cur = inp
            continue
        if op in ("gather", "indexed_gather"):
            if int(nd.attrs["axis"]) != 0 or len(st.inputs) != 1:
                return None
            positions = tuple(int(p) for p in nd.attrs["positions"])
            if len(positions) != b_ext:
                return None
            # Continue unwrapping trailing virtual reshape/transpose/stop_gradient
            # wrappers below the gather (e.g. trainable parameter reshapes inserting
            # unit axes before axis-0 gather) until reaching the materialized table.
            w_step = st.inputs[0]
            w_sh0 = sym_shapes[w_step]
            if not w_sh0 or not all(d.is_static for d in w_sh0):
                return None
            src_b = int(w_sh0[0].factor)
            while plan.steps[w_step].virtual:
                if w_step in visited:
                    return None
                visited.add(w_step)
                wst = plan.steps[w_step]
                wnd = wst.node
                wop = wnd.op
                if wop == "stop_gradient":
                    w_step = wst.inputs[0]
                    continue
                if wop == "reshape":
                    if len(wst.inputs) != 1:
                        return None
                    winp = wst.inputs[0]
                    win_sh = sym_shapes[winp]
                    if (
                        not win_sh
                        or not all(d.is_static for d in win_sh)
                        or int(win_sh[0].factor) != src_b
                    ):
                        return None
                    w_step = winp
                    continue
                if wop == "transpose":
                    if len(wst.inputs) != 1:
                        return None
                    waxes = tuple(int(a) for a in wnd.attrs["axes"])
                    if not waxes or waxes[0] != 0:
                        return None
                    winp = wst.inputs[0]
                    win_sh = sym_shapes[winp]
                    if not all(d.is_static for d in win_sh):
                        return None
                    wnon_unit = [ax for ax in waxes[1:] if int(win_sh[ax].factor) > 1]
                    if len(wnon_unit) <= 1:
                        pass
                    elif len(wnon_unit) == 2:
                        if wnon_unit[0] > wnon_unit[1]:
                            transposed_inner = not transposed_inner
                    else:
                        return None
                    w_step = winp
                    continue
                return None
            w_sh = sym_shapes[w_step]
            if not w_sh or not all(d.is_static for d in w_sh):
                return None
            return w_step, positions, transposed_inner
        return None
    return None


def _match_run_grouped_batched_gemm(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    absorbed: frozenset[int],
    *,
    uniform_constants: typing.Mapping[int, typing.Any]
    | typing.AbstractSet[int] = frozenset(),
    node_invariant_widths: typing.Mapping[int, int] | None = None,
) -> _RunGroupedBatchedGemm | None:
    """Match ``einsum`` with a static-batch repeated-gather weight to run-grouped cuBLAS."""
    step = plan.steps[i]
    if step.virtual or i in absorbed or step.node.op != "einsum":
        return None
    if len(step.inputs) != 2 or step.node.spec.dtype not in ("float32", "float64"):
        return None
    in0, in1 = step.inputs
    if (
        plan.steps[in0].node.spec.dtype != step.node.spec.dtype
        or plan.steps[in1].node.spec.dtype != step.node.spec.dtype
    ):
        return None
    a_lbls, b_lbls = step.node.attrs["labels"]
    out_lbls = tuple(step.node.attrs["output"])
    if len(set(a_lbls)) != len(a_lbls) or len(set(b_lbls)) != len(b_lbls):
        return None
    out_sh = sym_shapes[i]
    if len(out_sh) < 3 or not out_sh[0].is_static:
        return None
    b_lbl = out_lbls[0]
    b_total = int(out_sh[0].factor)
    if b_total <= 1 or a_lbls[0] != b_lbl or b_lbls[0] != b_lbl:
        return None

    # Exactly one operand is materialized dynamic (B, M_dyn, K) and the other is
    # a virtual repeated-index gather view (B, K, N) or (B, N, K).
    w_info_1 = _unwrap_run_grouped_weight(plan, in1, sym_shapes)
    w_info_0 = (
        None
        if w_info_1 is not None
        else _unwrap_run_grouped_weight(plan, in0, sym_shapes)
    )
    if w_info_1 is not None:
        a_step, w_step, positions, w_trans_inner = in0, *w_info_1
        a_rem, w_rem = a_lbls[1:], b_lbls[1:]
        a_rem_sh, w_rem_sh = sym_shapes[in0][1:], sym_shapes[in1][1:]
    elif w_info_0 is not None:
        a_step, w_step, positions, w_trans_inner = in1, *w_info_0
        a_rem, w_rem = b_lbls[1:], a_lbls[1:]
        a_rem_sh, w_rem_sh = sym_shapes[in1][1:], sym_shapes[in0][1:]
    else:
        return None

    if (
        plan.steps[a_step].virtual
        or a_step in uniform_constants
        or w_step in uniform_constants
        or (node_invariant_widths is not None and a_step in node_invariant_widths)
    ):
        return None
    c_rem = out_lbls[1:]
    a_set, w_set, c_set = set(a_rem), set(w_rem), set(c_rem)
    k_set = (a_set & w_set) - c_set
    if not k_set or (a_set & w_set) != k_set or (a_set ^ w_set) != c_set:
        return None
    m_lbls = tuple(l for l in c_rem if l in a_set - w_set)
    n_lbls = tuple(l for l in c_rem if l in w_set - a_set)
    k_lbls = tuple(l for l in a_rem if l in k_set)
    if not m_lbls or not n_lbls or not k_lbls:
        return None

    matched = match_direct_gemm_axes(
        a_rem,
        w_rem,
        c_rem,
        (),
        m_lbls,
        n_lbls,
        k_lbls,
        allow_swap=False,
    )
    if matched is None:
        return None
    _swapped, left_trans, right_trans, _b_ord, left_rows, right_cols, k_ord = matched
    if left_trans:
        return None
    dim_map: dict[int, SymDim] = {}
    for l, d in zip(a_rem, a_rem_sh, strict=True):
        dim_map[l] = d
    for l, d in zip(w_rem, w_rem_sh, strict=True):
        dim_map[l] = d
    m_dim = _sym_product([dim_map[l] for l in left_rows])
    n_dim = _sym_product([dim_map[l] for l in right_cols])
    k_dim = _sym_product([dim_map[l] for l in k_ord])
    if m_dim.is_static or not n_dim.is_static or not k_dim.is_static:
        return None
    n_val, k_val = int(n_dim.factor), int(k_dim.factor)
    if min(n_val, k_val) < 4:
        return None
    if _sym_product(sym_shapes[w_step][1:]) != SymDim(None, k_val * n_val):
        return None

    # Compress positions into contiguous runs (start_b, run_len, src_idx).
    runs: list[tuple[int, int, int]] = []
    cur_start = 0
    cur_src = positions[0]
    for idx_p in range(1, len(positions)):
        if positions[idx_p] != cur_src:
            runs.append((cur_start, idx_p - cur_start, cur_src))
            cur_start = idx_p
            cur_src = positions[idx_p]
    runs.append((cur_start, len(positions) - cur_start, cur_src))
    if len(set(positions)) >= b_total:
        return None

    # Effective transpose of w_step's (K, N) slice in row-major order.
    eff_trans_b = right_trans ^ w_trans_inner
    alpha = scalar_type(step.node.spec.dtype).coefficient(
        step.node.attrs["coefficient"]
    )
    return _RunGroupedBatchedGemm(
        a_step=a_step,
        w_step=w_step,
        trans_b=eff_trans_b,
        runs=tuple(runs),
        b_total=b_total,
        m_dim=m_dim,
        n_dim=n_dim,
        k_dim=k_dim,
        alpha=alpha,
    )


def _collect_virtual_deps(plan: typing.Any, root: int) -> list[int]:
    """Return all virtual steps transitively referenced by ``root`` (excluding root)."""
    out: list[int] = []
    seen: set[int] = set()

    def _visit(idx: int) -> None:
        for ch in plan.steps[idx].inputs:
            if ch in seen:
                continue
            seen.add(ch)
            if plan.steps[ch].virtual:
                _visit(ch)
                out.append(ch)

    _visit(root)
    return out


def _is_node_local_step(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    uniform_constants: typing.Mapping[int, typing.Any],
    absorbed: frozenset[int],
    gemm_steps: frozenset[int],
    node_sym: str,
) -> bool:
    """Return True if materialized step ``i`` executes purely per node on ``node_sym``."""
    step = plan.steps[i]
    if step.virtual or i in absorbed or i in gemm_steps or i in uniform_constants:
        return False
    node = step.node
    if node.op in (
        "input",
        "constant",
        "runtime_indexed_scatter_add",
        "runtime_indexed_max",
        "runtime_cartesian_scatter_add",
        "runtime_segment_sum",
        "runtime_segment_broadcast",
        "grouped_einsum",
        "cholesky",
        "triangular_solve",
        "solve",
        "eigh_values",
        "eigh_vectors",
        "prng_uniform",
        "prng_normal",
        "conv_nd",
        "conv_nd_transpose",
        "external_call",
        "external_call_out",
    ):
        return False
    _bool_nl_ops = frozenset(
        (
            "less",
            "less_equal",
            "greater",
            "greater_equal",
            "equal",
            "not_equal",
            "logical_and",
            "logical_or",
            "logical_not",
            "where",
            "reshape",
            "broadcast",
        )
    )
    if node.spec.dtype != "float32" and not (
        node.spec.dtype == "bool" and node.op in _bool_nl_ops
    ):
        return False
    ss = sym_shapes[i]
    out_sym_ax = _single_sym_axis(ss, node_sym)
    if out_sym_ax is None:
        return False
    nl_out_top = _nonlead_sym_layout(ss, node_sym)
    # Non-leading `(B_static, node_sym, w_tail)` in 1-warp-per-node
    # NodeLocal requires warp-coalesced trailing width (`w_tail % 32 == 0`)
    # so it never emits stride-`sym` uncoalesced accesses or breaks E-axis
    # L2 chunking on narrow `(B, E, 1)` shapes.
    if nl_out_top is not None and (nl_out_top[1] < 32 or (nl_out_top[1] % 32) != 0):
        return False
    # Check transitive virtual inputs & materialized operands, stopping before
    # `inputs[0]` of `runtime_indexed_select` (the indexed table on another
    # symbol, which is validated explicitly in the `runtime_indexed_select` branch).
    all_to_check: list[int] = []
    _chk_seen: set[int] = set()
    _chk_stack = [i]
    while _chk_stack:
        cur_chk = _chk_stack.pop()
        if cur_chk in _chk_seen:
            continue
        _chk_seen.add(cur_chk)
        all_to_check.append(cur_chk)
        cur_st = plan.steps[cur_chk]
        for inp_pos, ch_chk in enumerate(cur_st.inputs):
            if inp_pos == 0 and cur_st.node.op == "runtime_indexed_select":
                continue
            if plan.steps[ch_chk].virtual:
                _chk_stack.append(ch_chk)
    for idx in all_to_check:
        nd = plan.steps[idx].node
        if nd.op in (
            "runtime_indexed_scatter_add",
            "runtime_indexed_max",
            "runtime_cartesian_scatter_add",
            "runtime_cartesian_select",
            "runtime_segment_sum",
            "runtime_segment_broadcast",
            "grouped_einsum",
            "cholesky",
            "triangular_solve",
            "solve",
            "eigh_values",
            "eigh_vectors",
            "prng_uniform",
            "prng_normal",
            "conv_nd",
            "conv_nd_transpose",
            "external_call",
            "external_call_out",
        ):
            return False
        if nd.op == "reshape":
            # In NodeLocal mode with a non-leading symbol `(B_static, node_sym, W)`,
            # a reshape must keep the outer `B_static`, the `node_sym` axis itself,
            # and the trailing `W` factor separated (never flattening `B_static`
            # into `node_sym` or vice versa).
            out_rs = sym_shapes[idx]
            in_rs = sym_shapes[plan.steps[idx].inputs[0]]
            nl_out = _nonlead_sym_layout(out_rs, node_sym)
            nl_in = _nonlead_sym_layout(in_rs, node_sym)
            if (nl_out is not None or nl_in is not None) and nl_out != nl_in:
                return False
        if nd.op == "concat":
            ax_cc = int(nd.attrs["axis"])
            if not sym_shapes[idx][ax_cc].is_static:
                return False
        if nd.op == "runtime_indexed_select":
            # Allowed when gathering from a static table OR a dynamic table (or virtual
            # view such as transpose/reshape/slice thereof) on another symbol (e.g.
            # `(N, W)` or transposed `(K, N, W)` indexed by `(E,)` dst_idx/src_idx),
            # provided every dynamic axis of the table is covered by 1D node_sym maps
            # and no transitive source tensor carries `node_sym`.
            src_step_sel = plan.steps[idx].inputs[0]
            src_s = sym_shapes[src_step_sel]
            sel_axes = set(nd.attrs["axes"])
            if not all(d.is_static for d in src_s):
                if any(
                    not d.is_static and ax not in sel_axes for ax, d in enumerate(src_s)
                ):
                    return False
                if any(d.sym == node_sym for d in src_s):
                    return False
                if plan.steps[src_step_sel].virtual:
                    for v_dep in (
                        src_step_sel,
                        *_collect_virtual_deps(plan, src_step_sel),
                    ):
                        for v_ch in plan.steps[v_dep].inputs:
                            if not plan.steps[v_ch].virtual and any(
                                d.sym == node_sym for d in sym_shapes[v_ch]
                            ):
                                return False
            if any(
                sym_shapes[m] != (SymDim(node_sym, 1),)
                for m in plan.steps[idx].inputs[1:]
            ):
                return False
        if nd.op == "reduce":
            # Dynamic symbol axis must NOT be reduced.
            src_s = sym_shapes[plan.steps[idx].inputs[0]]
            if any(not src_s[ax].is_static for ax in nd.attrs["axes"]):
                return False
        if nd.op == "einsum":
            # Avoid trapping excessively wide contractions (>4096 outputs/row) inside
            # 1-warp/row kernels, while still permitting tiled warp-cooperative 2D
            # matmuls up to e.g. 32x128 or 26x128.
            if int(_sym_product(sym_shapes[idx]).factor) > 4096:
                return False
            # Ensure node_sym appears as a single non-contracted axis of output.
            out_lbls = nd.attrs["output"]
            in_lbls_list = nd.attrs["labels"]
            idx_ax = _single_sym_axis(sym_shapes[idx], node_sym)
            if not out_lbls or idx_ax is None:
                return False
            out_lbl_set = set(out_lbls)
            out_ax_lbl = out_lbls[idx_ax]
            saw_out_ax_node = False
            for ch, lbls in zip(plan.steps[idx].inputs, in_lbls_list, strict=True):
                cs = sym_shapes[ch]
                if not all(d.is_static for d in cs) and (
                    _single_sym_axis(cs, node_sym) is None
                ):
                    return False
                for lbl, dim in zip(lbls, cs, strict=True):
                    if lbl == out_ax_lbl and dim.sym == node_sym:
                        saw_out_ax_node = True
                    if lbl not in out_lbl_set and not dim.is_static:
                        return False
            if not saw_out_ax_node:
                return False
        if nd.op == "sampled_contract":
            if int(_sym_product(sym_shapes[idx]).factor) > 4096:
                return False
            if _leading_sym_axis(sym_shapes[idx], node_sym) is None:
                return False
            s0_sc = sym_shapes[plan.steps[idx].inputs[0]]
            s1_sc = sym_shapes[plan.steps[idx].inputs[1]]
            if not (
                s0_sc[-2].is_static
                and s0_sc[-1].is_static
                and s1_sc[-2].is_static
                and s1_sc[-1].is_static
            ):
                return False
        # Verify every non-virtual input is either static or single-axis node_sym
        # (except the indexed source table of runtime_indexed_select, validated above).
        for inp_pos, ch in enumerate(plan.steps[idx].inputs):
            if inp_pos == 0 and nd.op == "runtime_indexed_select":
                continue
            if plan.steps[ch].virtual:
                continue
            cs = sym_shapes[ch]
            if not all(d.is_static for d in cs):
                if _single_sym_axis(cs, node_sym) is None:
                    return False
                nl_in_ch = _nonlead_sym_layout(cs, node_sym)
                if nl_in_ch is not None and (
                    nl_in_ch[1] < 32 or (nl_in_ch[1] % 32) != 0
                ):
                    return False
    return True


def _is_pure_vec_ew_step(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    width: int,
    node_sym: str,
) -> bool:
    """Return True if step ``i`` (and its virtual tree) is pure elementwise on ``(node_sym, width)``."""
    allowed_ops = (
        "add",
        "multiply",
        "divide",
        "scaled_bilinear",
        "exp",
        "expm1",
        "sqrt",
        "tanh",
        "sin",
        "cos",
        "log",
        "log1p",
        "power",
        "stop_gradient",
        "floor",
        "round",
        "where",
        "broadcast",
        "reshape",
        "transpose",
        "cast",
        "logical_and",
        "logical_or",
        "logical_not",
        "equal",
        "not_equal",
        "less",
        "less_equal",
        "greater",
        "greater_equal",
        "slice",
        "concat",
        "runtime_indexed_select",
    )
    if plan.steps[i].node.spec.dtype not in ("float32", "bool"):
        return False
    if _leading_sym_axis(sym_shapes[i], node_sym) is None:
        return False
    if _sym_product(sym_shapes[i]) != SymDim(node_sym, width):
        return False
    # Walk virtual deps carrying each node's expected local width so virtual
    # subtrees under `concat`, `slice`, or `broadcast` validate against their
    # own local width rather than the outer concatenated output width.
    vec_visit: list[tuple[int, int]] = []
    vec_seen: dict[int, int] = {}
    vec_stack: list[tuple[int, int]] = [(i, width)]
    while vec_stack:
        cur, cur_w = vec_stack.pop()
        if cur in vec_seen and vec_seen[cur] == cur_w:
            continue
        vec_seen[cur] = cur_w
        vec_visit.append((cur, cur_w))
        cur_st = plan.steps[cur]
        cur_op = cur_st.node.op
        for inp_pos, ch in enumerate(cur_st.inputs):
            if inp_pos == 0 and cur_op == "runtime_indexed_select":
                continue
            if plan.steps[ch].virtual:
                if cur_op in ("concat", "slice"):
                    p_ch = _sym_product(sym_shapes[ch])
                    ch_w = int(p_ch.factor) if p_ch.sym == node_sym else 0
                    vec_stack.append((ch, ch_w))
                else:
                    vec_stack.append((ch, cur_w))
    for idx, cur_w in vec_visit:
        st = plan.steps[idx]
        nd = st.node
        if nd.op not in allowed_ops:
            return False
        if nd.spec.dtype not in ("float32", "bool", "int32", "int64"):
            return False
        if nd.op == "transpose":
            if len(st.inputs) != 1:
                return False
            in_sh_t = sym_shapes[st.inputs[0]]
            if not _is_order_preserving_transpose(in_sh_t, nd.attrs["axes"]):
                return False
            if cur_w > 0 and (
                _leading_sym_axis(sym_shapes[idx], node_sym) is None
                or _leading_sym_axis(in_sh_t, node_sym) is None
            ):
                return False
            continue
        if nd.op == "runtime_indexed_select":
            if _leading_sym_axis(sym_shapes[idx], node_sym) is None:
                return False
            src_step_sel = st.inputs[0]
            src_s = sym_shapes[src_step_sel]
            sel_axes = set(nd.attrs["axes"])
            if not all(d.is_static for d in src_s):
                if any(
                    not d.is_static and ax not in sel_axes for ax, d in enumerate(src_s)
                ):
                    return False
                if any(d.sym == node_sym for d in src_s):
                    return False
                if plan.steps[src_step_sel].virtual:
                    for v_dep in (
                        src_step_sel,
                        *_collect_virtual_deps(plan, src_step_sel),
                    ):
                        for v_ch in plan.steps[v_dep].inputs:
                            if not plan.steps[v_ch].virtual and any(
                                d.sym == node_sym for d in sym_shapes[v_ch]
                            ):
                                return False
            if any(sym_shapes[m] != (SymDim(node_sym, 1),) for m in st.inputs[1:]):
                return False
            continue
        if nd.op == "slice":
            ch = st.inputs[0]
            src_s = sym_shapes[ch]
            ranges_s = nd.attrs["ranges"]
            src_nd_shape = plan.steps[ch].node.spec.shape
            sym_ax_sl = _leading_sym_axis(src_s, node_sym)
            if (
                sym_ax_sl is None
                or len(ranges_s) <= sym_ax_sl + 1
                or not all(d.is_static for d in src_s[sym_ax_sl + 1 :])
                or any(
                    ranges_s[k] != (0, src_nd_shape[k]) for k in range(sym_ax_sl + 1)
                )
                or any(
                    ranges_s[k] != (0, src_nd_shape[k])
                    for k in range(sym_ax_sl + 2, len(ranges_s))
                )
            ):
                return False
            continue
        if nd.op == "concat":
            ax_c = int(nd.attrs["axis"])
            sym_ax_cc = _leading_sym_axis(sym_shapes[idx], node_sym)
            if sym_ax_cc is None or ax_c <= sym_ax_cc:
                return False
            for ch in st.inputs:
                cs = sym_shapes[ch]
                if (
                    _leading_sym_axis(cs, node_sym) != sym_ax_cc
                    or not all(d.is_static for d in cs[sym_ax_cc + 1 :])
                    or not cs[ax_c].is_static
                ):
                    return False
                # Each concat segment must be 4-float aligned so vectorized float4
                # loads/stores never straddle segment boundaries (avoiding 4x branch
                # duplication and ptxas sm_120 hoisted-LEA miscompilation).
                part_elems = 1
                for d_c in cs[ax_c:]:
                    part_elems *= int(d_c.factor)
                if (part_elems % 4) != 0:
                    return False
            continue
        for ch in st.inputs:
            if plan.steps[ch].virtual:
                continue
            cs = sym_shapes[ch]
            p = _sym_product(cs)
            if p.is_static:
                continue
            if cur_w == 0 or _leading_sym_axis(cs, node_sym) is None:
                return False
            if p not in (SymDim(node_sym, cur_w), SymDim(node_sym, 1)):
                return False
    return True


def _canonical_attr_value(val: typing.Any) -> typing.Any:
    """Convert TensorIR node attribute values into a hashable structural key."""
    if isinstance(val, (int, float, str, bool, type(None), Fraction)):
        return val
    if isinstance(val, tuple):
        return tuple(_canonical_attr_value(v) for v in val)
    if isinstance(val, list):
        return ("__list__", tuple(_canonical_attr_value(v) for v in val))
    if isinstance(val, dict):
        return (
            "__dict__",
            tuple(sorted((str(k), _canonical_attr_value(v)) for k, v in val.items())),
        )
    return None


def _find_region_structural_cse(
    steps: typing.Sequence[int],
    plan: typing.Any,
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    external_outputs: frozenset[int],
    *,
    no_inline_steps: frozenset[int] = frozenset(),
) -> dict[int, int]:
    """Identify duplicate non-external steps within a NodeLocal region that compute
    the exact same ``(op, inputs, attrs, shape, dtype)`` expression (for example,
    cloned rematerialized producers merged from sibling regions).

    Returns a mapping ``dup_step -> canonical_step`` (both inside ``steps``) so
    SMEM interval packing and codegen evaluate the producer once and alias all
    duplicates to its SMEM slot with zero extra SMEM.
    """
    _NON_CSE_OPS = frozenset(
        (
            "input",
            "constant",
            "prng_uniform",
            "prng_normal",
            "runtime_indexed_scatter_add",
            "runtime_indexed_max",
            "runtime_cartesian_scatter_add",
            "runtime_segment_sum",
            "runtime_segment_broadcast",
            "grouped_einsum",
            "cholesky",
            "triangular_solve",
            "solve",
            "eigh_values",
            "eigh_vectors",
            "conv_nd",
            "conv_nd_transpose",
            "external_call",
            "external_call_out",
        )
    )
    cse_map: dict[int, int] = {}
    seen_sig: dict[typing.Any, int] = {}

    def _sig_of(step_idx: int, depth: int = 0) -> typing.Any:
        if depth > 10:
            return None
        st_c = plan.steps[step_idx]
        nd_c = st_c.node
        if nd_c.op in _NON_CSE_OPS:
            return None
        attrs_k = _canonical_attr_value(nd_c.attrs)
        if attrs_k is None and nd_c.attrs:
            return None
        in_keys: list[typing.Any] = []
        for ch_c in st_c.inputs:
            if plan.steps[ch_c].virtual:
                sub_k = _sig_of(ch_c, depth + 1)
                if sub_k is None:
                    return None
                in_keys.append(("virt", sub_k))
            else:
                in_keys.append(("step", cse_map.get(ch_c, ch_c)))
        return (nd_c.op, sym_shapes[step_idx], nd_c.spec.dtype, tuple(in_keys), attrs_k)

    for s in steps:
        if s in no_inline_steps:
            continue
        sig = _sig_of(s)
        if sig is None:
            continue
        prev = seen_sig.get(sig)
        if prev is not None and s not in external_outputs:
            cse_map[s] = prev
        elif prev is None:
            seen_sig[sig] = s
    return cse_map


def _pack_smem_intervals(
    steps: typing.Sequence[int],
    plan: typing.Any,
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    external_outputs: frozenset[int],
    *,
    align: int = 4,
    step_dep_overrides: typing.Mapping[int, tuple[int, ...]] | None = None,
    no_inline_steps: frozenset[int] = frozenset(),
    cse_aliases: typing.Mapping[int, int] | None = None,
) -> tuple[dict[int, int], int, frozenset[int], frozenset[int]]:
    """Greedy first-fit interval packer for per-node SMEM float slots.

    Supports zero-copy ``reshape``/``stop_gradient`` aliasing and zero-SMEM
    inlining of pure ``transpose`` and single-use contiguous-slice ``scatter_add``
    steps directly into their consumers' SMEM read expressions.
    """
    last_pos = {s: idx for idx, s in enumerate(steps)}

    def _eff_nonvirt_inputs(step_i: int) -> tuple[int, ...]:
        if step_dep_overrides and step_i in step_dep_overrides:
            out_d: list[int] = []
            for ch in step_dep_overrides[step_i]:
                if not plan.steps[ch].virtual:
                    out_d.append(ch)
                else:
                    for dv in (ch, *_collect_virtual_deps(plan, ch)):
                        for ch_v in plan.steps[dv].inputs:
                            if not plan.steps[ch_v].virtual:
                                out_d.append(ch_v)
            return tuple(out_d)
        out_d = []
        for d in (step_i, *_collect_virtual_deps(plan, step_i)):
            for ch in plan.steps[d].inputs:
                if not plan.steps[ch].virtual:
                    out_d.append(ch)
        return tuple(out_d)

    # Count direct/virtual-mediated uses of every step inside `steps`.
    use_count: dict[int, int] = {s: 0 for s in steps}
    for s in steps:
        seen_in_s: set[int] = set()
        for ch in _eff_nonvirt_inputs(s):
            if ch in last_pos and ch not in seen_in_s:
                seen_in_s.add(ch)
                use_count[ch] += 1

    # Identify zero-copy reshape/stop_gradient aliases and inlineable pure index-view
    # (transpose/reshape/slice/broadcast/stop_gradient), single-use contiguous-slice
    # scatter_add, or tiny cheap elementwise steps within SMEM.
    # (Note: intentionally exclude `concat` because inlining concat into contraction loops
    # extends both inputs' SMEM lifetimes and duplicates branches inside inner loops.)
    pure_view_ops = frozenset(
        ("reshape", "transpose", "slice", "broadcast", "stop_gradient")
    )
    cheap_ew_ops = frozenset(("add", "subtract", "multiply", "neg", "scale"))

    def _is_pure_smem_view(step_i: int, depth: int = 0) -> bool:
        """Return True if step_i is a pure single-input index-view chain rooted inside `last_pos`."""
        if depth > 6:
            return False
        st_c = plan.steps[step_i]
        op_c = st_c.node.op
        if op_c not in pure_view_ops or len(st_c.inputs) != 1:
            return False
        src_c = st_c.inputs[0]
        if not plan.steps[src_c].virtual:
            return src_c in last_pos
        return _is_pure_smem_view(src_c, depth + 1)

    def _is_tiny_inline_ew(step_i: int) -> bool:
        """Return True for tiny (<=4 floats, <=2 uses) cheap EW ops on SMEM/const inputs."""
        st_c = plan.steps[step_i]
        if st_c.node.op not in cheap_ew_ops or use_count.get(step_i, 0) > 2:
            return False
        sz_c = int(_sym_product(sym_shapes[step_i]).factor)
        if sz_c > 4:
            return False
        for ch_c in st_c.inputs:
            if plan.steps[ch_c].node.op == "constant":
                continue
            if plan.steps[ch_c].virtual:
                if not _is_pure_smem_view(ch_c):
                    return False
            elif ch_c not in last_pos or ch_c in inline_steps:
                return False
        return True

    # Track direct consumers inside `steps` for safe single-use gather inlining.
    single_consumer_map: dict[int, int] = {}
    for s_c in steps:
        for ch_c in _eff_nonvirt_inputs(s_c):
            if ch_c in last_pos:
                single_consumer_map[ch_c] = s_c

    inline_gather_consumer_ops = frozenset(
        (
            "add",
            "multiply",
            "divide",
            "scaled_bilinear",
            "where",
            "cast",
            "neg",
            "abs",
            "exp",
            "expm1",
            "log",
            "log1p",
            "sqrt",
            "tanh",
            "sin",
            "cos",
            "atan2",
        )
    )

    alias_root: dict[int, int] = {}
    inline_steps: set[int] = set()
    for s in steps:
        if s in external_outputs or s in no_inline_steps:
            continue
        if cse_aliases and s in cse_aliases:
            cse_tgt = cse_aliases[s]
            if cse_tgt in last_pos and cse_tgt not in inline_steps:
                alias_root[s] = alias_root.get(cse_tgt, cse_tgt)
                continue
        st = plan.steps[s]
        op = st.node.op
        if op in ("reshape", "stop_gradient") and len(st.inputs) == 1:
            src = st.inputs[0]
            if (
                not plan.steps[src].virtual
                and src in last_pos
                and src not in inline_steps
            ):
                alias_root[s] = alias_root.get(src, src)
            elif _is_pure_smem_view(s):
                inline_steps.add(s)
        elif op in pure_view_ops:
            if _is_pure_smem_view(s):
                inline_steps.add(s)
        elif op == "scatter_add" and use_count.get(s, 0) == 1:
            positions = st.node.attrs.get("positions")
            if positions and positions == tuple(
                range(positions[0], positions[0] + len(positions))
            ):
                inline_steps.add(s)
        elif (
            op == "runtime_indexed_select"
            and use_count.get(s, 0) == 1
            and s in single_consumer_map
            and plan.steps[single_consumer_map[s]].node.op in inline_gather_consumer_ops
            and _sym_product(sym_shapes[single_consumer_map[s]])
            == _sym_product(sym_shapes[s])
        ):
            # Single-use cross-symbol gather fed directly into a same-width
            # elementwise op (e.g. h_src + h_dst): inline into the consumer to
            # avoid allocating redundant wide SMEM buffers and halving occupancy.
            inline_steps.add(s)
        elif _is_tiny_inline_ew(s):
            inline_steps.add(s)

    # Compute internal last use index within `steps`, transitively propagating
    # consumer positions back through virtuals, alias_root, and inline_steps so
    # backing SMEM slots are never freed while an alias or inline view is live!
    internal_last: dict[int, int] = {}

    def _mark_deps(step_i: int, pos: int) -> None:
        stack = [step_i]
        visited: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for ch in _eff_nonvirt_inputs(cur):
                if ch not in last_pos:
                    continue
                if ch in inline_steps:
                    stack.append(ch)
                else:
                    r = alias_root.get(ch, ch)
                    internal_last[r] = max(internal_last.get(r, 0), pos)

    for pos, s in enumerate(steps):
        if s in alias_root or s in inline_steps:
            continue
        if int(_sym_product(sym_shapes[s]).factor) == 0:
            continue
        _mark_deps(s, pos)

    intervals: list[ArenaInterval[int]] = []
    for pos, s in enumerate(steps):
        if s in inline_steps or s in alias_root:
            continue
        # If `s` is ONLY an external output and never read by a later step inside
        # this region, it writes directly to HBM and needs zero SMEM!
        if s in external_outputs and s not in internal_last:
            continue
        sz = int(_sym_product(sym_shapes[s]).factor)
        if sz == 0:
            continue
        # Align to `align` floats (4 for warp-cooperative SMEM, 1 for register-local scalar rows).
        aligned_sz = (sz + align - 1) & ~(align - 1) if align > 1 else sz
        intervals.append(
            ArenaInterval(
                key=s,
                aligned_bytes=aligned_sz,
                first_phase=pos,
                last_phase=max(pos, internal_last.get(s, pos)),
            )
        )

    packed = pack_arena_intervals(intervals, alignment=max(1, align))
    offsets: dict[int, int] = dict(packed.offsets)
    for s in steps:
        if s in alias_root:
            root = alias_root[s]
            if root in offsets:
                offsets[s] = offsets[root]

    return (
        offsets,
        packed.total_bytes,
        frozenset(s for s in alias_root if s in offsets),
        frozenset(inline_steps),
    )


def _plan_node_local_regions(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    uniform_constants: typing.Mapping[int, typing.Any],
    absorbed: frozenset[int],
    gemm_steps: frozenset[int],
    node_sym: str,
    *,
    barriers: frozenset[int] = frozenset(),
    force_materialize: frozenset[int] = frozenset(),
    absorbed_boundary_inputs: frozenset[int] | None = None,
    max_smem_floats: int = 2560,
    step_dep_overrides: typing.Mapping[int, tuple[int, ...]] | None = None,
    no_inline_steps: frozenset[int] = frozenset(),
    inline_mma_steps: frozenset[int] = frozenset(),
    inline_mma_max_smem_floats: int = 0,
    inline_mma_single_max_smem_floats: int = 0,
) -> list[_NodeLocalRegion]:
    """Partition maximal contiguous node-local step chains into fused GPU regions."""
    eligible = [
        (i in inline_mma_steps)
        or _is_node_local_step(
            plan, i, sym_shapes, uniform_constants, absorbed, gemm_steps, node_sym
        )
        for i in range(len(plan.steps))
    ]
    output_steps = {idx for _, idx in plan.outputs}

    # Precompute consumers of every materialized step (through virtual wrappers),
    # including virtual steps forced to materialize for BSS / external bindings.
    consumers: dict[int, set[int]] = {i: set() for i in range(len(plan.steps))}
    for i, st in enumerate(plan.steps):
        if (
            (st.virtual and i not in force_materialize)
            or i in absorbed
            or i in uniform_constants
        ):
            continue
        if step_dep_overrides and i in step_dep_overrides:
            for ch in step_dep_overrides[i]:
                if not plan.steps[ch].virtual:
                    consumers[ch].add(i)
                else:
                    for dv in (ch, *_collect_virtual_deps(plan, ch)):
                        for ch_v in plan.steps[dv].inputs:
                            if not plan.steps[ch_v].virtual:
                                consumers[ch_v].add(i)
        else:
            for d in (i, *_collect_virtual_deps(plan, i)):
                for ch in plan.steps[d].inputs:
                    if not plan.steps[ch].virtual:
                        consumers[ch].add(i)

    # Mark externally-consumed steps (model outputs, forced-materialized boundary
    # tensors, and live inputs of absorbed subgraphs). When the caller provides
    # exact `absorbed_boundary_inputs` for fused kernels (CSR edge / fused MLP / BSS),
    # avoid forcing dead internal intermediates of absorbed subgraphs to HBM.
    external_forced: set[int] = set(output_steps) | set(force_materialize)
    if absorbed_boundary_inputs is not None:
        external_forced.update(absorbed_boundary_inputs)
        for i in force_materialize:
            if plan.steps[i].virtual:
                for d in (i, *_collect_virtual_deps(plan, i)):
                    for ch in plan.steps[d].inputs:
                        if not plan.steps[ch].virtual and ch not in absorbed:
                            external_forced.add(ch)
    else:
        for i in absorbed | force_materialize:
            for d in (i, *_collect_virtual_deps(plan, i)):
                for ch in plan.steps[d].inputs:
                    if not plan.steps[ch].virtual and ch not in absorbed:
                        external_forced.add(ch)

    regions: list[_NodeLocalRegion] = []
    cur_chain: list[int] = []

    def _finalize(chain: list[int]) -> None:
        if not chain:
            return
        # Split into sub-regions if SMEM exceeds max_smem_floats or to separate
        # pure vectorized elementwise chains from contraction chains.
        sub_chains: list[list[int]] = []
        idx = 0
        while idx < len(chain):
            # Try growing a pure vectorized elementwise chain first when width%4==0
            # (only split single-step EW off SMEM when width >= 192 or chain length >= 2,
            # keeping 1-step descriptor normalization/de-normalization fused into SMEM!).
            s0 = chain[idx]
            w0 = int(_sym_product(sym_shapes[s0]).factor)
            if (
                s0 not in inline_mma_steps
                and w0 >= 16
                and (w0 % 4 == 0)
                and _is_pure_vec_ew_step(plan, s0, sym_shapes, w0, node_sym)
            ):
                ew_group = [s0]
                j = idx + 1
                while (
                    j < len(chain)
                    and chain[j] not in inline_mma_steps
                    and _is_pure_vec_ew_step(plan, chain[j], sym_shapes, w0, node_sym)
                ):
                    ew_group.append(chain[j])
                    j += 1
                tail_set = set(chain[j:])
                split_extra_writes = any(
                    s not in external_forced
                    and any(u in tail_set for u in consumers[s])
                    for s in ew_group
                )
                if j == len(chain) or (
                    not split_extra_writes and (len(ew_group) >= 2 or w0 >= 192)
                ):
                    sub_chains.append(ew_group)
                    idx = j
                    continue
            # Otherwise grow a general SMEM region up to max_smem_floats.
            grp = [s0]
            j = idx + 1
            while j < len(chain):
                sj = chain[j]
                wj = int(_sym_product(sym_shapes[sj]).factor)
                # Break before a multi-step wide pure-elementwise chain (e.g. fitting MLP silu)
                # so it gets the 128-bit float4 kernel, while keeping 1-step normalizations
                # (e.g. width 144) fused inside the SMEM subgraph to avoid HBM round-trips.
                if (
                    sj not in inline_mma_steps
                    and wj >= 128
                    and (wj % 4 == 0)
                    and _is_pure_vec_ew_step(plan, sj, sym_shapes, wj, node_sym)
                    and (
                        j + 1 < len(chain)
                        and chain[j + 1] not in inline_mma_steps
                        and _is_pure_vec_ew_step(
                            plan, chain[j + 1], sym_shapes, wj, node_sym
                        )
                    )
                ):
                    break
                cand = grp + [sj]
                cand_set = set(cand)
                cand_ext = frozenset(
                    s
                    for s in cand
                    if s in external_forced
                    or any(u not in cand_set for u in consumers[s])
                )
                _, smem_sz, _, _ = _pack_smem_intervals(
                    cand,
                    plan,
                    sym_shapes,
                    cand_ext,
                    step_dep_overrides=step_dep_overrides,
                    no_inline_steps=no_inline_steps,
                )
                cand_has_mma = any(s in inline_mma_steps for s in cand)
                smem_cap = (
                    inline_mma_max_smem_floats
                    if (cand_has_mma and inline_mma_max_smem_floats > 0)
                    else max_smem_floats
                )
                if smem_sz > smem_cap:
                    break
                grp = cand
                j += 1
            sub_chains.append(grp)
            idx = j

        for grp in sub_chains:
            # Strip unfused leading/trailing inline MMA steps that have neither
            # an internal NodeLocal producer nor an internal NodeLocal consumer
            # (standalone GEMMs belong to cuBLAS; inline MMA only pays off when
            # it eliminates at least one intermediate HBM round-trip).
            if inline_mma_steps and any(s in inline_mma_steps for s in grp):
                # Keep an inline MMA step iff it participates in at least one
                # internal dependency edge within `grp` AND `grp` contains at
                # least one non-MMA NodeLocal step.
                g_non_mma = {
                    s
                    for s in grp
                    if s not in inline_mma_steps
                    and plan.steps[s].node.op
                    not in ("reshape", "transpose", "slice", "stop_gradient")
                }
                if not g_non_mma:
                    continue
                g_set_all = set(grp)
                keep_mma: set[int] = set()
                for s_k in grp:
                    if s_k not in inline_mma_steps:
                        continue
                    deps_k = (
                        step_dep_overrides[s_k]
                        if (step_dep_overrides and s_k in step_dep_overrides)
                        else ()
                    )
                    has_int_prod = any(d in g_set_all for d in deps_k)
                    has_int_cons = any(u in g_set_all for u in consumers[s_k])
                    if has_int_prod or has_int_cons:
                        keep_mma.add(s_k)
                if len(keep_mma) < sum(1 for s in grp if s in inline_mma_steps):
                    # Split around any dropped unfused MMA step to preserve causality.
                    cur_sub: list[int] = []
                    for s_k in grp:
                        if s_k in inline_mma_steps and s_k not in keep_mma:
                            if cur_sub:
                                sub_chains.append(cur_sub)
                                cur_sub = []
                        else:
                            cur_sub.append(s_k)
                    if cur_sub:
                        sub_chains.append(cur_sub)
                    continue
                # Verify SMEM budget for the finalized inline-MMA group.
                _lim_mma_smf = (
                    inline_mma_single_max_smem_floats
                    if (len(keep_mma) == 1 and inline_mma_single_max_smem_floats > 0)
                    else inline_mma_max_smem_floats
                )
                if _lim_mma_smf > 0:
                    g_ext_chk = frozenset(
                        s
                        for s in grp
                        if s in external_forced
                        or any(u not in g_set_all for u in consumers[s])
                    )
                    _, sm_chk, _, _ = _pack_smem_intervals(
                        grp,
                        plan,
                        sym_shapes,
                        g_ext_chk,
                        step_dep_overrides=step_dep_overrides,
                        no_inline_steps=no_inline_steps,
                    )
                    if sm_chk > _lim_mma_smf:
                        # Split around every inline MMA step to preserve causality.
                        cur_sub = []
                        for s_k in grp:
                            if s_k in inline_mma_steps:
                                if cur_sub:
                                    sub_chains.append(cur_sub)
                                    cur_sub = []
                            else:
                                cur_sub.append(s_k)
                        if cur_sub:
                            sub_chains.append(cur_sub)
                        continue
            # Keep single-step regions for pure vec_ew (128-bit float4 loads/stores)
            # or 3D batched matmuls (warp-cooperative register-tiled Path A/B).
            w0 = int(_sym_product(sym_shapes[grp[0]]).factor)
            is_ew = (
                not any(s in inline_mma_steps for s in grp)
                and w0 >= 16
                and (w0 % 4 == 0)
                and all(
                    _is_pure_vec_ew_step(plan, s, sym_shapes, w0, node_sym) for s in grp
                )
            )
            is_warp_matmul = len(grp) == 1 and (
                (
                    plan.steps[grp[0]].node.op == "einsum"
                    and len(plan.steps[grp[0]].inputs) == 2
                    and len(sym_shapes[grp[0]]) == 3
                    and w0 >= 64
                )
                or (
                    plan.steps[grp[0]].node.op == "sampled_contract"
                    and len(plan.steps[grp[0]].inputs) == 2
                    and len(sym_shapes[grp[0]]) == 2
                )
            )
            # Also promote single-step coalesced non-leading `(B_static, sym, W)`
            # ops (or leading-sym ops consuming a non-leading `(B_static, sym, W)`
            # tensor) when the inner trailing width is a multiple of 32, replacing
            # scalar-modulo `step_gen` divisions by `sym` with 128-byte coalesced
            # warp-per-node loads and stores.
            is_coalesced_nonlead = False
            if len(grp) == 1 and not is_ew and not is_warp_matmul:
                s_nl0 = grp[0]
                # Preserve zero-copy interleaved-batch transpose elision for
                # standalone (sym, B, K) <-> (B, sym, K) transposes adjacent to
                # a static-B>1 batched GEMM (eliding the kernel completely beats
                # launching a coalesced NodeLocal transpose).
                _skip_interleaved_tr = False
                if plan.steps[s_nl0].node.op == "transpose":
                    _nl_cons = consumers[s_nl0]
                    if _nl_cons and all(
                        c in gemm_steps
                        and _gemm_sym_dims(plan, c, sym_shapes)[0].is_static
                        and _gemm_sym_dims(plan, c, sym_shapes)[0].factor > 1
                        for c in _nl_cons
                    ):
                        _skip_interleaved_tr = True
                    else:
                        for d_tr in (s_nl0, *_collect_virtual_deps(plan, s_nl0)):
                            for ch_tr in plan.steps[d_tr].inputs:
                                if (
                                    not plan.steps[ch_tr].virtual
                                    and ch_tr in gemm_steps
                                    and _gemm_sym_dims(plan, ch_tr, sym_shapes)[
                                        0
                                    ].is_static
                                    and _gemm_sym_dims(plan, ch_tr, sym_shapes)[
                                        0
                                    ].factor
                                    > 1
                                ):
                                    _skip_interleaved_tr = True
                                    break
                            if _skip_interleaved_tr:
                                break
                nl_out_info = _nonlead_sym_layout(sym_shapes[s_nl0], node_sym)
                if _skip_interleaved_tr:
                    is_coalesced_nonlead = False
                elif (
                    nl_out_info is not None
                    and nl_out_info[1] >= 32
                    and (nl_out_info[1] % 32 == 0)
                ):
                    is_coalesced_nonlead = True
                elif (
                    w0 >= 32
                    and (w0 % 32 == 0)
                    and _leading_sym_axis(sym_shapes[s_nl0], node_sym) is not None
                ):
                    for d_nl0 in (s_nl0, *_collect_virtual_deps(plan, s_nl0)):
                        for ch_nl0 in plan.steps[d_nl0].inputs:
                            if not plan.steps[ch_nl0].virtual:
                                nl_in_info = _nonlead_sym_layout(
                                    sym_shapes[ch_nl0], node_sym
                                )
                                if (
                                    nl_in_info is not None
                                    and nl_in_info[1] >= 32
                                    and (nl_in_info[1] % 32 == 0)
                                ):
                                    is_coalesced_nonlead = True
                                    break
                        if is_coalesced_nonlead:
                            break
            if (
                len(grp) == 1
                and not is_ew
                and not is_warp_matmul
                and not is_coalesced_nonlead
            ):
                continue
            grp_set = set(grp)
            ext_out = frozenset(
                s
                for s in grp
                if s in external_forced or any(u not in grp_set for u in consumers[s])
            )
            if is_ew:
                # For pure vec_ew, every element is independent across channels -> 0 SMEM!
                regions.append(
                    _NodeLocalRegion(
                        region_id=len(regions),
                        steps=tuple(grp),
                        external_outputs=ext_out,
                        smem_offsets={},
                        smem_floats=0,
                        is_vec_ew=True,
                        vec_width=w0,
                        sym_name=node_sym,
                    )
                )
            else:
                grp_cse = _find_region_structural_cse(
                    grp,
                    plan,
                    sym_shapes,
                    ext_out,
                    no_inline_steps=no_inline_steps,
                )
                smem_offs, smem_floats, smem_aliases, smem_inlines = (
                    _pack_smem_intervals(
                        grp,
                        plan,
                        sym_shapes,
                        ext_out,
                        step_dep_overrides=step_dep_overrides,
                        no_inline_steps=no_inline_steps,
                        cse_aliases=grp_cse or None,
                    )
                )
                regions.append(
                    _NodeLocalRegion(
                        region_id=len(regions),
                        steps=tuple(grp),
                        external_outputs=ext_out,
                        smem_offsets=smem_offs,
                        smem_floats=smem_floats,
                        is_vec_ew=False,
                        vec_width=0,
                        sym_name=node_sym,
                        smem_aliases=smem_aliases,
                        smem_inlines=smem_inlines,
                        smem_alias_targets=tuple(
                            sorted(
                                (s_d, grp_cse[s_d])
                                for s_d in grp_cse
                                if s_d in smem_aliases
                            )
                        ),
                    )
                )

    _HARD_CHAIN_BREAK_OPS = frozenset(
        (
            "runtime_indexed_scatter_add",
            "runtime_indexed_max",
            "runtime_cartesian_scatter_add",
            "runtime_segment_sum",
            "runtime_segment_broadcast",
            "grouped_einsum",
            "cholesky",
            "triangular_solve",
            "solve",
            "eigh_values",
            "eigh_vectors",
            "conv_nd",
            "conv_nd_transpose",
            "fft",
            "ifft",
        )
    )
    skipped_since_last = False
    chain_dyn_inputs: set[int] = set()
    for i, st in enumerate(plan.steps):
        if i in barriers or (i in gemm_steps and i not in inline_mma_steps):
            _finalize(cur_chain)
            cur_chain = []
            chain_dyn_inputs.clear()
            skipped_since_last = False
            continue
        if st.virtual or i in absorbed or i in uniform_constants:
            continue
        if st.node.op in ("input", "constant"):
            continue
        if eligible[i]:
            # Causal invariant: a fused NodeLocal kernel launches at cur_chain[0].
            # Never fuse step `i` into cur_chain if `i` depends on any non-virtual
            # step produced at or after cur_chain[0] that is NOT already in cur_chain
            # (e.g. an interleaved row_dot, GEMM, or absorbed kernel launch).
            deps_causal = (
                step_dep_overrides[i]
                if (
                    i in inline_mma_steps
                    and step_dep_overrides
                    and i in step_dep_overrides
                )
                else tuple(
                    ch
                    for d in (i, *_collect_virtual_deps(plan, i))
                    for ch in plan.steps[d].inputs
                    if not plan.steps[ch].virtual
                )
            )
            if cur_chain:
                chain_start = cur_chain[0]
                chain_set = set(cur_chain)
                breaks_causal = False
                reads_chain = False
                shares_input = False
                for ch in deps_causal:
                    if ch in chain_set:
                        reads_chain = True
                    elif (
                        ch not in uniform_constants
                        and plan.steps[ch].node.op not in ("input", "constant")
                        and ch >= chain_start
                    ):
                        breaks_causal = True
                        break
                    elif ch in chain_dyn_inputs:
                        shares_input = True
                # When unrelated non-eligible steps (e.g. interleaved ops on another
                # dynamic symbol) appeared since the previous chain step, bridge
                # across them when `i` directly consumes `cur_chain` OR shares a
                # non-trivial dynamic input with `cur_chain` (sibling fusion), while
                # preserving exact causal safety (`not breaks_causal`).
                if breaks_causal or (
                    skipped_since_last and not reads_chain and not shares_input
                ):
                    _finalize(cur_chain)
                    cur_chain = []
                    chain_dyn_inputs.clear()
            cur_chain.append(i)
            for ch in deps_causal:
                if (
                    ch not in uniform_constants
                    and _sym_product(sym_shapes[ch]).sym == node_sym
                    and int(_sym_product(sym_shapes[ch]).factor) >= 16
                ):
                    chain_dyn_inputs.add(ch)
            skipped_since_last = False
        else:
            # Cross-symbol scatters/solvers or steps on the SAME symbol (e.g. fp64
            # casts or wide contractions) remain hard boundaries; unrelated steps on
            # other symbols / static metadata may be bridged for producer-consumer
            # or shared-input sibling fusion within a bounded window.
            is_same_sym = _single_sym_axis(sym_shapes[i], node_sym) is not None
            if (
                st.node.op in _HARD_CHAIN_BREAK_OPS
                or is_same_sym
                or (cur_chain and (i - cur_chain[-1]) > 48)
            ):
                _finalize(cur_chain)
                cur_chain = []
                chain_dyn_inputs.clear()
                skipped_since_last = False
            elif cur_chain:
                skipped_since_last = True
    _finalize(cur_chain)
    return regions
