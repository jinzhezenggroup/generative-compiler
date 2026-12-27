"""Runtime-shape AOT C++ (host BLAS) code generator for TensorIR.

Consumes plans built by :mod:`generative_compiler.tensor.runtime_aot_plan` and
is re-exported through :mod:`generative_compiler.tensor.runtime_aot`.
"""


from __future__ import annotations

from typing import TYPE_CHECKING

from .fusion import (
    FusedElementwiseGroup,
)
from .ir import Node
from .native_arena import SymbolicArenaPlan
from .program import Program

if TYPE_CHECKING:
    from collections.abc import Iterable



from .runtime_aot_plan import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    _broadcast_coord_decode_lines,
    _classify_constant,
    _coalesce_symbolic_transpose,
    _common_preamble,
    _contiguous_scatter_start,
    _emit_arena_query,
    _emit_work_query,
    _execution_nodes,
    _flat_coords_expr,
    _flat_dims_coords_expr,
    _fraction_hex,
    _GemmAccumOverride,
    _grouped_gemm_recipe,
    _grouped_label_dims,
    _input_field_decls,
    _label_dims,
    _lower_aot_power,
    _ordered_inputs,
    _packed_gemm_recipe,
    _partition_functions,
    _plan_runtime_program,
    _PreparedProgramPlan,
    _prod_expr,
    _product_expr,
    _ResidualAddPlan,
    _scaled_bilinear_cpu_helper,
    _spec_size,
    _validate_aot_bundle,
)


def _emit_cpu_fused_group(
    group: FusedElementwiseGroup,
    out_ptr: str,
    names: dict[Node, str],
    shape_spec: RuntimeShapeSpec,
    *,
    residual_add: _ResidualAddPlan | None = None,
) -> list[str]:
    """Emit one fused vectorizable (and OpenMP-capable) C++ loop with fail-closed checks."""
    is_reduce = group.is_full_reduce
    iter_spec = group.root.inputs[0].spec if is_reduce else group.root.spec
    elem_members = group.members[:-1] if is_reduce else group.members
    iter_size = _spec_size(iter_spec, shape_spec, checked=True)

    local_var: dict[Node, str] = {}
    ops_present = {m.op for m in elem_members}
    needed_axes: set[int] = {
        ax for m in elem_members if m.op == "broadcast" for ax in m.attrs["axes"]
    }
    for m in elem_members:
        if m.op == "transpose":
            needed_axes.update(range(len(m.attrs["axes"])))

    err_flags: list[tuple[str, str]] = []
    if "divide" in ops_present:
        err_flags.append(("aot_err_zero_div", "zero AOT denominator"))
    if "sqrt" in ops_present:
        err_flags.append(("aot_err_neg_sqrt", "negative AOT sqrt"))
    if "log" in ops_present:
        err_flags.append(("aot_err_nonpos_log", "nonpositive AOT log"))
    if "power" in ops_present:
        err_flags.append(("aot_err_nonpos_pow", "nonpositive AOT power base"))
    if "scaled_bilinear" in ops_present:
        err_flags.append(("aot_err_scaled_bilinear", "nonfinite AOT scaled_bilinear"))
    err_flags.append(("aot_err_nonfinite", "nonfinite AOT fused elementwise"))

    lines: list[str] = ["  {", f"    const std::size_t aot_n = {iter_size};"]
    for flag, _ in err_flags:
        lines.append(f"    int {flag} = 0;")
    if is_reduce:
        lines.append("    double aot_acc = 0.0;")

    # Hoist scalar broadcasts outside the hot loop so GCC/Clang broadcast them
    # once into vector registers without per-element loads.
    hoisted_scalar: dict[Node, str] = {}
    for k, member in enumerate(elem_members):
        if member.op == "broadcast" and not member.attrs["axes"]:
            b_src = member.inputs[0]
            if b_src not in group.absorbed:
                sname = f"aot_bc{k}"
                hoisted_scalar[member] = sname
                lines.append(
                    f"    const double {sname} = (aot_n > 0) ? {names[b_src]}[0] : 0.0;"
                )

    omp_clauses: list[str] = []
    if is_reduce:
        omp_clauses.append("reduction(+:aot_acc)")
    omp_clauses.append(f"reduction(|:{', '.join(flag for flag, _ in err_flags)})")
    lines += [
        "#ifdef _OPENMP",
        f"#pragma omp parallel for {' '.join(omp_clauses)} if(aot_n >= 16384)",
        "#endif",
        "    for (std::size_t aot_i = 0; aot_i < aot_n; ++aot_i) {",
    ]
    lines += _broadcast_coord_decode_lines(
        iter_spec, needed_axes, shape_spec, flat_var="aot_i", indent="      "
    )

    def _ref(src: Node) -> str:
        if src in local_var:
            return local_var[src]
        return f"{names[src]}[aot_i]"

    for k, member in enumerate(elem_members):
        v = f"aot_v{k}"
        local_var[member] = v
        mop = member.op
        if mop == "constant":
            _, val = _classify_constant(member)
            lines.append(f"      const double {v} = {float(val).hex()};")
        elif mop == "broadcast":
            b_src = member.inputs[0]
            axes = tuple(member.attrs["axes"])
            if b_src in local_var:
                lines.append(f"      const double {v} = {local_var[b_src]};")
            elif not axes:
                lines.append(f"      const double {v} = {hoisted_scalar[member]};")
            else:
                src_idx = _flat_coords_expr(
                    [f"aot_c{a}" for a in axes], b_src.spec, shape_spec
                )
                lines.append(f"      const double {v} = {names[b_src]}[{src_idx}];")
        elif mop == "transpose":
            t_src = member.inputs[0]
            axes = tuple(member.attrs["axes"])
            src_coords = [""] * len(axes)
            for out_ax, src_ax in enumerate(axes):
                src_coords[src_ax] = f"aot_c{out_ax}"
            src_idx = _flat_coords_expr(src_coords, t_src.spec, shape_spec)
            lines.append(f"      const double {v} = {names[t_src]}[{src_idx}];")
        elif mop == "stop_gradient":
            lines.append(f"      const double {v} = {_ref(member.inputs[0])};")
        elif mop == "add":
            if member is group.root and residual_add is not None:
                terms = [
                    f"{out_ptr}[aot_i]",
                    *(
                        f"{_fraction_hex(coeff)} * {_ref(src)}"
                        for src, coeff in residual_add.terms
                    ),
                ]
            else:
                terms = [
                    f"{_fraction_hex(coeff)} * {_ref(src)}"
                    for src, coeff in zip(
                        member.inputs, member.attrs["coefficients"], strict=True
                    )
                ]
            lines.append(f"      const double {v} = {' + '.join(terms)};")
        elif mop == "multiply":
            lines.append(
                f"      const double {v} = {_ref(member.inputs[0])} * {_ref(member.inputs[1])};"
            )
        elif mop == "divide":
            a, b = _ref(member.inputs[0]), _ref(member.inputs[1])
            lines.append(f"      const double aot_d{k} = {b};")
            lines.append(f"      if (aot_d{k} == 0.0) aot_err_zero_div = 1;")
            lines.append(
                f"      const double {v} = (aot_d{k} == 0.0) ? std::numeric_limits<double>::quiet_NaN() : ({a} / aot_d{k});"
            )
        elif mop == "power":
            a = _ref(member.inputs[0])
            setup, expr = _lower_aot_power(
                f"aot_b{k}", member.attrs["exponent"], cuda=False, prefix=f"aot_pw{k}"
            )
            lines.append(f"      const double aot_b{k} = {a};")
            lines.append(
                f"      const bool aot_ok_p{k} = (aot_b{k} > 0.0) && std::isfinite(aot_b{k});"
            )
            lines.append(f"      if (!aot_ok_p{k}) aot_err_nonpos_pow = 1;")
            lines.append(
                f"      double {v} = std::numeric_limits<double>::quiet_NaN();"
            )
            lines.append(f"      if (aot_ok_p{k}) {{")
            for stmt in setup:
                lines.append(f"        {stmt}")
            lines.append(f"        {v} = {expr};")
            lines.append("      }")
        elif mop == "sqrt":
            a = _ref(member.inputs[0])
            lines.append(f"      const double aot_x{k} = {a};")
            lines.append(f"      const bool aot_ok_s{k} = (aot_x{k} >= 0.0);")
            lines.append(f"      if (!aot_ok_s{k}) aot_err_neg_sqrt = 1;")
            lines.append(
                f"      const double {v} = aot_ok_s{k} ? std::sqrt(aot_x{k}) : std::numeric_limits<double>::quiet_NaN();"
            )
        elif mop == "log":
            a = _ref(member.inputs[0])
            lines.append(f"      const double aot_x{k} = {a};")
            lines.append(f"      const bool aot_ok_l{k} = (aot_x{k} > 0.0);")
            lines.append(f"      if (!aot_ok_l{k}) aot_err_nonpos_log = 1;")
            lines.append(
                f"      const double {v} = aot_ok_l{k} ? std::log(aot_x{k}) : std::numeric_limits<double>::quiet_NaN();"
            )
        elif mop == "exp":
            lines.append(
                f"      const double {v} = std::exp({_ref(member.inputs[0])});"
            )
        elif mop == "scaled_bilinear":
            args = ", ".join(_ref(src) for src in member.inputs)
            lines.append(f"      double {v} = 0.0;")
            lines.append(
                f"      if (!generated_scaled_bilinear({args}, {v})) {{ aot_err_scaled_bilinear = 1; {v} = std::numeric_limits<double>::quiet_NaN(); }}"
            )
        else:
            raise ValueError(f"unsupported fused CPU elementwise op: {mop!r}")
        if mop not in ("constant", "broadcast"):
            lines.append(f"      if (!std::isfinite({v})) aot_err_nonfinite = 1;")

    if is_reduce:
        src_var = local_var[group.root.inputs[0]]
        lines.append(f"      aot_acc += {src_var};")
    else:
        root_var = local_var[group.root]
        lines.append(f"      {out_ptr}[aot_i] = {root_var};")
    lines.append("    }")
    for flag, msg in err_flags:
        lines.append(f'    if ({flag}) throw std::runtime_error("{msg}");')
    if is_reduce:
        lines.append(
            '    if (!std::isfinite(aot_acc)) throw std::runtime_error("nonfinite AOT reduce");'
        )
        lines.append(f"    {out_ptr}[0] = aot_acc;")
    lines.append("  }")
    return lines



def _emit_cpu_gemm_helper() -> list[str]:
    return [
        "using HostGemmFn = void(*)(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,",
        "                           double alpha, const double* a, std::size_t lda,",
        "                           const double* b, std::size_t ldb, double beta,",
        "                           double* c, std::size_t ldc);",
        "inline void default_row_major_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,",
        "                                   double alpha, const double* a, std::size_t lda,",
        "                                   const double* b, std::size_t ldb, double beta,",
        "                                   double* c, std::size_t ldc) {",
        "  for (std::size_t i = 0; i < m; ++i) {",
        "    for (std::size_t j = 0; j < n; ++j) {",
        "      double acc = 0.0;",
        "      for (std::size_t p = 0; p < k; ++p) {",
        "        const double av = trans_a ? a[p * lda + i] : a[i * lda + p];",
        "        const double bv = trans_b ? b[j * ldb + p] : b[p * ldb + j];",
        "        acc += av * bv;",
        "      }",
        "      c[i * ldc + j] = (beta == 0.0 ? 0.0 : beta * c[i * ldc + j]) + alpha * acc;",
        "    }",
        "  }",
        "}",
        "inline void run_row_major_gemm(HostGemmFn gemm, bool trans_a, bool trans_b,",
        "                               std::size_t batch, std::size_t m, std::size_t n, std::size_t k,",
        "                               double alpha, const double* a, const double* b, double* c,",
        "                               double beta = 0.0) {",
        "  if (batch == 0 || m == 0 || n == 0) return;",
        "  const std::size_t total = checked_product({batch, m, n});",
        "  if (k == 0) {",
        "    if (beta == 0.0) { std::fill_n(c, total, 0.0); return; }",
        "    for (std::size_t idx = 0; idx < total; ++idx) {",
        "      if (beta != 1.0) c[idx] *= beta;",
        '      if (!std::isfinite(c[idx])) throw std::runtime_error("nonfinite AOT GEMM output");',
        "    }",
        "    return;",
        "  }",
        "  const HostGemmFn fn = gemm ? gemm : &default_row_major_gemm;",
        "  const std::size_t lda = trans_a ? m : k;",
        "  const std::size_t ldb = trans_b ? k : n;",
        "  const std::size_t stride_a = checked_product({m, k});",
        "  const std::size_t stride_b = checked_product({k, n});",
        "  const std::size_t stride_c = checked_product({m, n});",
        "  for (std::size_t bi = 0; bi < batch; ++bi) {",
        "    fn(trans_a, trans_b, m, n, k, alpha, a + bi * stride_a, lda, b + bi * stride_b, ldb, beta, c + bi * stride_c, n);",
        "  }",
        "  for (std::size_t idx = 0; idx < total; ++idx) {",
        '    if (!std::isfinite(c[idx])) throw std::runtime_error("nonfinite AOT GEMM output");',
        "  }",
        "}",
        "inline void run_cpu_batched_transpose(const double* src, double* dst,",
        "                                      std::size_t batch, std::size_t rows, std::size_t cols) {",
        "  if (batch == 0 || rows == 0 || cols == 0) return;",
        "  constexpr std::size_t kTile = 16;",
        "  const std::size_t rc = rows * cols;",
        "  const std::size_t row_tiles = (rows + kTile - 1) / kTile;",
        "  const std::size_t col_tiles = (cols + kTile - 1) / kTile;",
        "  const std::size_t rc_tiles = row_tiles * col_tiles;",
        "  const std::size_t total_tiles = batch * rc_tiles;",
        "#ifdef _OPENMP",
        "  const std::size_t total = batch * rc;",
        "#pragma omp parallel for schedule(static) if(total >= 16384)",
        "#endif",
        "  for (std::size_t t = 0; t < total_tiles; ++t) {",
        "    const std::size_t b = t / rc_tiles;",
        "    const std::size_t tile_rem = t - b * rc_tiles;",
        "    const std::size_t rt = tile_rem / col_tiles;",
        "    const std::size_t ct = tile_rem - rt * col_tiles;",
        "    const std::size_t r0 = rt * kTile;",
        "    const std::size_t c0 = ct * kTile;",
        "    const std::size_t r_len = (r0 + kTile < rows) ? kTile : (rows - r0);",
        "    const std::size_t c_len = (c0 + kTile < cols) ? kTile : (cols - c0);",
        "    const double* s_base = src + b * rc;",
        "    double* d_base = dst + b * rc;",
        "    double buf[kTile][kTile + 1];",
        "    for (std::size_t r = 0; r < r_len; ++r) {",
        "      const double* s_row = s_base + (r0 + r) * cols + c0;",
        "      for (std::size_t c = 0; c < c_len; ++c) {",
        "        buf[c][r] = s_row[c];",
        "      }",
        "    }",
        "    for (std::size_t c = 0; c < c_len; ++c) {",
        "      double* d_row = d_base + (c0 + c) * rows + r0;",
        "      for (std::size_t r = 0; r < r_len; ++r) {",
        "        d_row[r] = buf[c][r];",
        "      }",
        "    }",
        "  }",
        "}",
    ]



def _emit_nested_loops(
    dims: list[str],
    vars_: list[str],
    body_lines: list[str],
    *,
    base_indent: str = "  ",
    track_flat: bool = False,
    omp_parallel: bool = False,
    size_expr: str | None = None,
) -> list[str]:
    """Emit division-free nested loops over symbolic extents (no flat % /).

    When ``omp_parallel=True`` and ``track_flat=True``, each outer iteration
    computes its starting flat offset directly from outer loop coordinates so
    OpenMP parallel execution is completely race-free and division-free.
    """
    if not dims:
        if track_flat:
            return [
                f"{base_indent}{{",
                f"{base_indent}  const std::size_t flat = 0;",
                *(f"{base_indent}  {line}" for line in body_lines),
                f"{base_indent}}}",
            ]
        return [f"{base_indent}{line}" for line in body_lines]
    if omp_parallel and track_flat:
        total_expr = size_expr if size_expr is not None else _product_expr(dims)
        lines = [
            f"{base_indent}{{",
            f"{base_indent}  const std::size_t aot_n = {total_expr};",
            f"{base_indent}  if (aot_n) {{",
        ]
        if len(dims) == 1:
            lines += [
                "#ifdef _OPENMP",
                "#pragma omp parallel for schedule(static) if(aot_n >= 16384)",
                "#endif",
                f"{base_indent}    for (std::size_t {vars_[0]} = 0; {vars_[0]} < ({dims[0]}); ++{vars_[0]}) {{",
                f"{base_indent}      const std::size_t flat = {vars_[0]};",
                *(f"{base_indent}      {line}" for line in body_lines),
                f"{base_indent}    }}",
                f"{base_indent}  }}",
                f"{base_indent}}}",
            ]
            return lines
        inner_stride = _product_expr(dims[2:])
        if len(dims) > 2:
            lines.append(
                f"{base_indent}    const std::size_t aot_stride = {inner_stride};"
            )
        lines += [
            "#ifdef _OPENMP",
            "#pragma omp parallel for collapse(2) schedule(static) if(aot_n >= 16384)",
            "#endif",
            f"{base_indent}    for (std::size_t {vars_[0]} = 0; {vars_[0]} < ({dims[0]}); ++{vars_[0]}) {{",
            f"{base_indent}      for (std::size_t {vars_[1]} = 0; {vars_[1]} < ({dims[1]}); ++{vars_[1]}) {{",
        ]
        if len(dims) == 2:
            lines.append(
                f"{base_indent}        const std::size_t flat = {vars_[0]} * ({dims[1]}) + {vars_[1]};"
            )
            for line in body_lines:
                lines.append(f"{base_indent}        {line}")
        else:
            lines.append(
                f"{base_indent}        std::size_t flat = ({vars_[0]} * ({dims[1]}) + {vars_[1]}) * aot_stride;"
            )
            indent = f"{base_indent}        "
            for var, dim in zip(vars_[2:], dims[2:], strict=True):
                lines.append(
                    f"{indent}for (std::size_t {var} = 0; {var} < ({dim}); ++{var}) {{"
                )
                indent += "  "
            for line in body_lines:
                lines.append(f"{indent}{line}")
            lines.append(f"{indent}++flat;")
            for _ in dims[2:]:
                indent = indent[:-2]
                lines.append(f"{indent}}}")
        lines += [
            f"{base_indent}      }}",
            f"{base_indent}    }}",
            f"{base_indent}  }}",
            f"{base_indent}}}",
        ]
        return lines
    lines = []
    indent = base_indent
    if track_flat:
        lines.append(f"{indent}{{")
        indent += "  "
        lines.append(f"{indent}std::size_t flat = 0;")
    for var, dim in zip(vars_, dims, strict=True):
        lines.append(
            f"{indent}for (std::size_t {var} = 0; {var} < ({dim}); ++{var}) {{"
        )
        indent += "  "
    for line in body_lines:
        lines.append(f"{indent}{line}")
    if track_flat:
        lines.append(f"{indent}++flat;")
    for _ in dims:
        indent = indent[:-2]
        lines.append(f"{indent}}}")
    if track_flat:
        indent = indent[:-2]
        lines.append(f"{indent}}}")
    return lines



def _emit_cpu_node(
    node: Node,
    out_ptr: str,
    names: dict[Node, str],
    shape_spec: RuntimeShapeSpec,
    *,
    gemm_override: _GemmAccumOverride | None = None,
    residual_add: _ResidualAddPlan | None = None,
) -> list[str]:
    size = _spec_size(node.spec, shape_spec, checked=True)
    lines: list[str] = []
    op = node.op
    if op == "constant":
        kind, value = _classify_constant(node)
        if kind == "scalar":
            lines.append(f"  {out_ptr}[0] = {float(value).hex()};")
        elif kind == "uniform":
            lines.append(f"  std::fill_n({out_ptr}, {size}, {float(value).hex()});")
        elif kind == "identity":
            n = shape_spec.dimension_for_index(node.spec.indices[0])
            lines += [
                f"  std::fill_n({out_ptr}, {size}, 0.0);",
                f"  for (std::size_t i = 0; i < {n}; ++i) {out_ptr}[i * ({n}) + i] = 1.0;",
            ]
    elif op == "stop_gradient":
        lines.append(f"  std::copy_n({names[node.inputs[0]]}, {size}, {out_ptr});")
    elif op == "add":
        if residual_add is not None:
            if not residual_add.terms:
                return []
            terms = [
                f"{out_ptr}[i]",
                *(
                    f"{_fraction_hex(coeff)} * {names[src]}[i]"
                    for src, coeff in residual_add.terms
                ),
            ]
        else:
            terms = [
                f"{_fraction_hex(coeff)} * {names[src]}[i]"
                for src, coeff in zip(
                    node.inputs, node.attrs["coefficients"], strict=True
                )
            ]
        # Single-pass exception-free loop enables GCC/Clang auto-vectorization
        # and OpenMP scaling while preserving fail-closed finiteness checks.
        lines += [
            "  {",
            f"    const std::size_t aot_n = {size};",
            "    int aot_err = 0;",
            "#ifdef _OPENMP",
            "#pragma omp parallel for reduction(|:aot_err) if(aot_n >= 16384)",
            "#endif",
            "    for (std::size_t i = 0; i < aot_n; ++i) {",
            f"      const double aot_v = {' + '.join(terms)};",
            f"      {out_ptr}[i] = aot_v;",
            "      if (!std::isfinite(aot_v)) aot_err = 1;",
            "    }",
            '    if (aot_err) throw std::runtime_error("nonfinite AOT add");',
            "  }",
        ]
    elif op == "multiply":
        a, b = names[node.inputs[0]], names[node.inputs[1]]
        lines += [
            "  {",
            f"    const std::size_t aot_n = {size};",
            "    int aot_err = 0;",
            "#ifdef _OPENMP",
            "#pragma omp parallel for reduction(|:aot_err) if(aot_n >= 16384)",
            "#endif",
            "    for (std::size_t i = 0; i < aot_n; ++i) {",
            f"      const double aot_v = {a}[i] * {b}[i];",
            f"      {out_ptr}[i] = aot_v;",
            "      if (!std::isfinite(aot_v)) aot_err = 1;",
            "    }",
            '    if (aot_err) throw std::runtime_error("nonfinite AOT multiply");',
            "  }",
        ]
    elif op == "divide":
        a, b = names[node.inputs[0]], names[node.inputs[1]]
        lines += [
            "  {",
            f"    const std::size_t aot_n = {size};",
            "    int aot_err_zero = 0;",
            "    int aot_err_nf = 0;",
            "#ifdef _OPENMP",
            "#pragma omp parallel for reduction(|:aot_err_zero, aot_err_nf) if(aot_n >= 16384)",
            "#endif",
            "    for (std::size_t i = 0; i < aot_n; ++i) {",
            f"      const double aot_den = {b}[i];",
            "      if (aot_den == 0.0) {",
            "        aot_err_zero = 1;",
            "      } else {",
            f"        const double aot_v = {a}[i] / aot_den;",
            f"        {out_ptr}[i] = aot_v;",
            "        if (!std::isfinite(aot_v)) aot_err_nf = 1;",
            "      }",
            "    }",
            '    if (aot_err_zero) throw std::runtime_error("zero AOT denominator");',
            '    if (aot_err_nf) throw std::runtime_error("nonfinite AOT divide");',
            "  }",
        ]
    elif op == "power":
        a = names[node.inputs[0]]
        setup, expr = _lower_aot_power(
            "aot_base", node.attrs["exponent"], cuda=False, prefix="aot_pw"
        )
        lines += [
            "  {",
            f"    const std::size_t aot_n = {size};",
            "    int aot_err_dom = 0;",
            "    int aot_err_nf = 0;",
            "#ifdef _OPENMP",
            "#pragma omp parallel for reduction(|:aot_err_dom, aot_err_nf) if(aot_n >= 16384)",
            "#endif",
            "    for (std::size_t i = 0; i < aot_n; ++i) {",
            f"      const double aot_base = {a}[i];",
            "      if (!(aot_base > 0.0) || !std::isfinite(aot_base)) {",
            "        aot_err_dom = 1;",
            "      } else {",
            *(f"        {stmt}" for stmt in setup),
            f"        const double aot_v = {expr};",
            f"        {out_ptr}[i] = aot_v;",
            "        if (!std::isfinite(aot_v)) aot_err_nf = 1;",
            "      }",
            "    }",
            '    if (aot_err_dom) throw std::runtime_error("nonpositive AOT power base");',
            '    if (aot_err_nf) throw std::runtime_error("nonfinite AOT power");',
            "  }",
        ]
    elif op in ("sqrt", "exp", "log"):
        a = names[node.inputs[0]]
        if op == "sqrt":
            dom_cond = "!(aot_arg >= 0.0)"
            dom_msg = "negative AOT sqrt"
        elif op == "log":
            dom_cond = "!(aot_arg > 0.0)"
            dom_msg = "nonpositive AOT log"
        else:
            dom_cond = None
            dom_msg = ""
        lines += [
            "  {",
            f"    const std::size_t aot_n = {size};",
            *(["    int aot_err_dom = 0;"] if dom_cond is not None else []),
            "    int aot_err_nf = 0;",
            "#ifdef _OPENMP",
            f"#pragma omp parallel for reduction(|:{'aot_err_dom, aot_err_nf' if dom_cond is not None else 'aot_err_nf'}) if(aot_n >= 16384)",
            "#endif",
            "    for (std::size_t i = 0; i < aot_n; ++i) {",
            f"      const double aot_arg = {a}[i];",
        ]
        if dom_cond is not None:
            lines += [
                f"      if ({dom_cond}) {{",
                "        aot_err_dom = 1;",
                "      } else {",
                f"        const double aot_v = std::{op}(aot_arg);",
                f"        {out_ptr}[i] = aot_v;",
                "        if (!std::isfinite(aot_v)) aot_err_nf = 1;",
                "      }",
            ]
        else:
            lines += [
                f"      const double aot_v = std::{op}(aot_arg);",
                f"      {out_ptr}[i] = aot_v;",
                "      if (!std::isfinite(aot_v)) aot_err_nf = 1;",
            ]
        lines += [
            "    }",
            *(
                [f'    if (aot_err_dom) throw std::runtime_error("{dom_msg}");']
                if dom_cond is not None
                else []
            ),
            f'    if (aot_err_nf) throw std::runtime_error("nonfinite AOT {op}");',
            "  }",
        ]
    elif op == "scaled_bilinear":
        args = ", ".join(f"{names[src]}[i]" for src in node.inputs)
        lines += [
            f"  for (std::size_t i = 0; i < {size}; ++i) {{",
            "    double value = 0.0;",
            f'    if (!generated_scaled_bilinear({args}, value)) throw std::runtime_error("nonfinite AOT scaled_bilinear");',
            f"    {out_ptr}[i] = value;",
            "  }",
        ]
    elif op == "reshape":
        src = node.inputs[0]
        src_size = _spec_size(src.spec, shape_spec, checked=True)
        lines += [
            f'  if ({src_size} != {size}) throw std::invalid_argument("AOT reshape size mismatch");',
            f"  if ({size}) std::copy_n({names[src]}, {size}, {out_ptr});",
        ]
    elif op == "transpose":
        src = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        group_dims, perm = _coalesce_symbolic_transpose(dims, axes)
        if len(perm) <= 1:
            lines.append(f"  if ({size}) std::copy_n({names[src]}, {size}, {out_ptr});")
        elif perm == [1, 0]:
            lines += [
                f"  if ({size}) {{",
                f"    run_cpu_batched_transpose({names[src]}, {out_ptr}, 1, {group_dims[1]}, {group_dims[0]});",
                "  }",
            ]
        elif perm == [0, 2, 1]:
            lines += [
                f"  if ({size}) {{",
                f"    run_cpu_batched_transpose({names[src]}, {out_ptr}, {group_dims[0]}, {group_dims[2]}, {group_dims[1]});",
                "  }",
            ]
        else:
            g_count = len(perm)
            g_vars = [f"aot_g{g}" for g in range(g_count)]
            g_decls = [
                f"    const std::size_t {var} = {dim};"
                for var, dim in zip(g_vars, group_dims, strict=True)
            ]
            if perm[-1] == g_count - 1:
                # Innermost group is contiguous in both source and destination:
                # copy entire inner rows with std::copy_n (vectorized memcpy)
                # instead of scalar element-by-element loops.
                outer_count = g_count - 1
                inner_var = g_vars[-1]
                outer_vars = g_vars[:-1]
                out_coords = [f"c{axis}" for axis in range(outer_count)]
                src_outer_coords = [""] * outer_count
                src_outer_dims = [""] * outer_count
                for out_axis, src_axis in enumerate(perm[:-1]):
                    src_outer_coords[src_axis] = out_coords[out_axis]
                    src_outer_dims[src_axis] = outer_vars[out_axis]
                src_row = _flat_dims_coords_expr(src_outer_coords, src_outer_dims)
                lines.append(f"  if ({size}) {{")
                lines += g_decls
                lines += _emit_nested_loops(
                    outer_vars,
                    out_coords,
                    [
                        f"std::copy_n({names[src]} + ({src_row}) * {inner_var}, {inner_var}, {out_ptr} + flat * {inner_var});"
                    ],
                    base_indent="    ",
                    track_flat=True,
                    omp_parallel=True,
                    size_expr=size,
                )
                lines.append("  }")
            else:
                out_coords = [f"c{axis}" for axis in range(g_count)]
                src_coords = [""] * g_count
                src_dims = [""] * g_count
                for out_axis, src_axis in enumerate(perm):
                    src_coords[src_axis] = out_coords[out_axis]
                    src_dims[src_axis] = g_vars[out_axis]
                src_idx = _flat_dims_coords_expr(src_coords, src_dims)
                lines.append(f"  if ({size}) {{")
                lines += g_decls
                lines += _emit_nested_loops(
                    g_vars,
                    out_coords,
                    [f"{out_ptr}[flat] = {names[src]}[{src_idx}];"],
                    base_indent="    ",
                    track_flat=True,
                    omp_parallel=True,
                    size_expr=size,
                )
                lines.append("  }")
    elif op == "broadcast":
        src = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        rank = len(node.spec.indices)
        dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        if not axes:
            lines.append(
                f"  if ({size}) std::fill_n({out_ptr}, {size}, {names[src]}[0]);"
            )
        elif axes == tuple(range(len(axes))) and len(axes) < rank:
            outer_expr = _prod_expr(dims[: len(axes)], checked=True)
            inner_expr = _prod_expr(dims[len(axes) :], checked=True)
            lines += [
                f"  if ({size}) {{",
                f"    const std::size_t aot_outer = {outer_expr};",
                f"    const std::size_t aot_inner = {inner_expr};",
                "#ifdef _OPENMP",
                f"    const std::size_t aot_n = {size};",
                "#pragma omp parallel for schedule(static) if(aot_n >= 16384)",
                "#endif",
                "    for (std::size_t r = 0; r < aot_outer; ++r) {",
                f"      std::fill_n({out_ptr} + r * aot_inner, aot_inner, {names[src]}[r]);",
                "    }",
                "  }",
            ]
        elif axes == tuple(range(rank - len(axes), rank)) and len(axes) < rank:
            outer_expr = _prod_expr(dims[: rank - len(axes)], checked=True)
            inner_expr = _prod_expr(dims[rank - len(axes) :], checked=True)
            lines += [
                f"  if ({size}) {{",
                f"    const std::size_t aot_outer = {outer_expr};",
                f"    const std::size_t aot_inner = {inner_expr};",
                "#ifdef _OPENMP",
                f"    const std::size_t aot_n = {size};",
                "#pragma omp parallel for schedule(static) if(aot_n >= 16384)",
                "#endif",
                "    for (std::size_t r = 0; r < aot_outer; ++r) {",
                f"      std::copy_n({names[src]}, aot_inner, {out_ptr} + r * aot_inner);",
                "    }",
                "  }",
            ]
        else:
            coords = [f"c{axis}" for axis in range(rank)]
            src_idx = _flat_coords_expr([coords[a] for a in axes], src.spec, shape_spec)
            lines += _emit_nested_loops(
                dims,
                coords,
                [f"{out_ptr}[flat] = {names[src]}[{src_idx}];"],
                track_flat=True,
                omp_parallel=True,
                size_expr=size,
            )
    elif op == "reduce":
        src = node.inputs[0]
        reduced = set(node.attrs["axes"])
        src_rank = len(src.spec.indices)
        dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
        red_sorted = sorted(reduced)
        kept_axes = [ax for ax in range(src_rank) if ax not in reduced]
        if not kept_axes:
            src_size = _spec_size(src.spec, shape_spec, checked=True)
            lines += [
                "  {",
                f"    const std::size_t aot_src_n = {src_size};",
                "    double aot_acc = 0.0;",
                "#ifdef _OPENMP",
                "#pragma omp parallel for reduction(+:aot_acc) if(aot_src_n >= 16384)",
                "#endif",
                "    for (std::size_t i = 0; i < aot_src_n; ++i) {",
                f"      aot_acc += {names[src]}[i];",
                "    }",
                f"    {out_ptr}[0] = aot_acc;",
                '    if (!std::isfinite(aot_acc)) throw std::runtime_error("nonfinite AOT reduce");',
                "  }",
            ]
        elif red_sorted == list(range(len(kept_axes), src_rank)):
            outer_expr = _prod_expr([dims[ax] for ax in kept_axes], checked=True)
            inner_expr = _prod_expr([dims[ax] for ax in red_sorted], checked=True)
            src_size = _spec_size(src.spec, shape_spec, checked=True)
            lines += [
                f"  if ({size}) {{",
                f"    const std::size_t aot_outer = {outer_expr};",
                f"    const std::size_t aot_inner = {inner_expr};",
                "    int aot_err = 0;",
                "#ifdef _OPENMP",
                f"    const std::size_t aot_src_n = {src_size};",
                "#pragma omp parallel for reduction(|:aot_err) schedule(static) if(aot_src_n >= 16384)",
                "#endif",
                "    for (std::size_t r = 0; r < aot_outer; ++r) {",
                f"      const double* const aot_row = {names[src]} + r * aot_inner;",
                "      double aot_acc = 0.0;",
                "      for (std::size_t c = 0; c < aot_inner; ++c) aot_acc += aot_row[c];",
                f"      {out_ptr}[r] = aot_acc;",
                "      if (!std::isfinite(aot_acc)) aot_err = 1;",
                "    }",
                '    if (aot_err) throw std::runtime_error("nonfinite AOT reduce");',
                "  }",
            ]
        elif red_sorted == list(range(len(red_sorted))):
            outer_expr = _prod_expr([dims[ax] for ax in red_sorted], checked=True)
            inner_expr = _prod_expr([dims[ax] for ax in kept_axes], checked=True)
            src_size = _spec_size(src.spec, shape_spec, checked=True)
            lines += [
                f"  if ({size}) {{",
                f"    const std::size_t aot_outer = {outer_expr};",
                f"    const std::size_t aot_inner = {inner_expr};",
                f"    std::fill_n({out_ptr}, aot_inner, 0.0);",
                "    if (aot_outer) {",
                "      const std::size_t aot_tiles = (aot_inner + 255U) >> 8U;",
                "#ifdef _OPENMP",
                f"      const std::size_t aot_src_n = {src_size};",
                "#pragma omp parallel for schedule(static) if(aot_src_n >= 16384 && aot_tiles > 1)",
                "#endif",
                "      for (std::size_t t = 0; t < aot_tiles; ++t) {",
                "        const std::size_t c0 = t << 8U;",
                "        const std::size_t c1 = (c0 + 256U < aot_inner) ? (c0 + 256U) : aot_inner;",
                "        for (std::size_t r = 0; r < aot_outer; ++r) {",
                f"          const double* const aot_row = {names[src]} + r * aot_inner;",
                "          for (std::size_t c = c0; c < c1; ++c) {",
                f"            {out_ptr}[c] += aot_row[c];",
                "          }",
                "        }",
                "      }",
                "    }",
                "    for (std::size_t i = 0; i < aot_inner; ++i) {",
                f'      if (!std::isfinite({out_ptr}[i])) throw std::runtime_error("nonfinite AOT reduce");',
                "    }",
                "  }",
            ]
        else:
            src_coords = [f"c{axis}" for axis in range(src_rank)]
            kept = [c for ax, c in enumerate(src_coords) if ax not in reduced]
            dst_idx = _flat_coords_expr(kept, node.spec, shape_spec)
            lines.append(f"  std::fill_n({out_ptr}, {size}, 0.0);")
            lines += _emit_nested_loops(
                dims,
                src_coords,
                [f"{out_ptr}[{dst_idx}] += {names[src]}[flat];"],
                track_flat=True,
            )
            lines += [
                f"  for (std::size_t i = 0; i < {size}; ++i) {{",
                f'    if (!std::isfinite({out_ptr}[i])) throw std::runtime_error("nonfinite AOT reduce");',
                "  }",
            ]
    elif op == "slice":
        src = node.inputs[0]
        ranges = node.attrs["ranges"]
        rank = len(node.spec.indices)
        if shape_spec.offset_for_slice is None:
            raise ValueError("slice lowering requires shape_spec.offset_for_slice")
        offsets = [
            shape_spec.offset_for_slice(src.spec.indices[ax], start, stop)
            for ax, (start, stop) in enumerate(ranges)
        ]
        dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        src_dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
        suffix = 0
        for ax in reversed(range(rank)):
            if offsets[ax] == "0" and dims[ax] == src_dims[ax]:
                suffix += 1
            else:
                break
        if suffix == rank:
            lines.append(f"  if ({size}) std::copy_n({names[src]}, {size}, {out_ptr});")
        elif suffix > 0:
            outer_rank = rank - suffix
            slab_expr = _prod_expr(dims[outer_rank:], checked=True)
            vars_ = [f"c{axis}" for axis in range(outer_rank)]
            src_coords = [
                vars_[axis]
                if offsets[axis] == "0"
                else f"(({offsets[axis]}) + {vars_[axis]})"
                for axis in range(outer_rank)
            ]
            src_row = _flat_dims_coords_expr(src_coords, src_dims[:outer_rank])
            lines.append(f"  if ({size}) {{")
            lines.append(f"    const std::size_t aot_slab = {slab_expr};")
            lines += _emit_nested_loops(
                dims[:outer_rank],
                vars_,
                [
                    f"std::copy_n({names[src]} + ({src_row}) * aot_slab, aot_slab, {out_ptr} + flat * aot_slab);"
                ],
                base_indent="    ",
                track_flat=True,
                omp_parallel=True,
                size_expr=size,
            )
            lines.append("  }")
        else:
            vars_ = [f"c{axis}" for axis in range(rank)]
            src_coords = [
                vars_[axis]
                if offsets[axis] == "0"
                else f"(({offsets[axis]}) + {vars_[axis]})"
                for axis in range(rank)
            ]
            src_idx = _flat_coords_expr(src_coords, src.spec, shape_spec)
            lines += _emit_nested_loops(
                dims,
                vars_,
                [f"{out_ptr}[flat] = {names[src]}[{src_idx}];"],
                track_flat=True,
                omp_parallel=True,
                size_expr=size,
            )
    elif op == "scatter_add":
        src = node.inputs[0]
        axis = node.attrs["axis"]
        start = _contiguous_scatter_start(node)
        if start is None:
            raise ValueError(
                f"non-contiguous scatter_add positions {node.attrs['positions']!r} not supported in symbolic AOT"
            )
        offset_fn = shape_spec.offset_for_slice
        if start == 0:
            offset = "0"
        else:
            if offset_fn is None:
                raise ValueError(
                    "nonzero scatter_add offset requires shape_spec.offset_for_slice"
                )
            offset = offset_fn(
                node.spec.indices[axis], start, start + len(node.attrs["positions"])
            )
        rank = len(src.spec.indices)
        dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
        dst_dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        src_size = _spec_size(src.spec, shape_spec, checked=True)
        lines.append(f"  std::fill_n({out_ptr}, {size}, 0.0);")
        if axis + 1 < rank:
            outer_rank = axis + 1
            slab_expr = _prod_expr(dims[outer_rank:], checked=True)
            vars_ = [f"c{ax}" for ax in range(outer_rank)]
            dst_coords = [
                f"(({offset}) + {vars_[ax]})"
                if (ax == axis and offset != "0")
                else vars_[ax]
                for ax in range(outer_rank)
            ]
            dst_row = _flat_dims_coords_expr(dst_coords, dst_dims[:outer_rank])
            lines.append(f"  if ({src_size}) {{")
            lines.append(f"    const std::size_t aot_slab = {slab_expr};")
            lines += _emit_nested_loops(
                dims[:outer_rank],
                vars_,
                [
                    f"std::copy_n({names[src]} + flat * aot_slab, aot_slab, {out_ptr} + ({dst_row}) * aot_slab);"
                ],
                base_indent="    ",
                track_flat=True,
                omp_parallel=True,
                size_expr=src_size,
            )
            lines.append("  }")
        else:
            vars_ = [f"c{ax}" for ax in range(rank)]
            dst_coords = [
                f"(({offset}) + {vars_[ax]})"
                if (ax == axis and offset != "0")
                else vars_[ax]
                for ax in range(rank)
            ]
            dst_idx = _flat_coords_expr(dst_coords, node.spec, shape_spec)
            lines += _emit_nested_loops(
                dims,
                vars_,
                [f"{out_ptr}[{dst_idx}] += {names[src]}[flat];"],
                track_flat=True,
            )
    elif op == "indexed_gather":
        src = node.inputs[0]
        axis = node.attrs["axis"]
        start = _contiguous_scatter_start(node)
        if start is None:
            raise ValueError(
                f"non-contiguous indexed_gather positions {node.attrs['positions']!r} not supported in symbolic AOT"
            )
        offset_fn = shape_spec.offset_for_slice
        if start == 0:
            offset = "0"
        else:
            if offset_fn is None:
                raise ValueError(
                    "nonzero indexed_gather offset requires shape_spec.offset_for_slice"
                )
            offset = offset_fn(
                src.spec.indices[axis], start, start + len(node.attrs["positions"])
            )
        rank = len(node.spec.indices)
        dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        src_dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
        if axis + 1 < rank:
            outer_rank = axis + 1
            slab_expr = _prod_expr(dims[outer_rank:], checked=True)
            vars_ = [f"c{ax}" for ax in range(outer_rank)]
            src_coords = [
                f"(({offset}) + {vars_[ax]})"
                if (ax == axis and offset != "0")
                else vars_[ax]
                for ax in range(outer_rank)
            ]
            src_row = _flat_dims_coords_expr(src_coords, src_dims[:outer_rank])
            lines.append(f"  if ({size}) {{")
            lines.append(f"    const std::size_t aot_slab = {slab_expr};")
            lines += _emit_nested_loops(
                dims[:outer_rank],
                vars_,
                [
                    f"std::copy_n({names[src]} + ({src_row}) * aot_slab, aot_slab, {out_ptr} + flat * aot_slab);"
                ],
                base_indent="    ",
                track_flat=True,
                omp_parallel=True,
                size_expr=size,
            )
            lines.append("  }")
        else:
            vars_ = [f"c{ax}" for ax in range(rank)]
            src_coords = [
                f"(({offset}) + {vars_[ax]})"
                if (ax == axis and offset != "0")
                else vars_[ax]
                for ax in range(rank)
            ]
            src_idx = _flat_coords_expr(src_coords, src.spec, shape_spec)
            lines += _emit_nested_loops(
                dims,
                vars_,
                [f"{out_ptr}[flat] = {names[src]}[{src_idx}];"],
                track_flat=True,
                omp_parallel=True,
                size_expr=size,
            )
    elif op == "concat":
        axis = node.attrs["axis"]
        rank = len(node.spec.indices)
        lines.append("  {")
        lines.append("    std::size_t axis_offset = 0;")
        for src in node.inputs:
            src_axis_dim = shape_spec.dimension_for_index(src.spec.indices[axis])
            dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
            vars_ = [f"c{ax}" for ax in range(rank)]
            dst_coords = [
                f"(axis_offset + {vars_[ax]})" if ax == axis else vars_[ax]
                for ax in range(rank)
            ]
            dst_idx = _flat_coords_expr(dst_coords, node.spec, shape_spec)
            lines += _emit_nested_loops(
                dims,
                vars_,
                [f"{out_ptr}[{dst_idx}] = {names[src]}[flat];"],
                base_indent="    ",
                track_flat=True,
            )
            lines.append(f"    axis_offset = checked_add(axis_offset, {src_axis_dim});")
        lines.append("  }")
    elif op == "einsum":
        recipe = _packed_gemm_recipe(node, shape_spec)
        if recipe is not None:
            a, b = (
                (names[node.inputs[1]], names[node.inputs[0]])
                if recipe.swapped
                else (names[node.inputs[0]], names[node.inputs[1]])
            )
            alpha_hex = (
                gemm_override.alpha_hex
                if gemm_override is not None
                else recipe.alpha_hex
            )
            beta_arg = (
                f", {gemm_override.beta_hex}" if gemm_override is not None else ""
            )
            lines.append(
                f"  run_row_major_gemm(gemm, {'true' if recipe.a_trans else 'false'}, "
                f"{'true' if recipe.b_trans else 'false'}, {recipe.batch_expr}, "
                f"{recipe.m_expr}, {recipe.n_expr}, {recipe.k_expr}, "
                f"{alpha_hex}, {a}, {b}, {out_ptr}{beta_arg});"
            )
        else:
            labels = node.attrs["labels"]
            output = tuple(node.attrs["output"])
            dims_map = _label_dims(node, shape_spec)
            reduced = [lbl for lbl in sorted(dims_map) if lbl not in output]
            out_dims = [dims_map[lbl] for lbl in output]
            out_vars = [f"l{lbl}" for lbl in output]
            factors = []
            for src, src_labels in zip(node.inputs, labels, strict=True):
                idx = _flat_coords_expr(
                    [f"l{lbl}" for lbl in src_labels], src.spec, shape_spec
                )
                factors.append(f"{names[src]}[{idx}]")
            body: list[str] = ["double sum = 0.0;"]
            body += _emit_nested_loops(
                [dims_map[lbl] for lbl in reduced],
                [f"l{lbl}" for lbl in reduced],
                [f"sum += {' * '.join(factors)};"],
                base_indent="",
                track_flat=False,
            )
            body.append(
                f"{out_ptr}[flat] = {_fraction_hex(node.attrs['coefficient'])} * sum;"
            )
            lines += _emit_nested_loops(
                out_dims,
                out_vars,
                body,
                track_flat=True,
                omp_parallel=bool(out_dims),
                size_expr=size,
            )
            lines += [
                f"  for (std::size_t i = 0; i < {size}; ++i) {{",
                f'    if (!std::isfinite({out_ptr}[i])) throw std::runtime_error("nonfinite AOT einsum");',
                "  }",
            ]
    elif op == "runtime_segment_sum":
        src, off = node.inputs
        axis = node.attrs["axis"]
        src_dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
        dst_dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        outer_expr = _product_expr(src_dims[:axis])
        inner_expr = _product_expr(src_dims[axis + 1 :])
        src_axis_dim = src_dims[axis]
        num_seg = dst_dims[axis]
        lines += [
            "  {",
            f"    const std::size_t outer = {outer_expr};",
            f"    const std::size_t inner = {inner_expr};",
            f"    const std::size_t src_dim = {src_axis_dim};",
            f"    const std::size_t num_seg = {num_seg};",
            "    for (std::size_t g = 0; g < num_seg; ++g) {",
            f"      const std::int64_t seg_start = {names[off]}[g];",
            f"      const std::int64_t seg_stop = {names[off]}[g + 1];",
            '      if (seg_start < 0 || seg_stop < seg_start || static_cast<std::size_t>(seg_stop) > src_dim) throw std::invalid_argument("invalid AOT runtime_segment_sum offsets");',
            "    }",
            "    for (std::size_t o = 0; o < outer; ++o) {",
            "      for (std::size_t g = 0; g < num_seg; ++g) {",
            f"        const std::size_t seg_start = static_cast<std::size_t>({names[off]}[g]);",
            f"        const std::size_t seg_stop = static_cast<std::size_t>({names[off]}[g + 1]);",
            "        double* dst_row = " + out_ptr + " + (o * num_seg + g) * inner;",
            "        std::fill_n(dst_row, inner, 0.0);",
            "        for (std::size_t e = seg_start; e < seg_stop; ++e) {",
            f"          const double* src_row = {names[src]} + (o * src_dim + e) * inner;",
            "          for (std::size_t j = 0; j < inner; ++j) dst_row[j] += src_row[j];",
            "        }",
            "      }",
            "    }",
            "  }",
        ]
    elif op == "runtime_segment_broadcast":
        src, off = node.inputs
        axis = node.attrs["axis"]
        src_dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
        dst_dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        outer_expr = _product_expr(dst_dims[:axis])
        inner_expr = _product_expr(dst_dims[axis + 1 :])
        dst_axis_dim = dst_dims[axis]
        num_seg = src_dims[axis]
        lines += [
            "  {",
            f"    const std::size_t outer = {outer_expr};",
            f"    const std::size_t inner = {inner_expr};",
            f"    const std::size_t dst_dim = {dst_axis_dim};",
            f"    const std::size_t num_seg = {num_seg};",
            "    for (std::size_t g = 0; g < num_seg; ++g) {",
            f"      const std::int64_t seg_start = {names[off]}[g];",
            f"      const std::int64_t seg_stop = {names[off]}[g + 1];",
            '      if (seg_start < 0 || seg_stop < seg_start || static_cast<std::size_t>(seg_stop) > dst_dim) throw std::invalid_argument("invalid AOT runtime_segment_broadcast offsets");',
            "    }",
            f"    std::fill_n({out_ptr}, {size}, 0.0);",
            "    for (std::size_t o = 0; o < outer; ++o) {",
            "      for (std::size_t g = 0; g < num_seg; ++g) {",
            f"        const std::size_t seg_start = static_cast<std::size_t>({names[off]}[g]);",
            f"        const std::size_t seg_stop = static_cast<std::size_t>({names[off]}[g + 1]);",
            f"        const double* src_row = {names[src]} + (o * num_seg + g) * inner;",
            "        for (std::size_t e = seg_start; e < seg_stop; ++e) {",
            "          double* dst_row = " + out_ptr + " + (o * dst_dim + e) * inner;",
            "          std::copy_n(src_row, inner, dst_row);",
            "        }",
            "      }",
            "    }",
            "  }",
        ]
    elif op == "grouped_einsum":
        lhs, rhs, off = node.inputs
        labels = node.attrs["labels"]
        output = tuple(node.attrs["output"])
        dims = _grouped_label_dims(node, shape_spec)
        reduced = [lbl for lbl in sorted(dims) if lbl not in output]
        num_groups = shape_spec.dimension_for_index(node.spec.indices[0])
        elem_dim = shape_spec.dimension_for_index(lhs.spec.indices[0])
        grecipe = _grouped_gemm_recipe(node, shape_spec)
        if grecipe is not None:
            # Dispatch GEMM-shaped grouped contractions to HostGemmFn (BLAS/DGEMM)
            # with optional OpenMP group-level parallelism.
            lines += [
                "  {",
                f"    const std::size_t aot_groups = {num_groups};",
                f"    const std::size_t aot_elems = {elem_dim};",
                f"    const std::size_t aot_m = {grecipe.m_expr};",
                f"    const std::size_t aot_k = {grecipe.k_expr};",
                f"    const std::size_t aot_n = {grecipe.n_expr};",
                "    for (std::size_t g = 0; g < aot_groups; ++g) {",
                f"      const std::int64_t seg_start = {names[off]}[g];",
                f"      const std::int64_t seg_stop = {names[off]}[g + 1];",
                '      if (seg_start < 0 || seg_stop < seg_start || static_cast<std::size_t>(seg_stop) > aot_elems) throw std::invalid_argument("invalid AOT grouped_einsum offsets");',
                "    }",
                "    const std::size_t aot_mk = checked_product({aot_m, aot_k});",
                "    const std::size_t aot_kn = checked_product({aot_k, aot_n});",
                "    const std::size_t aot_mn = checked_product({aot_m, aot_n});",
                "    const HostGemmFn aot_gemm = gemm ? gemm : &default_row_major_gemm;",
                f"    const std::size_t aot_lda = {'aot_m' if grecipe.a_trans else 'aot_k'};",
                f"    const std::size_t aot_ldb = {'aot_k' if grecipe.b_trans else 'aot_n'};",
                "#ifdef _OPENMP",
                "#pragma omp parallel for schedule(dynamic) if(aot_groups >= 4)",
                "#endif",
                "    for (std::size_t g = 0; g < aot_groups; ++g) {",
                f"      const std::size_t seg_start = static_cast<std::size_t>({names[off]}[g]);",
                f"      const std::size_t seg_stop = static_cast<std::size_t>({names[off]}[g + 1]);",
                f"      double* const dst_g = {out_ptr} + g * aot_mn;",
                "      if (seg_start == seg_stop || aot_k == 0) {",
                "        std::fill_n(dst_g, aot_mn, 0.0);",
                "      } else if (aot_m && aot_n) {",
                "        for (std::size_t e = seg_start; e < seg_stop; ++e) {",
                f"          aot_gemm({'true' if grecipe.a_trans else 'false'}, {'true' if grecipe.b_trans else 'false'}, aot_m, aot_n, aot_k, {grecipe.alpha_hex},",
                f"                   {names[lhs]} + e * aot_mk, aot_lda, {names[rhs]} + e * aot_kn, aot_ldb,",
                "                   (e == seg_start) ? 0.0 : 1.0, dst_g, aot_n);",
                "        }",
                "      }",
                "    }",
                f"    for (std::size_t i = 0; i < {size}; ++i) {{",
                f'      if (!std::isfinite({out_ptr}[i])) throw std::runtime_error("nonfinite AOT grouped_einsum");',
                "    }",
                "  }",
            ]
        else:
            lhs_idx = _flat_coords_expr(
                ["e", *(f"l{lbl}" for lbl in labels[0])], lhs.spec, shape_spec
            )
            rhs_idx = _flat_coords_expr(
                ["e", *(f"l{lbl}" for lbl in labels[1])], rhs.spec, shape_spec
            )
            lines += [
                "  {",
                f"    const std::size_t num_groups = {num_groups};",
                f"    const std::size_t elem_dim = {elem_dim};",
                "    for (std::size_t g = 0; g < num_groups; ++g) {",
                f"      const std::int64_t seg_start = {names[off]}[g];",
                f"      const std::int64_t seg_stop = {names[off]}[g + 1];",
                '      if (seg_start < 0 || seg_stop < seg_start || static_cast<std::size_t>(seg_stop) > elem_dim) throw std::invalid_argument("invalid AOT grouped_einsum offsets");',
                "    }",
                "    std::size_t flat = 0;",
                "    for (std::size_t g = 0; g < num_groups; ++g) {",
                f"      const std::size_t seg_start = static_cast<std::size_t>({names[off]}[g]);",
                f"      const std::size_t seg_stop = static_cast<std::size_t>({names[off]}[g + 1]);",
            ]
            indent = "      "
            for lbl in output:
                lines.append(
                    f"{indent}for (std::size_t l{lbl} = 0; l{lbl} < ({dims[lbl]}); ++l{lbl}) {{"
                )
                indent += "  "
            lines.append(f"{indent}double sum = 0.0;")
            lines.append(
                f"{indent}for (std::size_t e = seg_start; e < seg_stop; ++e) {{"
            )
            indent += "  "
            for lbl in reduced:
                lines.append(
                    f"{indent}for (std::size_t l{lbl} = 0; l{lbl} < ({dims[lbl]}); ++l{lbl}) {{"
                )
                indent += "  "
            lines.append(
                f"{indent}sum += {names[lhs]}[{lhs_idx}] * {names[rhs]}[{rhs_idx}];"
            )
            for _ in reduced:
                indent = indent[:-2]
                lines.append(f"{indent}}}")
            indent = indent[:-2]
            lines.append(f"{indent}}}")
            lines.append(
                f"{indent}{out_ptr}[flat++] = {_fraction_hex(node.attrs['coefficient'])} * sum;"
            )
            for _ in output:
                indent = indent[:-2]
                lines.append(f"{indent}}}")
            lines += ["    }", "  }"]
    else:
        raise ValueError(f"unsupported TensorIR op for runtime-shape AOT CPU: {op!r}")
    return lines



def _emit_cpu_program_body(
    program: Program,
    plan: _PreparedProgramPlan,
    out_struct: str,
    all_outputs: tuple[str, ...],
    shape_spec: RuntimeShapeSpec,
    *,
    indent: str = "",
) -> list[str]:
    nodes, fusion, arena = plan.nodes, plan.fusion, plan.arena
    absorbed = frozenset() if fusion is None else fusion.absorbed
    groups = {} if fusion is None else fusion.groups
    view_aliases = plan.view_aliases
    gemm_overrides = plan.gemm_overrides
    residual_adds = plan.residual_adds
    lines: list[str] = []
    inputs = _ordered_inputs(program)
    input_nodes = {n.attrs["name"]: n for n in program.live_nodes if n.op == "input"}
    for name in inputs:
        sz = _spec_size(input_nodes[name].spec, shape_spec, checked=True)
        lines.append(
            f'{indent}  if ({sz} && !inputs.{name}) throw std::invalid_argument("null AOT input {name}");'
        )
    if arena.slots:
        lines.append(f"{indent}  std::size_t arena_cursor = 0;")
    for slot, size_expr in enumerate(arena.sizes):
        lines += [
            f"{indent}  double* const s{slot} = arena + arena_cursor;",
            f"{indent}  arena_cursor = checked_add(arena_cursor, {size_expr});",
        ]
    names: dict[Node, str] = {}
    for idx, node in enumerate(nodes):
        if node.op == "input":
            names[node] = f"inputs.{node.attrs['name']}"
        elif node in absorbed:
            continue
        elif node in view_aliases:
            if node.op == "reshape":
                src = node.inputs[0]
                src_size = _spec_size(src.spec, shape_spec, checked=True)
                size = _spec_size(node.spec, shape_spec, checked=True)
                lines.append(
                    f'{indent}  if ({src_size} != {size}) throw std::invalid_argument("AOT reshape size mismatch");'
                )
            names[node] = names[view_aliases[node]]
        else:
            slot = arena.node_slots[idx]
            out_ptr = f"s{slot}"
            names[node] = out_ptr
            stmts = (
                _emit_cpu_fused_group(
                    groups[node],
                    out_ptr,
                    names,
                    shape_spec,
                    residual_add=residual_adds.get(node),
                )
                if node in groups
                else _emit_cpu_node(
                    node,
                    out_ptr,
                    names,
                    shape_spec,
                    gemm_override=gemm_overrides.get(node),
                    residual_add=residual_adds.get(node),
                )
            )
            for stmt in stmts:
                lines.append(indent + stmt)
    ret_fields = ", ".join(
        names[program.outputs[name]] if name in program.outputs else "nullptr"
        for name in all_outputs
    )
    lines.append(f"{indent}  return {out_struct}{{{ret_fields}}};")
    return lines



def _emit_cpu_bundle_declarations(
    fn_list: tuple[RuntimeAotFunction, ...],
    shape_spec: RuntimeShapeSpec,
    *,
    namespace: str,
    banner: str,
    inline_bodies: bool,
    fuse_elementwise: bool = True,
    cross_size_reuse: bool = True,
) -> tuple[
    list[str],
    list[
        tuple[
            RuntimeAotFunction,
            str,
            str,
            tuple[str, ...],
            _PreparedProgramPlan,
            dict[str, _PreparedProgramPlan],
        ]
    ],
]:
    """Emit shared CPU AOT header declarations and precompute per-function arena plans."""
    header_lines = [
        f"// {banner}",
        "#pragma once",
        "#include <algorithm>",
    ]
    if inline_bodies:
        header_lines.append("#include <cmath>")
    header_lines += [
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <initializer_list>",
        "#include <limits>",
        "#include <stdexcept>",
        *_common_preamble(
            namespace,
            include_scaled_bilinear=inline_bodies
            and any(
                node.op == "scaled_bilinear"
                for fn in fn_list
                for prog in fn.all_programs()
                for node in _execution_nodes(prog)
            ),
        ),
    ]
    if inline_bodies:
        header_lines += _emit_cpu_gemm_helper()
    else:
        header_lines += _emit_cpu_gemm_helper()[:4]

    emitted_structs: set[str] = set()
    prepared: list[
        tuple[
            RuntimeAotFunction,
            str,
            str,
            tuple[str, ...],
            _PreparedProgramPlan,
            dict[str, _PreparedProgramPlan],
        ]
    ] = []
    for fn in fn_list:
        in_struct = fn.inputs_struct or f"{fn.name}_Inputs"
        out_struct = fn.outputs_struct or f"{fn.name}_Outputs"
        outputs = tuple(fn.program.outputs)
        if in_struct not in emitted_structs:
            emitted_structs.add(in_struct)
            header_lines += [
                f"struct {in_struct} {{",
                *_input_field_decls(fn.program),
                "};",
            ]
        if out_struct not in emitted_structs:
            emitted_structs.add(out_struct)
            header_lines += [
                f"struct {out_struct} {{",
                *(f"  const double* {name}{{}};" for name in outputs),
                "};",
            ]
        main_plan = _plan_runtime_program(
            fn.program,
            shape_spec,
            fuse_elementwise=fuse_elementwise,
            cross_size_reuse=cross_size_reuse,
        )
        arena = main_plan.arena
        spec_plans: dict[str, _PreparedProgramPlan] = {}
        spec_arenas: dict[str, SymbolicArenaPlan] = {}
        for spec in fn.specializations:
            s_plan = _plan_runtime_program(
                spec.program,
                shape_spec,
                fuse_elementwise=fuse_elementwise,
                cross_size_reuse=cross_size_reuse,
            )
            spec_plans[spec.suffix] = s_plan
            spec_arenas[spec.suffix] = s_plan.arena
        header_lines.append(
            f'inline constexpr char k_{fn.name}_equation_hash[] = "{fn.program.logical_hash}";'
        )
        header_lines.append(
            f'inline constexpr char k_{fn.name}_arena_identity[] = "{arena.identity}";'
        )
        for spec in fn.specializations:
            s_arena = spec_arenas[spec.suffix]
            header_lines.append(
                f'inline constexpr char k_{fn.name}_{spec.suffix}_equation_hash[] = "{spec.program.logical_hash}";'
            )
            header_lines.append(
                f'inline constexpr char k_{fn.name}_{spec.suffix}_arena_identity[] = "{s_arena.identity}";'
            )
        header_lines += _emit_work_query(fn, shape_spec)
        header_lines += _emit_arena_query(fn, arena, spec_arenas, shape_spec)
        if not inline_bodies:
            header_lines += [
                f"{out_struct} run_{fn.name}_cpu({shape_spec.dim_params()},",
                f"    const {in_struct}& inputs, double* arena, std::size_t arena_elements,",
                "    HostGemmFn gemm = nullptr);",
            ]
        prepared.append((fn, in_struct, out_struct, outputs, main_plan, spec_plans))
    return header_lines, prepared



def _emit_cpu_function_definition(
    fn: RuntimeAotFunction,
    in_struct: str,
    out_struct: str,
    outputs: tuple[str, ...],
    main_plan: _PreparedProgramPlan,
    spec_plans: dict[str, _PreparedProgramPlan],
    shape_spec: RuntimeShapeSpec,
    *,
    inline_qual: bool,
) -> list[str]:
    prefix = "inline " if inline_qual else ""
    default_gemm = " = nullptr" if inline_qual else ""
    lines = [
        f"{prefix}{out_struct} run_{fn.name}_cpu({shape_spec.dim_params()},",
        f"    const {in_struct}& inputs, double* arena, std::size_t arena_elements,",
        f"    HostGemmFn gemm{default_gemm}) {{",
        "  (void)gemm;",
        *shape_spec.runtime_check_stmts(),
        *fn.runtime_check_stmts(),
        *shape_spec.derived_decls(),
        f"  const std::size_t required = {fn.name}_arena_elements({', '.join(shape_spec.dimensions)});",
        '  if (required && !arena) throw std::invalid_argument("null AOT arena");',
        '  if (arena_elements < required) throw std::length_error("AOT arena too small");',
    ]
    for spec in fn.specializations:
        s_plan = spec_plans[spec.suffix]
        lines.append(f"  if ({spec.condition}) {{")
        lines += _emit_cpu_program_body(
            spec.program,
            s_plan,
            out_struct,
            outputs,
            shape_spec,
            indent="  ",
        )
        lines.append("  }")
    lines += _emit_cpu_program_body(
        fn.program, main_plan, out_struct, outputs, shape_spec
    )
    lines.append("}")
    return lines



def emit_runtime_aot_cpu_split(
    functions: Iterable[RuntimeAotFunction],
    shape_spec: RuntimeShapeSpec,
    *,
    namespace: str,
    header_include: str,
    shard_count: int,
    banner: str = "Generated by generative_compiler.tensor.runtime_aot; do not edit.",
    fuse_elementwise: bool = True,
    cross_size_reuse: bool = True,
) -> tuple[str, tuple[str, ...]]:
    """Emit a compact declaration header plus ``shard_count`` parallel CPU ``.cpp`` TUs."""
    fn_list = tuple(functions)
    if not fn_list:
        raise ValueError("at least one RuntimeAotFunction is required")
    _validate_aot_bundle(fn_list, shape_spec)
    header_lines, prepared = _emit_cpu_bundle_declarations(
        fn_list,
        shape_spec,
        namespace=namespace,
        banner=banner,
        inline_bodies=False,
        fuse_elementwise=fuse_elementwise,
        cross_size_reuse=cross_size_reuse,
    )
    header_lines.append(f"}}  // namespace {namespace}")
    prepared_by_name = {entry[0].name: entry for entry in prepared}
    shards: list[str] = []
    for shard_idx, shard_fns in enumerate(_partition_functions(fn_list, shard_count)):
        shard_has_scaled = any(
            node.op == "scaled_bilinear"
            for fn in shard_fns
            for prog in fn.all_programs()
            for node in _execution_nodes(prog)
        )
        src_lines = [
            f"// {banner} (CPU shard {shard_idx + 1}/{shard_count})",
            "#include <algorithm>",
            "#include <cmath>",
            f'#include "{header_include}"',
            f"namespace {namespace} {{",
            "namespace {",
        ]
        if shard_has_scaled:
            src_lines.append(_scaled_bilinear_cpu_helper())
        src_lines += _emit_cpu_gemm_helper()[4:]
        src_lines.append("}  // namespace")
        for fn in shard_fns:
            _, in_struct, out_struct, outputs, main_plan, spec_plans = prepared_by_name[
                fn.name
            ]
            src_lines += _emit_cpu_function_definition(
                fn,
                in_struct,
                out_struct,
                outputs,
                main_plan,
                spec_plans,
                shape_spec,
                inline_qual=False,
            )
        src_lines.append(f"}}  // namespace {namespace}")
        shards.append("\n".join(src_lines) + "\n")
    return "\n".join(header_lines) + "\n", tuple(shards)



def emit_runtime_aot_cpu(
    functions: Iterable[RuntimeAotFunction],
    shape_spec: RuntimeShapeSpec,
    *,
    namespace: str,
    banner: str = "Generated by generative_compiler.tensor.runtime_aot; do not edit.",
    fuse_elementwise: bool = True,
    cross_size_reuse: bool = True,
) -> str:
    """Emit a self-contained dynamic-dimension FP64 C++ header with host BLAS GEMM."""
    fn_list = tuple(functions)
    if not fn_list:
        raise ValueError("at least one RuntimeAotFunction is required")
    _validate_aot_bundle(fn_list, shape_spec)
    has_scaled = any(
        node.op == "scaled_bilinear"
        for fn in fn_list
        for prog in fn.all_programs()
        for node in _execution_nodes(prog)
    )
    lines = [
        f"// {banner}",
        "#pragma once",
        "#include <algorithm>",
        "#include <cmath>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <initializer_list>",
        "#include <limits>",
        "#include <stdexcept>",
        *_common_preamble(namespace, include_scaled_bilinear=has_scaled),
        *_emit_cpu_gemm_helper(),
    ]
    emitted_structs: set[str] = set()
    for fn in fn_list:
        in_struct = fn.inputs_struct or f"{fn.name}_Inputs"
        out_struct = fn.outputs_struct or f"{fn.name}_Outputs"
        outputs = tuple(fn.program.outputs)
        if in_struct not in emitted_structs:
            emitted_structs.add(in_struct)
            lines += [
                f"struct {in_struct} {{",
                *_input_field_decls(fn.program),
                "};",
            ]
        if out_struct not in emitted_structs:
            emitted_structs.add(out_struct)
            lines += [
                f"struct {out_struct} {{",
                *(f"  const double* {name}{{}};" for name in outputs),
                "};",
            ]
        main_plan = _plan_runtime_program(
            fn.program,
            shape_spec,
            fuse_elementwise=fuse_elementwise,
            cross_size_reuse=cross_size_reuse,
        )
        arena = main_plan.arena
        spec_plans: dict[str, _PreparedProgramPlan] = {}
        spec_arenas: dict[str, SymbolicArenaPlan] = {}
        for spec in fn.specializations:
            s_plan = _plan_runtime_program(
                spec.program,
                shape_spec,
                fuse_elementwise=fuse_elementwise,
                cross_size_reuse=cross_size_reuse,
            )
            spec_plans[spec.suffix] = s_plan
            spec_arenas[spec.suffix] = s_plan.arena
        lines.append(
            f'inline constexpr char k_{fn.name}_equation_hash[] = "{fn.program.logical_hash}";'
        )
        lines.append(
            f'inline constexpr char k_{fn.name}_arena_identity[] = "{arena.identity}";'
        )
        for spec in fn.specializations:
            s_arena = spec_arenas[spec.suffix]
            lines.append(
                f'inline constexpr char k_{fn.name}_{spec.suffix}_equation_hash[] = "{spec.program.logical_hash}";'
            )
            lines.append(
                f'inline constexpr char k_{fn.name}_{spec.suffix}_arena_identity[] = "{s_arena.identity}";'
            )
        lines += _emit_work_query(fn, shape_spec)
        lines += _emit_arena_query(fn, arena, spec_arenas, shape_spec)
        lines += _emit_cpu_function_definition(
            fn,
            in_struct,
            out_struct,
            outputs,
            main_plan,
            spec_plans,
            shape_spec,
            inline_qual=True,
        )
    lines.append(f"}}  // namespace {namespace}")
    return "\n".join(lines) + "\n"

