"""Runtime-shape AOT CUDA/cuBLAS code generator for TensorIR.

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
from .scaled_arithmetic import emit_scaled_bilinear

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence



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
    _plan_runtime_program,
    _PreparedProgramPlan,
    _prod_expr,
    _product_expr,
    _ResidualAddPlan,
    _spec_size,
    _validate_aot_bundle,
)


def _emit_cuda_fused_group(
    group: FusedElementwiseGroup,
    node_idx: int,
    fn_name: str,
    out_ptr: str,
    names: dict[Node, str],
    shape_spec: RuntimeShapeSpec,
    kernels: list[str],
    *,
    residual_add: _ResidualAddPlan | None = None,
) -> list[str]:
    """Emit one fused CUDA kernel computing ``group`` in registers."""
    is_reduce = group.is_full_reduce
    iter_spec = group.root.inputs[0].spec if is_reduce else group.root.spec
    elem_members = group.members[:-1] if is_reduce else group.members
    iter_size = _spec_size(iter_spec, shape_spec, checked=True)
    need_dims = group.has_indexed_view
    needed_axes: set[int] = {
        ax for m in elem_members if m.op == "broadcast" for ax in m.attrs["axes"]
    }
    for m in elem_members:
        if m.op == "transpose":
            needed_axes.update(range(len(m.attrs["axes"])))

    kname = f"{fn_name}_kf{node_idx}"
    if residual_add is not None:
        # Exclude direct GEMM inputs already accumulated in-place into `out`
        # unless another absorbed member inside the group also reads them.
        keep_root_srcs = {src for src, _ in residual_add.terms}
        other_member_srcs = {
            src for m in elem_members if m is not group.root for src in m.inputs
        }
        active_externals = tuple(
            ext
            for ext in group.external_inputs
            if ext in keep_root_srcs or ext in other_member_srcs
        )
    else:
        active_externals = group.external_inputs
    ext_index = {ext: idx for idx, ext in enumerate(active_externals)}
    in_params = ", ".join(
        f"const double* a{idx}" for idx in range(len(active_externals))
    )
    in_args = ", ".join(names[ext] for ext in active_externals)
    sig_inputs = (in_params + ", ") if in_params else ""
    call_inputs = (in_args + ", ") if in_args else ""
    sig_dims = f", {shape_spec.all_dim_params()}" if need_dims else ""
    call_dims = f", {shape_spec.all_dim_args()}" if need_dims else ""

    if is_reduce:
        kbody = [
            f"static __global__ void {kname}({sig_inputs}double* out, std::size_t aot_n{sig_dims}) {{",
            "  double aot_sum = 0.0;",
            "  bool aot_thread_valid = true;",
            "  const std::size_t aot_tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  const std::size_t aot_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
            "  for (std::size_t aot_flat = aot_tid; aot_flat < aot_n; aot_flat += aot_stride) {",
            "    bool aot_valid = true;",
        ]
        indent = "    "
    else:
        kbody = [
            f"static __global__ void {kname}({sig_inputs}double* out, std::size_t aot_n{sig_dims}) {{",
            "  const std::size_t aot_flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (aot_flat >= aot_n) return;",
            "  bool aot_valid = true;",
        ]
        indent = "  "

    kbody += _broadcast_coord_decode_lines(
        iter_spec, needed_axes, shape_spec, flat_var="aot_flat", indent=indent
    )
    local_var: dict[Node, str] = {}

    def _ref(src: Node) -> str:
        if src in local_var:
            return local_var[src]
        return f"a{ext_index[src]}[aot_flat]"

    for k, member in enumerate(elem_members):
        v = f"aot_v{k}"
        local_var[member] = v
        mop = member.op
        if mop == "constant":
            _, val = _classify_constant(member)
            kbody.append(f"{indent}const double {v} = {float(val).hex()};")
        elif mop == "broadcast":
            b_src = member.inputs[0]
            axes = tuple(member.attrs["axes"])
            if b_src in local_var:
                kbody.append(f"{indent}const double {v} = {local_var[b_src]};")
            elif not axes:
                kbody.append(f"{indent}const double {v} = a{ext_index[b_src]}[0];")
            else:
                src_idx = _flat_coords_expr(
                    [f"aot_c{a}" for a in axes], b_src.spec, shape_spec
                )
                kbody.append(
                    f"{indent}const double {v} = a{ext_index[b_src]}[{src_idx}];"
                )
        elif mop == "transpose":
            t_src = member.inputs[0]
            axes = tuple(member.attrs["axes"])
            src_coords = [""] * len(axes)
            for out_ax, src_ax in enumerate(axes):
                src_coords[src_ax] = f"aot_c{out_ax}"
            src_idx = _flat_coords_expr(src_coords, t_src.spec, shape_spec)
            kbody.append(f"{indent}const double {v} = a{ext_index[t_src]}[{src_idx}];")
        elif mop == "stop_gradient":
            kbody.append(f"{indent}const double {v} = {_ref(member.inputs[0])};")
        elif mop == "add":
            if member is group.root and residual_add is not None:
                terms = [
                    "out[aot_flat]",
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
            kbody.append(f"{indent}const double {v} = {' + '.join(terms)};")
        elif mop == "multiply":
            kbody.append(
                f"{indent}const double {v} = {_ref(member.inputs[0])} * {_ref(member.inputs[1])};"
            )
        elif mop == "divide":
            a, b = _ref(member.inputs[0]), _ref(member.inputs[1])
            kbody.append(f"{indent}const double aot_d{k} = {b};")
            kbody.append(f"{indent}if (aot_d{k} == 0.0) aot_valid = false;")
            kbody.append(
                f"{indent}const double {v} = (aot_d{k} == 0.0) ? NAN : ({a} / aot_d{k});"
            )
        elif mop == "power":
            a = _ref(member.inputs[0])
            setup, expr = _lower_aot_power(
                f"aot_b{k}", member.attrs["exponent"], cuda=True, prefix=f"aot_pw{k}"
            )
            kbody.append(f"{indent}const double aot_b{k} = {a};")
            kbody.append(
                f"{indent}const bool aot_ok_p{k} = (aot_b{k} > 0.0 && isfinite(aot_b{k}));"
            )
            kbody.append(f"{indent}if (!aot_ok_p{k}) aot_valid = false;")
            kbody.append(f"{indent}double {v} = NAN;")
            kbody.append(f"{indent}if (aot_ok_p{k}) {{")
            for stmt in setup:
                kbody.append(f"{indent}  {stmt}")
            kbody.append(f"{indent}  {v} = {expr};")
            kbody.append(f"{indent}}}")
        elif mop == "sqrt":
            a = _ref(member.inputs[0])
            kbody.append(f"{indent}const double aot_x{k} = {a};")
            kbody.append(f"{indent}const bool aot_ok_s{k} = (aot_x{k} >= 0.0);")
            kbody.append(f"{indent}if (!aot_ok_s{k}) aot_valid = false;")
            kbody.append(
                f"{indent}const double {v} = aot_ok_s{k} ? sqrt(aot_x{k}) : NAN;"
            )
        elif mop == "log":
            a = _ref(member.inputs[0])
            kbody.append(f"{indent}const double aot_x{k} = {a};")
            kbody.append(f"{indent}const bool aot_ok_l{k} = (aot_x{k} > 0.0);")
            kbody.append(f"{indent}if (!aot_ok_l{k}) aot_valid = false;")
            kbody.append(
                f"{indent}const double {v} = aot_ok_l{k} ? log(aot_x{k}) : NAN;"
            )
        elif mop == "exp":
            a = _ref(member.inputs[0])
            kbody.append(f"{indent}const double aot_x{k} = {a};")
            kbody.append(f"{indent}const bool aot_ok_e{k} = isfinite(aot_x{k});")
            kbody.append(f"{indent}if (!aot_ok_e{k}) aot_valid = false;")
            kbody.append(
                f"{indent}const double {v} = aot_ok_e{k} ? exp(aot_x{k}) : NAN;"
            )
        elif mop == "scaled_bilinear":
            args = ", ".join(_ref(src) for src in member.inputs)
            kbody.append(f"{indent}double {v} = 0.0;")
            kbody.append(
                f"{indent}if (!generated_scaled_bilinear_device({args}, {v})) {{ aot_valid = false; {v} = NAN; }}"
            )
        else:
            raise ValueError(f"unsupported fused CUDA elementwise op: {mop!r}")
        if mop not in ("constant", "broadcast"):
            kbody.append(f"{indent}if (!isfinite({v})) aot_valid = false;")

    if is_reduce:
        src_var = local_var[group.root.inputs[0]]
        kbody += [
            f"{indent}if (!aot_valid) aot_thread_valid = false;",
            f"{indent}aot_sum += aot_valid ? {src_var} : NAN;",
            "  }",
            "  if (!aot_thread_valid) aot_sum = NAN;",
            "  const double block_sum = block_reduce_sum_256(aot_sum);",
            "  if (threadIdx.x == 0U) atomicAdd(out, block_sum);",
            "}",
        ]
        kernels.append("\n".join(kbody))
        return [
            f'  check_cuda_call(cudaMemsetAsync({out_ptr}, 0, sizeof(double), stream), "AOT CUDA fused reduce zero");',
            f'  if ({iter_size}) {{ {kname}<<<cuda_reduce_grid({iter_size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {iter_size}{call_dims}); check_cuda_call(cudaGetLastError(), "AOT CUDA fused reduce"); }}',
        ]

    kbody.append(f"  out[aot_flat] = aot_valid ? {local_var[group.root]} : NAN;")
    kbody.append("}")
    kernels.append("\n".join(kbody))
    return [
        f'  if ({iter_size}) {{ {kname}<<<cuda_grid({iter_size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {iter_size}{call_dims}); check_cuda_call(cudaGetLastError(), "AOT CUDA fused"); }}'
    ]



def _emit_cuda_helpers(*, include_scaled_bilinear: bool) -> list[str]:
    lines = [
        "inline int cuda_checked_int(std::size_t v) {",
        '  if (v > static_cast<std::size_t>(std::numeric_limits<int>::max())) throw std::length_error("cuBLAS dimension exceeds int");',
        "  return static_cast<int>(v);",
        "}",
        "inline unsigned cuda_grid(std::size_t n) {",
        "  return n ? static_cast<unsigned>((n + 255U) / 256U) : 0U;",
        "}",
        "inline unsigned cuda_reduce_grid(std::size_t n) {",
        "  if (!n) return 0U;",
        "  const std::size_t blocks = (n + 1023U) / 1024U;",
        "  return static_cast<unsigned>(blocks > 512U ? 512U : blocks);",
        "}",
        "__device__ __forceinline__ double block_reduce_sum_256(double val) {",
        "  for (int offset = 16; offset > 0; offset >>= 1) {",
        "    val += __shfl_down_sync(0xffffffffU, val, offset);",
        "  }",
        "  __shared__ double warp_sums[8];",
        "  const unsigned lane = threadIdx.x & 31U;",
        "  const unsigned warp = threadIdx.x >> 5U;",
        "  if (lane == 0U) warp_sums[warp] = val;",
        "  __syncthreads();",
        "  val = (threadIdx.x < 8U) ? warp_sums[lane] : 0.0;",
        "  if (warp == 0U) {",
        "    for (int offset = 4; offset > 0; offset >>= 1) {",
        "      val += __shfl_down_sync(0xffffffffU, val, offset);",
        "    }",
        "  }",
        "  return val;",
        "}",
        "static __global__ void reduce_sum_all_kernel(const double* a0, double* out, std::size_t aot_n) {",
        "  double sum = 0.0;",
        "  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
        "  for (std::size_t i = tid; i < aot_n; i += stride) sum += a0[i];",
        "  const double block_sum = block_reduce_sum_256(sum);",
        "  if (threadIdx.x == 0U) atomicAdd(out, block_sum);",
        "}",
        "static __global__ void fill_value_kernel(double* out, std::size_t n, double val) {",
        "  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i < n) out[i] = val;",
        "}",
        "static __global__ void identity_matrix_kernel(double* out, std::size_t n) {",
        "  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (idx < n * n) out[idx] = (idx / n == idx % n) ? 1.0 : 0.0;",
        "}",
        "static __global__ void audit_finite_kernel(const double* data, std::size_t n, int* flag) {",
        "  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i < n && !isfinite(data[i])) atomicExch(flag, 1);",
        "}",
        "static __global__ void fill_from_scalar_kernel(const double* __restrict__ src, double* __restrict__ dst, std::size_t n) {",
        "  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i < n) dst[i] = src[0];",
        "}",
        "static __global__ void broadcast_leading_kernel(const double* __restrict__ src, double* __restrict__ dst, std::size_t n, std::size_t repeat_inner) {",
        "  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i < n) dst[i] = src[i / repeat_inner];",
        "}",
        "static __global__ void broadcast_trailing_kernel(const double* __restrict__ src, double* __restrict__ dst, std::size_t n, std::size_t inner) {",
        "  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i < n) dst[i] = src[i % inner];",
        "}",
        "// Coalesced 32x32 padded shared-memory batched transpose: (batch, rows, cols) -> (batch, cols, rows).",
        "static __global__ void transpose_32x32_batched_kernel(",
        "    const double* __restrict__ src, double* __restrict__ dst,",
        "    std::size_t batch, std::size_t rows, std::size_t cols) {",
        "  __shared__ double tile[32][33];",
        "  const std::size_t tiles_r = (rows + 31U) >> 5U;",
        "  const std::size_t tiles_c = (cols + 31U) >> 5U;",
        "  const std::size_t tiles_rc = tiles_r * tiles_c;",
        "  const std::size_t total_tiles = batch * tiles_rc;",
        "  const std::size_t rc = rows * cols;",
        "  const unsigned tx = threadIdx.x;",
        "  const unsigned ty = threadIdx.y;",
        "  for (std::size_t t = blockIdx.x; t < total_tiles; t += gridDim.x) {",
        "    std::size_t b, tr, tc;",
        "    if (total_tiles <= 0xffff0000U) {",
        "      const unsigned t32 = static_cast<unsigned>(t);",
        "      const unsigned trc32 = static_cast<unsigned>(tiles_rc);",
        "      const unsigned tc32 = static_cast<unsigned>(tiles_c);",
        "      const unsigned b32 = t32 / trc32;",
        "      const unsigned rem32 = t32 - b32 * trc32;",
        "      const unsigned r32 = rem32 / tc32;",
        "      b = b32; tr = r32; tc = rem32 - r32 * tc32;",
        "    } else {",
        "      b = t / tiles_rc;",
        "      const std::size_t rem = t - b * tiles_rc;",
        "      tr = rem / tiles_c;",
        "      tc = rem - tr * tiles_c;",
        "    }",
        "    const std::size_t base = b * rc;",
        "    const std::size_t in_col = (tc << 5U) + tx;",
        "    const std::size_t in_row0 = (tr << 5U) + ty;",
        "    if (in_col < cols) {",
        "      #pragma unroll",
        "      for (unsigned k = 0U; k < 32U; k += 8U) {",
        "        const std::size_t r = in_row0 + k;",
        "        if (r < rows) tile[ty + k][tx] = src[base + r * cols + in_col];",
        "      }",
        "    }",
        "    __syncthreads();",
        "    const std::size_t out_col = (tr << 5U) + tx;",
        "    const std::size_t out_row0 = (tc << 5U) + ty;",
        "    if (out_col < rows) {",
        "      #pragma unroll",
        "      for (unsigned k = 0U; k < 32U; k += 8U) {",
        "        const std::size_t c = out_row0 + k;",
        "        if (c < cols) dst[base + c * rows + out_col] = tile[tx][ty + k];",
        "      }",
        "    }",
        "    __syncthreads();",
        "  }",
        "}",
        "// Warp-per-row coalesced reduction over trailing contiguous axes: (outer, inner) -> (outer).",
        "static __global__ void reduce_trailing_sum_kernel(",
        "    const double* __restrict__ src, double* __restrict__ dst,",
        "    std::size_t outer, std::size_t inner) {",
        "  const unsigned lane = threadIdx.x & 31U;",
        "  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;",
        "  const std::size_t total_warps = (static_cast<std::size_t>(gridDim.x) * blockDim.x) >> 5U;",
        "  for (std::size_t row = warp_id; row < outer; row += total_warps) {",
        "    const double* __restrict__ row_ptr = src + row * inner;",
        "    double sum = 0.0;",
        "    for (std::size_t c = lane; c < inner; c += 32U) sum += row_ptr[c];",
        "    #pragma unroll",
        "    for (int offset = 16; offset > 0; offset >>= 1) {",
        "      sum += __shfl_down_sync(0xffffffffU, sum, offset);",
        "    }",
        "    if (lane == 0U) dst[row] = sum;",
        "  }",
        "}",
        "// Block-per-row coalesced reduction over large trailing axes: (outer, inner) -> (outer).",
        "static __global__ void reduce_trailing_block_sum_kernel(",
        "    const double* __restrict__ src, double* __restrict__ dst,",
        "    std::size_t outer, std::size_t inner) {",
        "  for (std::size_t row = blockIdx.x; row < outer; row += gridDim.x) {",
        "    const double* __restrict__ row_ptr = src + row * inner;",
        "    double sum = 0.0;",
        "    for (std::size_t c = threadIdx.x; c < inner; c += 256U) sum += row_ptr[c];",
        "    const double block_sum = block_reduce_sum_256(sum);",
        "    if (threadIdx.x == 0U) dst[row] = block_sum;",
        "    // Synchronize before the next grid-stride iteration reuses block_reduce_sum_256's shared warp_sums.",
        "    __syncthreads();",
        "  }",
        "}",
        "// Coalesced reduction over leading contiguous axes: (outer, inner) -> (inner).",
        "static __global__ void reduce_leading_sum_kernel(",
        "    const double* __restrict__ src, double* __restrict__ dst,",
        "    std::size_t outer, std::size_t inner) {",
        "  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
        "  for (std::size_t col = tid; col < inner; col += stride) {",
        "    double sum = 0.0;",
        "    for (std::size_t r = 0; r < outer; ++r) sum += src[r * inner + col];",
        "    dst[col] = sum;",
        "  }",
        "}",
        "// 2D split-K coalesced reduction over large leading axes when inner is narrow.",
        "static __global__ void reduce_leading_split_sum_kernel(",
        "    const double* __restrict__ src, double* __restrict__ dst,",
        "    std::size_t outer, std::size_t inner) {",
        "  const std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (col >= inner) return;",
        "  const std::size_t chunk = (outer + gridDim.y - 1U) / gridDim.y;",
        "  const std::size_t r_begin = static_cast<std::size_t>(blockIdx.y) * chunk;",
        "  const std::size_t r_end = (r_begin < outer && outer - r_begin > chunk) ? (r_begin + chunk) : outer;",
        "  double sum = 0.0;",
        "  for (std::size_t r = r_begin; r < r_end; ++r) sum += src[r * inner + col];",
        "  if (r_begin < r_end) atomicAdd(dst + col, sum);",
        "}",
        "inline void check_cuda_call(cudaError_t status, const char* msg) {",
        "  if (status != cudaSuccess) throw std::runtime_error(msg);",
        "}",
        "inline void launch_cuda_batched_transpose(const double* src, double* dst,",
        "                                          std::size_t batch, std::size_t rows, std::size_t cols,",
        "                                          cudaStream_t stream) {",
        "  if (batch == 0 || rows == 0 || cols == 0) return;",
        "  const std::size_t tiles_r = (rows + 31U) >> 5U;",
        "  const std::size_t tiles_c = (cols + 31U) >> 5U;",
        "  const std::size_t total_tiles = batch * tiles_r * tiles_c;",
        "  const unsigned blocks = static_cast<unsigned>(total_tiles > 65535U ? 65535U : total_tiles);",
        "  transpose_32x32_batched_kernel<<<blocks, dim3(32, 8), 0, stream>>>(src, dst, batch, rows, cols);",
        '  check_cuda_call(cudaGetLastError(), "AOT CUDA transpose");',
        "}",
        "inline void launch_cuda_reduce_trailing(const double* src, double* dst,",
        "                                        std::size_t outer, std::size_t inner, cudaStream_t stream) {",
        "  if (outer == 0) return;",
        "  if (outer < 2048U && inner >= 1024U) {",
        "    const unsigned blocks = static_cast<unsigned>(outer);",
        "    reduce_trailing_block_sum_kernel<<<blocks, 256, 0, stream>>>(src, dst, outer, inner);",
        "  } else {",
        "    const std::size_t needed_blocks = (outer + 7U) >> 3U;",
        "    const unsigned blocks = static_cast<unsigned>(needed_blocks > 65535U ? 65535U : needed_blocks);",
        "    reduce_trailing_sum_kernel<<<blocks, 256, 0, stream>>>(src, dst, outer, inner);",
        "  }",
        '  check_cuda_call(cudaGetLastError(), "AOT CUDA reduce");',
        "}",
        "inline void launch_cuda_reduce_leading(const double* src, double* dst,",
        "                                       std::size_t outer, std::size_t inner, cudaStream_t stream) {",
        "  if (inner == 0) return;",
        "  if (inner < 4096U && outer >= 128U) {",
        '    check_cuda_call(cudaMemsetAsync(dst, 0, inner * sizeof(double), stream), "AOT CUDA reduce zero");',
        "    const unsigned blocks_c = static_cast<unsigned>((inner + 255U) >> 8U);",
        "    const std::size_t max_r = (outer + 31U) >> 5U;",
        "    const std::size_t target_r = (256U + blocks_c - 1U) / blocks_c;",
        "    const std::size_t chosen_r = max_r < target_r ? max_r : target_r;",
        "    const unsigned blocks_r = static_cast<unsigned>(chosen_r > 65535U ? 65535U : (chosen_r ? chosen_r : 1U));",
        "    reduce_leading_split_sum_kernel<<<dim3(blocks_c, blocks_r), 256, 0, stream>>>(src, dst, outer, inner);",
        "  } else {",
        "    const std::size_t needed_blocks = (inner + 255U) >> 8U;",
        "    const unsigned blocks = static_cast<unsigned>(needed_blocks > 65535U ? 65535U : needed_blocks);",
        "    reduce_leading_sum_kernel<<<blocks, 256, 0, stream>>>(src, dst, outer, inner);",
        "  }",
        '  check_cuda_call(cudaGetLastError(), "AOT CUDA reduce");',
        "}",
        "static __global__ void scale_inplace_kernel(double* out, std::size_t n, double factor) {",
        "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (flat < n) out[flat] *= factor;",
        "}",
        "inline void check_cublas_call(cublasStatus_t status, const char* msg) {",
        "  if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(msg);",
        "}",
        "inline void run_cuda_row_major_gemm(cublasHandle_t handle, cudaStream_t stream,",
        "                                    generativeqc::tensor::detail::CublasExecutionScope& cublas_scope,",
        "                                    bool trans_a, bool trans_b,",
        "                                    std::size_t batch, std::size_t m, std::size_t n, std::size_t k,",
        "                                    double alpha, const double* a, const double* b, double* c,",
        "                                    double beta = 0.0) {",
        "  if (batch == 0 || m == 0 || n == 0) return;",
        "  const std::size_t total = checked_product({batch, m, n});",
        "  if (k == 0) {",
        "    if (beta == 0.0) {",
        "      fill_value_kernel<<<cuda_grid(total), 256, 0, stream>>>(c, total, 0.0);",
        '      check_cuda_call(cudaGetLastError(), "AOT CUDA zero-k fill");',
        "    } else if (beta != 1.0) {",
        "      scale_inplace_kernel<<<cuda_grid(total), 256, 0, stream>>>(c, total, beta);",
        '      check_cuda_call(cudaGetLastError(), "AOT CUDA zero-k scale");',
        "    }",
        "    return;",
        "  }",
        "  const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;",
        "  const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;",
        "  const int cu_m = cuda_checked_int(n);",
        "  const int cu_n = cuda_checked_int(m);",
        "  const int cu_k = cuda_checked_int(k);",
        "  const int ldb = cuda_checked_int(trans_b ? k : n);",
        "  const int lda = cuda_checked_int(trans_a ? m : k);",
        "  const int ldc = cu_m;",
        "  // Acquire the handle mutex and validate host pointer mode / stream binding",
        "  // at most once per AOT function invocation instead of per-GEMM.",
        "  cublas_scope.acquire(handle, stream);",
        "  if (batch == 1) {",
        "    check_cublas_call(cublasDgemm(handle, op_b, op_a, cu_m, cu_n, cu_k,",
        '                                  &alpha, b, ldb, a, lda, &beta, c, ldc), "cuBLAS Dgemm");',
        "  } else {",
        "    const long long stride_b = static_cast<long long>(checked_product({k, n}));",
        "    const long long stride_a = static_cast<long long>(checked_product({m, k}));",
        "    const long long stride_c = static_cast<long long>(checked_product({m, n}));",
        "    check_cublas_call(cublasDgemmStridedBatched(",
        "        handle, op_b, op_a, cu_m, cu_n, cu_k, &alpha, b, ldb, stride_b,",
        '        a, lda, stride_a, &beta, c, ldc, stride_c, cuda_checked_int(batch)), "cuBLAS strided batched Dgemm");',
        "  }",
        "}",
    ]
    if include_scaled_bilinear:
        lines.append(
            r"""__device__ inline double finite(double value, int* error, int node) {
  if (!isfinite(value)) { if (*error == 0) *error = -(node + 1); return NAN; }
  return value;
}"""
        )
        lines.append(emit_scaled_bilinear("aot_", dtype="float64", atomic_error=False))
        lines.append(
            r"""__device__ __forceinline__ bool generated_scaled_bilinear_device(
    double a, double b, double c, double d, double e, double f, double& out) {
  int err = 0;
  out = aot_scaled_bilinear(a, b, c, d, e, f, &err, 0);
  return err == 0 && isfinite(out);
}"""
        )
    return lines



def _emit_cuda_node(
    node: Node,
    node_idx: int,
    fn_name: str,
    out_ptr: str,
    names: dict[Node, str],
    shape_spec: RuntimeShapeSpec,
    kernels: list[str],
    *,
    gemm_override: _GemmAccumOverride | None = None,
    residual_add: _ResidualAddPlan | None = None,
) -> list[str]:
    size = _spec_size(node.spec, shape_spec, checked=True)
    dim_params = shape_spec.all_dim_params()
    dim_args = shape_spec.all_dim_args()
    kname = f"{fn_name}_k{node_idx}"
    op = node.op
    if op == "constant":
        kind, value = _classify_constant(node)
        if kind in ("scalar", "uniform"):
            return [
                f'  if ({size}) {{ fill_value_kernel<<<cuda_grid({size}), 256, 0, stream>>>({out_ptr}, {size}, {float(value).hex()}); check_cuda_call(cudaGetLastError(), "AOT CUDA const"); }}'
            ]
        if kind == "identity":
            n = shape_spec.dimension_for_index(node.spec.indices[0])
            return [
                f'  if ({n}) {{ identity_matrix_kernel<<<cuda_grid(checked_product({{{n}, {n}}})), 256, 0, stream>>>({out_ptr}, {n}); check_cuda_call(cudaGetLastError(), "AOT CUDA eye"); }}'
            ]
    if op == "reshape":
        src = node.inputs[0]
        src_size = _spec_size(src.spec, shape_spec, checked=True)
        return [
            f'  if ({src_size} != {size}) throw std::invalid_argument("AOT CUDA reshape mismatch");',
            f'  if ({size}) check_cuda_call(cudaMemcpyAsync({out_ptr}, {names[src]}, ({size}) * sizeof(double), cudaMemcpyDeviceToDevice, stream), "AOT CUDA reshape copy");',
        ]
    if op == "einsum":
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
            return [
                (
                    f"  run_cuda_row_major_gemm(handle, stream, cublas_scope, {'true' if recipe.a_trans else 'false'}, "
                    f"{'true' if recipe.b_trans else 'false'}, {recipe.batch_expr}, "
                    f"{recipe.m_expr}, {recipe.n_expr}, {recipe.k_expr}, "
                    f"{alpha_hex}, {a}, {b}, {out_ptr}{beta_arg});"
                )
            ]

    # General CUDA kernel emission for elementwise / structural / non-GEMM ops.
    if op == "add" and residual_add is not None:
        if not residual_add.terms:
            return []
        res_inputs = tuple(src for src, _ in residual_add.terms)
        res_in_params = ", ".join(f"const double* a{i}" for i in range(len(res_inputs)))
        res_in_args = ", ".join(names[src] for src in res_inputs)
        res_sig_inputs = (res_in_params + ", ") if res_in_params else ""
        res_call_inputs = (res_in_args + ", ") if res_in_args else ""
        terms = [
            "out[flat]",
            *(
                f"{_fraction_hex(coeff)} * a{i}[flat]"
                for i, (_, coeff) in enumerate(residual_add.terms)
            ),
        ]
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}({res_sig_inputs}double* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) out[flat] = " + " + ".join(terms) + ";",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({res_call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA add"); }}'
        ]
    in_params = ", ".join(
        f"{'const std::int64_t*' if src.spec.dtype == 'int64' else 'const double*'} a{i}"
        for i, src in enumerate(node.inputs)
    )
    in_args = ", ".join(names[src] for src in node.inputs)
    sig_inputs = (in_params + ", ") if in_params else ""
    call_inputs = (in_args + ", ") if in_args else ""

    if op == "add":
        terms = [
            f"{_fraction_hex(coeff)} * a{i}[flat]"
            for i, coeff in enumerate(node.attrs["coefficients"])
        ]
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}({sig_inputs}double* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) out[flat] = " + " + ".join(terms) + ";",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA add"); }}'
        ]
    if op == "multiply":
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}(const double* a0, const double* a1, double* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) out[flat] = a0[flat] * a1[flat];",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA multiply"); }}'
        ]
    if op == "divide":
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}(const double* a0, const double* a1, double* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) { const double d = a1[flat]; out[flat] = (d == 0.0) ? NAN : (a0[flat] / d); }",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA divide"); }}'
        ]
    if op == "stop_gradient":
        return [
            f'  if ({size}) {{ check_cuda_call(cudaMemcpyAsync({out_ptr}, {names[node.inputs[0]]}, ({size}) * sizeof(double), cudaMemcpyDeviceToDevice, stream), "AOT CUDA stop_gradient"); }}'
        ]
    if op == "power":
        setup, expr = _lower_aot_power(
            "b", node.attrs["exponent"], cuda=True, prefix="aot_pw"
        )
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}(const double* a0, double* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) {",
                    "    const double b = a0[flat];",
                    "    if (b > 0.0 && isfinite(b)) {",
                    *(f"      {stmt}" for stmt in setup),
                    f"      out[flat] = {expr};",
                    "    } else {",
                    "      out[flat] = NAN;",
                    "    }",
                    "  }",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA power"); }}'
        ]
    if op in ("sqrt", "exp", "log"):
        cond = (
            "x >= 0.0" if op == "sqrt" else "x > 0.0" if op == "log" else "isfinite(x)"
        )
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}(const double* a0, double* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    f"  if (flat < n) {{ const double x = a0[flat]; out[flat] = ({cond}) ? {op}(x) : NAN; }}",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA {op}"); }}'
        ]
    if op == "scaled_bilinear":
        arg_list = ", ".join(f"a{i}[flat]" for i in range(len(node.inputs)))
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}({sig_inputs}double* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) {",
                    "    double v = 0.0;",
                    f"    out[flat] = generated_scaled_bilinear_device({arg_list}, v) ? v : NAN;",
                    "  }",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA scaled_bilinear"); }}'
        ]
    if op == "transpose":
        src = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        group_dims, perm = _coalesce_symbolic_transpose(dims, axes)
        g_count = len(perm)
        if g_count <= 1:
            return [
                f'  if ({size}) check_cuda_call(cudaMemcpyAsync({out_ptr}, {names[src]}, ({size}) * sizeof(double), cudaMemcpyDeviceToDevice, stream), "AOT CUDA transpose copy");'
            ]
        if perm == [1, 0]:
            return [
                f"  if ({size}) {{ launch_cuda_batched_transpose({names[src]}, {out_ptr}, 1, {group_dims[1]}, {group_dims[0]}, stream); }}"
            ]
        if perm == [0, 2, 1]:
            return [
                f"  if ({size}) {{ launch_cuda_batched_transpose({names[src]}, {out_ptr}, {group_dims[0]}, {group_dims[2]}, {group_dims[1]}, stream); }}"
            ]
        g_vars = [f"tg{g}" for g in range(g_count)]
        g_params = ", ".join(f"std::size_t {v}" for v in g_vars)
        g_host_decls = [
            f"    const std::size_t aot_g{g} = {group_dims[g]};" for g in range(g_count)
        ]
        g_call_args = ", ".join(f"aot_g{g}" for g in range(g_count))
        src_group_vars = [g_vars[perm.index(s)] for s in range(g_count)]
        if perm[-1] != g_count - 1:
            # Higher-rank transpose with uncoalesced innermost source read:
            # emit a 32x32 padded shared-memory tiled kernel (dim3(32, 8)) along
            # the innermost source group (i_last) and innermost output group
            # (o_last) for full-warp coalesced reads and writes.
            o_last = g_count - 1
            src_o = perm[o_last]
            i_last = perm.index(g_count - 1)
            other_groups = [g for g in range(g_count) if g not in (i_last, o_last)]
            m_var = g_vars[i_last]
            n_var = g_vars[o_last]
            stride_lines: list[str] = []
            for s in range(g_count - 2, -1, -1):
                if s == g_count - 2:
                    stride_lines.append(
                        f"  const std::size_t ts{s} = {src_group_vars[g_count - 1]};"
                    )
                else:
                    stride_lines.append(
                        f"  const std::size_t ts{s} = ts{s + 1} * {src_group_vars[s + 1]};"
                    )
            for g in range(g_count - 2, -1, -1):
                if g == g_count - 2:
                    stride_lines.append(
                        f"  const std::size_t to{g} = {g_vars[g_count - 1]};"
                    )
                else:
                    stride_lines.append(
                        f"  const std::size_t to{g} = to{g + 1} * {g_vars[g + 1]};"
                    )
            other_prod = " * ".join(g_vars[g] for g in other_groups)
            body = [
                f"static __global__ void {kname}(const double* __restrict__ a0, double* __restrict__ out, {g_params}) {{",
                "  __shared__ double tile[32][33];",
                *stride_lines,
                "  const unsigned tx = threadIdx.x;",
                "  const unsigned ty = threadIdx.y;",
                f"  const std::size_t tiles_r = ({m_var} + 31U) >> 5U;",
                f"  const std::size_t tiles_c = ({n_var} + 31U) >> 5U;",
                "  const std::size_t tiles_rc = tiles_r * tiles_c;",
                f"  const std::size_t total_tiles = ({other_prod}) * tiles_rc;",
                "  for (std::size_t t = blockIdx.x; t < total_tiles; t += gridDim.x) {",
                "    std::size_t batch_idx, tr, tc;",
                "    if (total_tiles <= 0xffff0000U) {",
                "      const unsigned t32 = static_cast<unsigned>(t);",
                "      const unsigned trc32 = static_cast<unsigned>(tiles_rc);",
                "      const unsigned tc32 = static_cast<unsigned>(tiles_c);",
                "      const unsigned b32 = t32 / trc32;",
                "      const unsigned rem32 = t32 - b32 * trc32;",
                "      const unsigned r32 = rem32 / tc32;",
                "      batch_idx = b32; tr = r32; tc = rem32 - r32 * tc32;",
                "    } else {",
                "      batch_idx = t / tiles_rc;",
                "      const std::size_t rem_t = t - batch_idx * tiles_rc;",
                "      tr = rem_t / tiles_c;",
                "      tc = rem_t - tr * tiles_c;",
                "    }",
                "    std::size_t brem = batch_idx;",
            ]
            other_vars = [f"tb{k}" for k in range(len(other_groups))]
            for k in range(len(other_groups) - 1, -1, -1):
                g_dim = g_vars[other_groups[k]]
                if k == 0:
                    body.append(f"    const std::size_t {other_vars[k]} = brem;")
                else:
                    body.append(
                        f"    const std::size_t {other_vars[k]} = brem % {g_dim};"
                    )
                    body.append(f"    brem /= {g_dim};")
            src_base_terms = [
                f"{other_vars[k]} * ts{perm[g]}" for k, g in enumerate(other_groups)
            ]
            out_base_terms = [
                f"{other_vars[k]} * to{g}" for k, g in enumerate(other_groups)
            ]
            body += [
                f"    const std::size_t src_base = {' + '.join(src_base_terms)};",
                f"    const std::size_t out_base = {' + '.join(out_base_terms)};",
                "    const std::size_t r_in = (tr << 5U) + tx;",
                "    const std::size_t c_in0 = (tc << 5U) + ty;",
                f"    if (r_in < {m_var}) {{",
                "      #pragma unroll",
                "      for (unsigned k = 0U; k < 32U; k += 8U) {",
                "        const std::size_t c_in = c_in0 + k;",
                f"        if (c_in < {n_var}) tile[ty + k][tx] = a0[src_base + c_in * ts{src_o} + r_in];",
                "      }",
                "    }",
                "    __syncthreads();",
                "    const std::size_t c_out = (tc << 5U) + tx;",
                "    const std::size_t r_out0 = (tr << 5U) + ty;",
                f"    if (c_out < {n_var}) {{",
                "      #pragma unroll",
                "      for (unsigned k = 0U; k < 32U; k += 8U) {",
                "        const std::size_t r_out = r_out0 + k;",
                f"        if (r_out < {m_var}) out[out_base + r_out * to{i_last} + c_out] = tile[tx][ty + k];",
                "      }",
                "    }",
                "    __syncthreads();",
                "  }",
                "}",
            ]
            kernels.append("\n".join(body))
            other_host_prod = " * ".join(f"aot_g{g}" for g in other_groups)
            return [
                f"  if ({size}) {{",
                *g_host_decls,
                f"    const std::size_t aot_tr = (aot_g{i_last} + 31U) >> 5U;",
                f"    const std::size_t aot_tc = (aot_g{o_last} + 31U) >> 5U;",
                f"    const std::size_t aot_tiles = ({other_host_prod}) * aot_tr * aot_tc;",
                "    const unsigned aot_blocks = static_cast<unsigned>(aot_tiles > 65535U ? 65535U : aot_tiles);",
                f"    {kname}<<<aot_blocks, dim3(32, 8), 0, stream>>>({call_inputs}{out_ptr}, {g_call_args});",
                '    check_cuda_call(cudaGetLastError(), "AOT CUDA transpose");',
                "  }",
            ]
        # Innermost group is already contiguous in both source and output:
        # coalesced collapsed-axis 1D kernel with 32-bit division fast path
        # when n fits in uint32 (avoids emulated 64-bit integer divisions).
        body = [
            f"static __global__ void {kname}(const double* __restrict__ a0, double* __restrict__ out, std::size_t n, {g_params}) {{",
            f"  (void){g_vars[0]};",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  if (n <= 0xffff0000U) {",
            "    unsigned int rem32 = static_cast<unsigned int>(flat);",
        ]
        out_coords32 = [""] * g_count
        for axis in reversed(range(g_count)):
            if axis == 0:
                body.append("    const unsigned int u0 = rem32;")
            else:
                body += [
                    f"    const unsigned int d{axis} = static_cast<unsigned int>({g_vars[axis]});",
                    f"    const unsigned int q{axis} = rem32 / d{axis};",
                    f"    const unsigned int u{axis} = rem32 - q{axis} * d{axis};",
                    f"    rem32 = q{axis};",
                ]
            out_coords32[axis] = f"u{axis}"
        src_coords32 = [""] * g_count
        src_dims32 = [""] * g_count
        for out_axis, src_axis in enumerate(perm):
            src_coords32[src_axis] = out_coords32[out_axis]
            src_dims32[src_axis] = f"static_cast<unsigned int>({g_vars[out_axis]})"
        src_idx32 = _flat_dims_coords_expr(src_coords32, src_dims32)
        body += [
            f"    out[flat] = a0[{src_idx32}];",
            "    return;",
            "  }",
            "  std::size_t rem = flat;",
        ]
        out_coords = [""] * g_count
        for axis in reversed(range(g_count)):
            if axis == 0:
                body.append("  const std::size_t c0 = rem;")
            else:
                body += [
                    f"  const std::size_t c{axis} = rem % {g_vars[axis]};",
                    f"  rem /= {g_vars[axis]};",
                ]
            out_coords[axis] = f"c{axis}"
        src_coords = [""] * g_count
        for out_axis, src_axis in enumerate(perm):
            src_coords[src_axis] = out_coords[out_axis]
        src_idx = _flat_dims_coords_expr(src_coords, src_group_vars)
        body += [f"  out[flat] = a0[{src_idx}];", "}"]
        kernels.append("\n".join(body))
        return [
            f"  if ({size}) {{",
            *g_host_decls,
            f"    {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {g_call_args});",
            '    check_cuda_call(cudaGetLastError(), "AOT CUDA transpose");',
            "  }",
        ]
    if op == "broadcast":
        src = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        rank = len(node.spec.indices)
        dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        if not axes:
            return [
                f'  if ({size}) {{ fill_from_scalar_kernel<<<cuda_grid({size}), 256, 0, stream>>>({names[src]}, {out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA broadcast"); }}'
            ]
        if axes == tuple(range(rank)):
            return [
                f'  if ({size}) check_cuda_call(cudaMemcpyAsync({out_ptr}, {names[src]}, ({size}) * sizeof(double), cudaMemcpyDeviceToDevice, stream), "AOT CUDA broadcast copy");'
            ]
        if axes == tuple(range(len(axes))):
            repeat_inner = _prod_expr(dims[len(axes) :], checked=True)
            return [
                f'  if ({size}) {{ broadcast_leading_kernel<<<cuda_grid({size}), 256, 0, stream>>>({names[src]}, {out_ptr}, {size}, {repeat_inner}); check_cuda_call(cudaGetLastError(), "AOT CUDA broadcast"); }}'
            ]
        if axes == tuple(range(rank - len(axes), rank)):
            inner = _spec_size(src.spec, shape_spec, checked=True)
            return [
                f'  if ({size}) {{ broadcast_trailing_kernel<<<cuda_grid({size}), 256, 0, stream>>>({names[src]}, {out_ptr}, {size}, {inner}); check_cuda_call(cudaGetLastError(), "AOT CUDA broadcast"); }}'
            ]
        body = [
            f"static __global__ void {kname}(const double* __restrict__ a0, double* __restrict__ out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  std::size_t rem = flat;",
        ]
        coords = [""] * rank
        used_axes = set(axes)
        min_used = min(used_axes)
        for axis in range(rank - 1, min_used - 1, -1):
            dim = dims[axis]
            if axis in used_axes:
                if axis == 0:
                    body.append("  const std::size_t c0 = rem;")
                else:
                    body.append(f"  const std::size_t c{axis} = rem % ({dim});")
            if axis > min_used:
                body.append(f"  rem /= ({dim});")
            coords[axis] = f"c{axis}"
        src_idx = _flat_coords_expr([coords[a] for a in axes], src.spec, shape_spec)
        body += [f"  out[flat] = a0[{src_idx}];", "}"]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA broadcast"); }}'
        ]
    if op == "reduce":
        src = node.inputs[0]
        reduced = sorted(node.attrs["axes"])
        src_rank = len(src.spec.indices)
        kept = [ax for ax in range(src_rank) if ax not in reduced]
        if not kept and reduced:
            # Multi-block grid-stride parallel scalar reduction using warp
            # shuffles and FP64 atomic accumulation across all SMs.
            src_total = _spec_size(src.spec, shape_spec, checked=True)
            return [
                f'  check_cuda_call(cudaMemsetAsync({out_ptr}, 0, sizeof(double), stream), "AOT CUDA reduce zero");',
                f'  if ({src_total}) {{ reduce_sum_all_kernel<<<cuda_reduce_grid({src_total}), 256, 0, stream>>>({names[src]}, {out_ptr}, {src_total}); check_cuda_call(cudaGetLastError(), "AOT CUDA reduce"); }}',
            ]
        if (
            kept
            and reduced
            and kept == list(range(len(kept)))
            and reduced == list(range(len(kept), src_rank))
        ):
            inner = _prod_expr(
                [
                    shape_spec.dimension_for_index(src.spec.indices[ax])
                    for ax in reduced
                ],
                checked=True,
            )
            return [
                f"  if ({size}) {{ launch_cuda_reduce_trailing({names[src]}, {out_ptr}, {size}, {inner}, stream); }}"
            ]
        if (
            kept
            and reduced
            and reduced == list(range(len(reduced)))
            and kept == list(range(len(reduced), src_rank))
        ):
            outer = _prod_expr(
                [
                    shape_spec.dimension_for_index(src.spec.indices[ax])
                    for ax in reduced
                ],
                checked=True,
            )
            return [
                f"  if ({size}) {{ launch_cuda_reduce_leading({names[src]}, {out_ptr}, {outer}, {size}, stream); }}"
            ]
        body = [
            f"static __global__ void {kname}(const double* __restrict__ a0, double* __restrict__ out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
        ]
        if kept:
            body.append("  std::size_t rem = flat;")
        src_coords = [""] * src_rank
        for idx_k, ax in enumerate(reversed(kept)):
            dim = shape_spec.dimension_for_index(src.spec.indices[ax])
            if idx_k == len(kept) - 1:
                body.append(f"  const std::size_t c{ax} = rem;")
            else:
                body += [
                    f"  const std::size_t c{ax} = rem % ({dim});",
                    f"  rem /= ({dim});",
                ]
            src_coords[ax] = f"c{ax}"
        body.append("  double sum = 0.0;")
        indent = "  "
        for ax in reduced:
            dim = shape_spec.dimension_for_index(src.spec.indices[ax])
            body.append(
                f"{indent}for (std::size_t c{ax} = 0; c{ax} < ({dim}); ++c{ax}) {{"
            )
            src_coords[ax] = f"c{ax}"
            indent += "  "
        src_idx = _flat_coords_expr(src_coords, src.spec, shape_spec)
        body.append(f"{indent}sum += a0[{src_idx}];")
        for _ in reduced:
            indent = indent[:-2]
            body.append(f"{indent}}}")
        body += ["  out[flat] = sum;", "}"]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA reduce"); }}'
        ]
    if op == "slice":
        src = node.inputs[0]
        ranges = node.attrs["ranges"]
        rank = len(node.spec.indices)
        if shape_spec.offset_for_slice is None:
            raise ValueError("slice lowering requires shape_spec.offset_for_slice")
        offsets = [
            shape_spec.offset_for_slice(src.spec.indices[ax], start, stop)
            for ax, (start, stop) in enumerate(ranges)
        ]
        body = [
            f"static __global__ void {kname}(const double* a0, double* out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  std::size_t rem = flat;",
        ]
        src_coords = [""] * rank
        for axis in reversed(range(rank)):
            dim = shape_spec.dimension_for_index(node.spec.indices[axis])
            body += [
                f"  const std::size_t c{axis} = rem % ({dim});",
                f"  rem /= ({dim});",
            ]
            off = offsets[axis]
            src_coords[axis] = f"c{axis}" if off == "0" else f"(({off}) + c{axis})"
        src_idx = _flat_coords_expr(src_coords, src.spec, shape_spec)
        body += [f"  out[flat] = a0[{src_idx}];", "}"]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA slice"); }}'
        ]
    if op == "scatter_add":
        src = node.inputs[0]
        axis = node.attrs["axis"]
        start = _contiguous_scatter_start(node)
        if start is None:
            raise ValueError("non-contiguous scatter_add not supported in CUDA AOT")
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
        src_size = _spec_size(src.spec, shape_spec, checked=True)
        rank = len(src.spec.indices)
        body = [
            f"static __global__ void {kname}(const double* a0, double* out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  std::size_t rem = flat;",
        ]
        dst_coords = [""] * rank
        for ax in reversed(range(rank)):
            dim = shape_spec.dimension_for_index(src.spec.indices[ax])
            body += [
                f"  const std::size_t c{ax} = rem % ({dim});",
                f"  rem /= ({dim});",
            ]
            dst_coords[ax] = (
                f"(({offset}) + c{ax})" if (ax == axis and offset != "0") else f"c{ax}"
            )
        dst_idx = _flat_coords_expr(dst_coords, node.spec, shape_spec)
        body += [f"  out[{dst_idx}] = a0[flat];", "}"]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ fill_value_kernel<<<cuda_grid({size}), 256, 0, stream>>>({out_ptr}, {size}, 0.0); check_cuda_call(cudaGetLastError(), "AOT CUDA scatter zero"); }}',
            f'  if ({src_size}) {{ {kname}<<<cuda_grid({src_size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {src_size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA scatter_add"); }}',
        ]
    if op == "indexed_gather":
        src = node.inputs[0]
        axis = node.attrs["axis"]
        start = _contiguous_scatter_start(node)
        if start is None:
            raise ValueError("non-contiguous indexed_gather not supported in CUDA AOT")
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
        body = [
            f"static __global__ void {kname}(const double* a0, double* out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  std::size_t rem = flat;",
        ]
        src_coords = [""] * rank
        for ax in reversed(range(rank)):
            dim = shape_spec.dimension_for_index(node.spec.indices[ax])
            body += [
                f"  const std::size_t c{ax} = rem % ({dim});",
                f"  rem /= ({dim});",
            ]
            src_coords[ax] = (
                f"(({offset}) + c{ax})" if (ax == axis and offset != "0") else f"c{ax}"
            )
        src_idx = _flat_coords_expr(src_coords, src.spec, shape_spec)
        body += [f"  out[flat] = a0[{src_idx}];", "}"]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA indexed_gather"); }}'
        ]
    if op == "concat":
        axis = node.attrs["axis"]
        rank = len(node.spec.indices)
        launches = []
        for idx_src, src in enumerate(node.inputs):
            sub_kname = f"{kname}_s{idx_src}"
            src_size = _spec_size(src.spec, shape_spec, checked=True)
            body = [
                f"static __global__ void {sub_kname}(const double* a0, double* out, std::size_t n, std::size_t axis_offset, {dim_params}) {{",
                "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                "  if (flat >= n) return;",
                "  std::size_t rem = flat;",
            ]
            dst_coords = [""] * rank
            for ax in reversed(range(rank)):
                dim = shape_spec.dimension_for_index(src.spec.indices[ax])
                body += [
                    f"  const std::size_t c{ax} = rem % ({dim});",
                    f"  rem /= ({dim});",
                ]
                dst_coords[ax] = f"(axis_offset + c{ax})" if ax == axis else f"c{ax}"
            dst_idx = _flat_coords_expr(dst_coords, node.spec, shape_spec)
            body += [f"  out[{dst_idx}] = a0[flat];", "}"]
            kernels.append("\n".join(body))
            launches.append(
                (
                    sub_kname,
                    names[src],
                    src_size,
                    shape_spec.dimension_for_index(src.spec.indices[axis]),
                )
            )
        out_lines = ["  {", "    std::size_t axis_offset = 0;"]
        for sub_kname, src_name, src_size, src_axis_dim in launches:
            out_lines.append(
                f'    if ({src_size}) {{ {sub_kname}<<<cuda_grid({src_size}), 256, 0, stream>>>({src_name}, {out_ptr}, {src_size}, axis_offset, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA concat"); }}'
            )
            out_lines.append(
                f"    axis_offset = checked_add(axis_offset, {src_axis_dim});"
            )
        out_lines.append("  }")
        return out_lines
    if op == "einsum":
        labels = node.attrs["labels"]
        output = tuple(node.attrs["output"])
        dims = _label_dims(node, shape_spec)
        reduced = [lbl for lbl in sorted(dims) if lbl not in output]
        if not output and reduced:
            # Multi-block grid-stride parallel scalar einsum across all SMs
            # using warp shuffles and FP64 atomic accumulation.
            red_dims = [dims[lbl] for lbl in reduced]
            red_total = (
                red_dims[0]
                if len(red_dims) == 1
                else "checked_product({" + ", ".join(red_dims) + "})"
            )
            alpha_hex = _fraction_hex(node.attrs["coefficient"])
            all_flat_match = all(
                tuple(src_labels) == tuple(reduced) for src_labels in labels
            )
            if all_flat_match:
                factors = [f"a{i}[aot_idx]" for i in range(len(node.inputs))]
                body = [
                    f"static __global__ void {kname}({sig_inputs}double* out, std::size_t aot_total) {{",
                    "  double aot_sum = 0.0;",
                    "  const std::size_t aot_tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  const std::size_t aot_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
                    "  for (std::size_t aot_idx = aot_tid; aot_idx < aot_total; aot_idx += aot_stride) {",
                    f"    aot_sum += {' * '.join(factors)};",
                    "  }",
                    "  const double block_sum = block_reduce_sum_256(aot_sum);",
                    f"  if (threadIdx.x == 0U) atomicAdd(out, {alpha_hex} * block_sum);",
                    "}",
                ]
                kernels.append("\n".join(body))
                return [
                    f'  check_cuda_call(cudaMemsetAsync({out_ptr}, 0, sizeof(double), stream), "AOT CUDA einsum zero");',
                    f'  if ({red_total}) {{ {kname}<<<cuda_reduce_grid({red_total}), 256, 0, stream>>>({call_inputs}{out_ptr}, {red_total}); check_cuda_call(cudaGetLastError(), "AOT CUDA einsum"); }}',
                ]

            body = [
                f"static __global__ void {kname}({sig_inputs}double* out, std::size_t aot_total, {dim_params}) {{",
                "  double aot_sum = 0.0;",
                "  const std::size_t aot_tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                "  const std::size_t aot_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
                "  for (std::size_t aot_idx = aot_tid; aot_idx < aot_total; aot_idx += aot_stride) {",
            ]
            if len(reduced) == 1:
                body.append(f"    const std::size_t l{reduced[0]} = aot_idx;")
            else:
                body.append("    std::size_t aot_rem = aot_idx;")
                for pos in range(len(reduced) - 1, -1, -1):
                    lbl = reduced[pos]
                    dim = dims[lbl]
                    if pos == 0:
                        body.append(f"    const std::size_t l{lbl} = aot_rem;")
                    else:
                        body.append(
                            f"    const std::size_t l{lbl} = aot_rem % ({dim});"
                        )
                        body.append(f"    aot_rem /= ({dim});")
            factors = []
            for idx_src, (src, src_labels) in enumerate(
                zip(node.inputs, labels, strict=True)
            ):
                idx = _flat_coords_expr(
                    [f"l{lbl}" for lbl in src_labels], src.spec, shape_spec
                )
                factors.append(f"a{idx_src}[{idx}]")
            body += [
                f"    aot_sum += {' * '.join(factors)};",
                "  }",
                "  const double block_sum = block_reduce_sum_256(aot_sum);",
                f"  if (threadIdx.x == 0U) atomicAdd(out, {alpha_hex} * block_sum);",
                "}",
            ]
            kernels.append("\n".join(body))
            return [
                f'  check_cuda_call(cudaMemsetAsync({out_ptr}, 0, sizeof(double), stream), "AOT CUDA einsum zero");',
                f'  if ({red_total}) {{ {kname}<<<cuda_reduce_grid({red_total}), 256, 0, stream>>>({call_inputs}{out_ptr}, {red_total}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA einsum"); }}',
            ]
        body = [
            f"static __global__ void {kname}({sig_inputs}double* out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
        ]
        if output:
            body.append("  std::size_t rem = flat;")
        for lbl in reversed(output):
            dim = dims[lbl]
            body += [
                f"  const std::size_t l{lbl} = rem % ({dim});",
                f"  rem /= ({dim});",
            ]
        body.append("  double sum = 0.0;")
        indent = "  "
        for lbl in reduced:
            dim = dims[lbl]
            body.append(
                f"{indent}for (std::size_t l{lbl} = 0; l{lbl} < ({dim}); ++l{lbl}) {{"
            )
            indent += "  "
        factors = []
        for idx_src, (src, src_labels) in enumerate(
            zip(node.inputs, labels, strict=True)
        ):
            idx = _flat_coords_expr(
                [f"l{lbl}" for lbl in src_labels], src.spec, shape_spec
            )
            factors.append(f"a{idx_src}[{idx}]")
        body.append(f"{indent}sum += {' * '.join(factors)};")
        for _ in reduced:
            indent = indent[:-2]
            body.append(f"{indent}}}")
        body += [
            f"  out[flat] = {_fraction_hex(node.attrs['coefficient'])} * sum;",
            "}",
        ]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA einsum"); }}'
        ]
    if op == "runtime_segment_sum":
        src, _off = node.inputs
        axis = node.attrs["axis"]
        src_dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
        dst_dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        outer_expr = _product_expr(src_dims[:axis])
        inner_expr = _product_expr(src_dims[axis + 1 :])
        src_axis_dim = src_dims[axis]
        num_seg = dst_dims[axis]
        if axis == len(src.spec.indices) - 1:
            # Statically inner == 1: assign one 32-thread warp per (o, g) segment
            # for coalesced reads and warp-shuffle reduction across variable-length segments.
            body = [
                f"static __global__ void {kname}({sig_inputs}double* out, std::size_t aot_og, std::size_t aot_src_dim, std::size_t aot_num_seg) {{",
                "  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;",
                "  if (warp_id >= aot_og) return;",
                "  const unsigned lane = threadIdx.x & 31U;",
                "  const std::size_t g = warp_id % aot_num_seg;",
                "  const std::size_t o = warp_id / aot_num_seg;",
                "  const std::int64_t s0 = a1[g];",
                "  const std::int64_t s1 = a1[g + 1];",
                "  if (s0 < 0 || s1 < s0 || static_cast<std::size_t>(s1) > aot_src_dim) {",
                "    if (lane == 0U) out[warp_id] = NAN;",
                "    return;",
                "  }",
                "  double sum = 0.0;",
                "  const double* const base = a0 + o * aot_src_dim;",
                "  for (std::size_t e = static_cast<std::size_t>(s0) + lane; e < static_cast<std::size_t>(s1); e += 32U) {",
                "    sum += base[e];",
                "  }",
                "  for (int offset = 16; offset > 0; offset >>= 1) {",
                "    sum += __shfl_down_sync(0xffffffffU, sum, offset);",
                "  }",
                "  if (lane == 0U) out[warp_id] = sum;",
                "}",
            ]
            kernels.append("\n".join(body))
            return [
                f"  if ({size}) {{",
                f"    const std::size_t aot_og = {size};",
                f"    {kname}<<<static_cast<unsigned>((aot_og + 7U) / 8U), 256, 0, stream>>>({call_inputs}{out_ptr}, aot_og, {src_axis_dim}, {num_seg});",
                '    check_cuda_call(cudaGetLastError(), "AOT CUDA runtime_segment_sum");',
                "  }",
            ]
        # General inner > 1: dispatch 2D block-per-segment when inner >= 64 to
        # eliminate warp divergence across uneven segments and % inner / inner divides.
        kname_blk = f"{kname}_blk"
        body_1d = [
            f"static __global__ void {kname}({sig_inputs}double* out, std::size_t n, std::size_t inner, std::size_t src_dim, std::size_t num_seg) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  const std::size_t j = flat % inner;",
            "  const std::size_t og = flat / inner;",
            "  const std::size_t g = og % num_seg;",
            "  const std::size_t o = og / num_seg;",
            "  const std::int64_t s0 = a1[g];",
            "  const std::int64_t s1 = a1[g + 1];",
            "  if (s0 < 0 || s1 < s0 || static_cast<std::size_t>(s1) > src_dim) { out[flat] = NAN; return; }",
            "  double sum = 0.0;",
            "  for (std::size_t e = static_cast<std::size_t>(s0); e < static_cast<std::size_t>(s1); ++e) {",
            "    sum += a0[(o * src_dim + e) * inner + j];",
            "  }",
            "  out[flat] = sum;",
            "}",
        ]
        body_2d = [
            f"static __global__ void {kname_blk}({sig_inputs}double* out, std::size_t inner, std::size_t src_dim, std::size_t num_seg) {{",
            "  const std::size_t og = static_cast<std::size_t>(blockIdx.x);",
            "  const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.x + threadIdx.x;",
            "  if (j >= inner) return;",
            "  const std::size_t g = og % num_seg;",
            "  const std::size_t o = og / num_seg;",
            "  const std::int64_t s0 = a1[g];",
            "  const std::int64_t s1 = a1[g + 1];",
            "  if (s0 < 0 || s1 < s0 || static_cast<std::size_t>(s1) > src_dim) { out[og * inner + j] = NAN; return; }",
            "  double sum = 0.0;",
            "  for (std::size_t e = static_cast<std::size_t>(s0); e < static_cast<std::size_t>(s1); ++e) {",
            "    sum += a0[(o * src_dim + e) * inner + j];",
            "  }",
            "  out[og * inner + j] = sum;",
            "}",
        ]
        kernels.append("\n".join(body_1d))
        kernels.append("\n".join(body_2d))
        og_expr = _product_expr([outer_expr, num_seg])
        return [
            f"  if ({size}) {{",
            f"    const std::size_t aot_inner = {inner_expr};",
            f"    const std::size_t aot_og = {og_expr};",
            "    if (aot_inner >= 64U && cuda_grid(aot_inner) <= 65535U) {",
            "      const dim3 aot_grid(static_cast<unsigned>(aot_og), cuda_grid(aot_inner), 1U);",
            f"      {kname_blk}<<<aot_grid, 256, 0, stream>>>({call_inputs}{out_ptr}, aot_inner, {src_axis_dim}, {num_seg});",
            "    } else {",
            f"      {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, aot_inner, {src_axis_dim}, {num_seg});",
            "    }",
            '    check_cuda_call(cudaGetLastError(), "AOT CUDA runtime_segment_sum");',
            "  }",
        ]
    if op == "runtime_segment_broadcast":
        src, _off = node.inputs
        axis = node.attrs["axis"]
        src_dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
        dst_dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        src_size = _spec_size(src.spec, shape_spec, checked=True)
        outer_expr = _product_expr(dst_dims[:axis])
        inner_expr = _product_expr(dst_dims[axis + 1 :])
        dst_axis_dim = dst_dims[axis]
        num_seg = src_dims[axis]
        kname_blk = f"{kname}_blk"
        body_1d = [
            f"static __global__ void {kname}({sig_inputs}double* out, std::size_t src_n, std::size_t out_n, std::size_t inner, std::size_t dst_dim, std::size_t num_seg) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= src_n) return;",
            "  const std::size_t j = flat % inner;",
            "  const std::size_t og = flat / inner;",
            "  const std::size_t g = og % num_seg;",
            "  const std::size_t o = og / num_seg;",
            "  const std::int64_t s0 = a1[g];",
            "  const std::int64_t s1 = a1[g + 1];",
            "  if (s0 < 0 || s1 < s0 || static_cast<std::size_t>(s1) > dst_dim) { if (out_n > 0) out[0] = NAN; return; }",
            "  const double val = a0[flat];",
            "  for (std::size_t e = static_cast<std::size_t>(s0); e < static_cast<std::size_t>(s1); ++e) {",
            "    out[(o * dst_dim + e) * inner + j] = val;",
            "  }",
            "}",
        ]
        body_2d = [
            f"static __global__ void {kname_blk}({sig_inputs}double* out, std::size_t out_n, std::size_t inner, std::size_t dst_dim, std::size_t num_seg) {{",
            "  const std::size_t og = static_cast<std::size_t>(blockIdx.x);",
            "  const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.x + threadIdx.x;",
            "  if (j >= inner) return;",
            "  const std::size_t g = og % num_seg;",
            "  const std::size_t o = og / num_seg;",
            "  const std::int64_t s0 = a1[g];",
            "  const std::int64_t s1 = a1[g + 1];",
            "  if (s0 < 0 || s1 < s0 || static_cast<std::size_t>(s1) > dst_dim) { if (out_n > 0) out[0] = NAN; return; }",
            "  const double val = a0[og * inner + j];",
            "  for (std::size_t e = static_cast<std::size_t>(s0); e < static_cast<std::size_t>(s1); ++e) {",
            "    out[(o * dst_dim + e) * inner + j] = val;",
            "  }",
            "}",
        ]
        kernels.append("\n".join(body_1d))
        kernels.append("\n".join(body_2d))
        og_expr = _product_expr([outer_expr, num_seg])
        return [
            f'  if ({size}) {{ check_cuda_call(cudaMemsetAsync({out_ptr}, 0, ({size}) * sizeof(double), stream), "AOT CUDA runtime_segment_broadcast zero"); }}',
            f"  if ({src_size}) {{",
            f"    const std::size_t aot_inner = {inner_expr};",
            f"    const std::size_t aot_og = {og_expr};",
            "    if (aot_inner >= 64U && cuda_grid(aot_inner) <= 65535U) {",
            "      const dim3 aot_grid(static_cast<unsigned>(aot_og), cuda_grid(aot_inner), 1U);",
            f"      {kname_blk}<<<aot_grid, 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, aot_inner, {dst_axis_dim}, {num_seg});",
            "    } else {",
            f"      {kname}<<<cuda_grid({src_size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {src_size}, {size}, aot_inner, {dst_axis_dim}, {num_seg});",
            "    }",
            '    check_cuda_call(cudaGetLastError(), "AOT CUDA runtime_segment_broadcast");',
            "  }",
        ]
    if op == "grouped_einsum":
        lhs, rhs, _off = node.inputs
        labels = node.attrs["labels"]
        output = tuple(node.attrs["output"])
        dims = _grouped_label_dims(node, shape_spec)
        reduced = [lbl for lbl in sorted(dims) if lbl not in output]
        num_groups = shape_spec.dimension_for_index(node.spec.indices[0])
        elem_dim = shape_spec.dimension_for_index(lhs.spec.indices[0])
        grecipe = _grouped_gemm_recipe(node, shape_spec)
        if grecipe is not None:
            # 16x16 bank-conflict-free shared-memory tiled cooperative GEMM across
            # ragged segments [s0, s1) with coalesced global loads for all 4 transposes.
            a_load_lines = (
                [
                    "      const std::size_t ak = kt + ty;",
                    "      const std::size_t am = tile_row + tx;",
                    "      As[tx][ty] = (ak < aot_k && am < aot_m) ? a_e[ak * aot_m + am] : 0.0;",
                ]
                if grecipe.a_trans
                else [
                    "      const std::size_t ak = kt + tx;",
                    "      As[ty][tx] = (row < aot_m && ak < aot_k) ? a_e[row * aot_k + ak] : 0.0;",
                ]
            )
            b_load_lines = (
                [
                    "      const std::size_t bn = tile_col + ty;",
                    "      const std::size_t bk = kt + tx;",
                    "      Bs[tx][ty] = (bn < aot_n && bk < aot_k) ? b_e[bn * aot_k + bk] : 0.0;",
                ]
                if grecipe.b_trans
                else [
                    "      const std::size_t bk = kt + ty;",
                    "      Bs[ty][tx] = (bk < aot_k && col < aot_n) ? b_e[bk * aot_n + col] : 0.0;",
                ]
            )
            body = [
                f"static __global__ void {kname}(const double* a0, const double* a1, const std::int64_t* a2, double* out,",
                "                               std::size_t aot_elems, std::size_t aot_m, std::size_t aot_k, std::size_t aot_n) {",
                "  __shared__ double As[16][17];",
                "  __shared__ double Bs[16][17];",
                "  const std::size_t g = static_cast<std::size_t>(blockIdx.x);",
                "  const unsigned tx = threadIdx.x;",
                "  const unsigned ty = threadIdx.y;",
                "  const std::size_t tile_row = static_cast<std::size_t>(blockIdx.y) * 16U;",
                "  const std::size_t tile_col = static_cast<std::size_t>(blockIdx.z) * 16U;",
                "  const std::size_t row = tile_row + ty;",
                "  const std::size_t col = tile_col + tx;",
                "  const std::int64_t s0 = a2[g];",
                "  const std::int64_t s1 = a2[g + 1];",
                "  if (s0 < 0 || s1 < s0 || static_cast<std::size_t>(s1) > aot_elems) {",
                "    if (row < aot_m && col < aot_n) out[(g * aot_m + row) * aot_n + col] = NAN;",
                "    return;",
                "  }",
                "  double acc = 0.0;",
                "  const std::size_t a_stride = aot_m * aot_k;",
                "  const std::size_t b_stride = aot_k * aot_n;",
                "  for (std::size_t e = static_cast<std::size_t>(s0); e < static_cast<std::size_t>(s1); ++e) {",
                "    const double* const a_e = a0 + e * a_stride;",
                "    const double* const b_e = a1 + e * b_stride;",
                "    for (std::size_t kt = 0; kt < aot_k; kt += 16U) {",
                *a_load_lines,
                *b_load_lines,
                "      __syncthreads();",
                "      #pragma unroll",
                "      for (unsigned p = 0; p < 16U; ++p) acc += As[ty][p] * Bs[p][tx];",
                "      __syncthreads();",
                "    }",
                "  }",
                f"  if (row < aot_m && col < aot_n) out[(g * aot_m + row) * aot_n + col] = {grecipe.alpha_hex} * acc;",
                "}",
            ]
            kernels.append("\n".join(body))
            return [
                f"  if ({size}) {{",
                f"    const std::size_t aot_groups = {num_groups};",
                f"    const std::size_t aot_m = {grecipe.m_expr};",
                f"    const std::size_t aot_k = {grecipe.k_expr};",
                f"    const std::size_t aot_n = {grecipe.n_expr};",
                "    const dim3 aot_grid(static_cast<unsigned>(aot_groups), static_cast<unsigned>((aot_m + 15U) / 16U), static_cast<unsigned>((aot_n + 15U) / 16U));",
                "    const dim3 aot_block(16U, 16U, 1U);",
                f"    {kname}<<<aot_grid, aot_block, 0, stream>>>({call_inputs}{out_ptr}, {elem_dim}, aot_m, aot_k, aot_n);",
                '    check_cuda_call(cudaGetLastError(), "AOT CUDA grouped_einsum tiled");',
                "  }",
            ]
        body = [
            f"static __global__ void {kname}({sig_inputs}double* out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  std::size_t rem = flat;",
        ]
        for lbl in reversed(output):
            dim = dims[lbl]
            body += [
                f"  const std::size_t l{lbl} = rem % ({dim});",
                f"  rem /= ({dim});",
            ]
        body += [
            "  const std::size_t g = rem;",
            "  const std::int64_t s0 = a2[g];",
            "  const std::int64_t s1 = a2[g + 1];",
            f"  if (s0 < 0 || s1 < s0 || static_cast<std::size_t>(s1) > ({elem_dim})) {{ out[flat] = NAN; return; }}",
            "  double sum = 0.0;",
            "  for (std::size_t e = static_cast<std::size_t>(s0); e < static_cast<std::size_t>(s1); ++e) {",
        ]
        indent = "    "
        for lbl in reduced:
            dim = dims[lbl]
            body.append(
                f"{indent}for (std::size_t l{lbl} = 0; l{lbl} < ({dim}); ++l{lbl}) {{"
            )
            indent += "  "
        lhs_idx = _flat_coords_expr(
            ["e", *(f"l{lbl}" for lbl in labels[0])], lhs.spec, shape_spec
        )
        rhs_idx = _flat_coords_expr(
            ["e", *(f"l{lbl}" for lbl in labels[1])], rhs.spec, shape_spec
        )
        body.append(f"{indent}sum += a0[{lhs_idx}] * a1[{rhs_idx}];")
        for _ in reduced:
            indent = indent[:-2]
            body.append(f"{indent}}}")
        body += [
            "  }",
            f"  out[flat] = {_fraction_hex(node.attrs['coefficient'])} * sum;",
            "}",
        ]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA grouped_einsum"); }}'
        ]
    raise ValueError(f"unsupported TensorIR op for runtime-shape AOT CUDA: {op!r}")



def _emit_cuda_program_body(
    program: Program,
    plan: _PreparedProgramPlan,
    kernel_prefix: str,
    out_struct: str,
    all_outputs: tuple[str, ...],
    shape_spec: RuntimeShapeSpec,
    kernels: list[str],
    *,
    indent: str = "",
) -> list[str]:
    nodes, fusion, arena = plan.nodes, plan.fusion, plan.arena
    absorbed = frozenset() if fusion is None else fusion.absorbed
    groups = {} if fusion is None else fusion.groups
    view_aliases = plan.view_aliases
    gemm_overrides = plan.gemm_overrides
    residual_adds = plan.residual_adds
    body_lines: list[str] = []
    inputs = _ordered_inputs(program)
    input_nodes = {n.attrs["name"]: n for n in program.live_nodes if n.op == "input"}
    for name in inputs:
        sz = _spec_size(input_nodes[name].spec, shape_spec, checked=True)
        body_lines.append(
            f'{indent}  if ({sz} && !inputs.{name}) throw std::invalid_argument("null AOT CUDA input {name}");'
        )
    if arena.slots:
        body_lines.append(f"{indent}  std::size_t arena_cursor = 0;")
    for slot, size_expr in enumerate(arena.sizes):
        body_lines += [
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
                body_lines.append(
                    f'{indent}  if ({src_size} != {size}) throw std::invalid_argument("AOT CUDA reshape mismatch");'
                )
            names[node] = names[view_aliases[node]]
        else:
            slot = arena.node_slots[idx]
            out_ptr = f"s{slot}"
            names[node] = out_ptr
            stmts = (
                _emit_cuda_fused_group(
                    groups[node],
                    idx,
                    kernel_prefix,
                    out_ptr,
                    names,
                    shape_spec,
                    kernels,
                    residual_add=residual_adds.get(node),
                )
                if node in groups
                else _emit_cuda_node(
                    node,
                    idx,
                    kernel_prefix,
                    out_ptr,
                    names,
                    shape_spec,
                    kernels,
                    gemm_override=gemm_overrides.get(node),
                    residual_add=residual_adds.get(node),
                )
            )
            for stmt in stmts:
                body_lines.append(indent + stmt)
    body_lines.append(f"{indent}  if (device_nonfinite_flag) {{")
    for out_name, out_node in program.outputs.items():
        del out_name
        out_sz = _spec_size(out_node.spec, shape_spec, checked=True)
        body_lines.append(
            f'{indent}    if ({out_sz}) {{ audit_finite_kernel<<<cuda_grid({out_sz}), 256, 0, stream>>>({names[out_node]}, {out_sz}, device_nonfinite_flag); check_cuda_call(cudaGetLastError(), "AOT CUDA audit"); }}'
        )
    body_lines.append(f"{indent}  }}")
    ret_fields = ", ".join(
        names[program.outputs[name]] if name in program.outputs else "nullptr"
        for name in all_outputs
    )
    body_lines.append(f"{indent}  return {out_struct}{{{ret_fields}}};")
    return body_lines



def _emit_cublas_scope_decls() -> list[str]:
    """Emit shared process-wide cuBLAS mutex and once-per-call validation guard."""
    return [
        "#ifndef GENERATIVEQC_TENSOR_AOT_CUBLAS_MUTEX_DEFINED",
        "#define GENERATIVEQC_TENSOR_AOT_CUBLAS_MUTEX_DEFINED",
        "namespace generativeqc::tensor::detail {",
        "inline std::mutex& cublas_handle_mutex() {",
        "  static std::mutex mutex;",
        "  return mutex;",
        "}",
        "}  // namespace generativeqc::tensor::detail",
        "#endif",
        "#ifndef GENERATIVEQC_TENSOR_AOT_CUBLAS_SCOPE_DEFINED",
        "#define GENERATIVEQC_TENSOR_AOT_CUBLAS_SCOPE_DEFINED",
        "namespace generativeqc::tensor::detail {",
        "struct CublasExecutionScope {",
        "  std::unique_lock<std::mutex> lock;",
        "  bool validated = false;",
        "  CublasExecutionScope() : lock(cublas_handle_mutex(), std::defer_lock) {}",
        "  void acquire(cublasHandle_t handle, cudaStream_t stream) {",
        "    if (validated) return;",
        "    // Hold the handle mutex from the first non-trivial GEMM through function",
        "    // exit so concurrent threads sharing one handle cannot mutate its stream",
        "    // or pointer mode mid-call; AOT bodies never synchronize or invoke callbacks.",
        "    if (!lock.owns_lock()) lock.lock();",
        "    cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_HOST;",
        "    if (cublasGetPointerMode(handle, &pointer_mode) != CUBLAS_STATUS_SUCCESS) {",
        '      throw std::runtime_error("cuBLAS get pointer mode");',
        "    }",
        "    if (pointer_mode != CUBLAS_POINTER_MODE_HOST) {",
        '      throw std::invalid_argument("cuBLAS handle must use CUBLAS_POINTER_MODE_HOST");',
        "    }",
        "    cudaStream_t bound_stream = nullptr;",
        "    if (cublasGetStream(handle, &bound_stream) != CUBLAS_STATUS_SUCCESS) {",
        '      throw std::runtime_error("cuBLAS get stream");',
        "    }",
        "    if (bound_stream != stream) {",
        '      throw std::invalid_argument("cuBLAS handle must already be bound to the requested CUDA stream");',
        "    }",
        "    validated = true;",
        "  }",
        "};",
        "}  // namespace generativeqc::tensor::detail",
        "#endif",
    ]



def emit_runtime_aot_cuda(
    functions: Iterable[RuntimeAotFunction],
    shape_spec: RuntimeShapeSpec,
    *,
    namespace: str,
    banner: str = "Generated by generative_compiler.tensor.runtime_aot; do not edit.",
    fuse_elementwise: bool = True,
    cross_size_reuse: bool = True,
) -> str:
    """Emit a self-contained dynamic-dimension FP64 CUDA/cuBLAS header."""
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
    kernels: list[str] = []
    body_lines: list[str] = []
    emitted_structs: set[str] = set()
    for fn in fn_list:
        in_struct = fn.inputs_struct or f"{fn.name}_Inputs"
        out_struct = fn.outputs_struct or f"{fn.name}_Outputs"
        outputs = tuple(fn.program.outputs)
        if in_struct not in emitted_structs:
            emitted_structs.add(in_struct)
            body_lines += [
                f"struct {in_struct} {{",
                *_input_field_decls(fn.program),
                "};",
            ]
        if out_struct not in emitted_structs:
            emitted_structs.add(out_struct)
            body_lines += [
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
        body_lines.append(
            f'inline constexpr char k_{fn.name}_equation_hash[] = "{fn.program.logical_hash}";'
        )
        body_lines.append(
            f'inline constexpr char k_{fn.name}_arena_identity[] = "{arena.identity}";'
        )
        for spec in fn.specializations:
            s_arena = spec_arenas[spec.suffix]
            body_lines.append(
                f'inline constexpr char k_{fn.name}_{spec.suffix}_equation_hash[] = "{spec.program.logical_hash}";'
            )
            body_lines.append(
                f'inline constexpr char k_{fn.name}_{spec.suffix}_arena_identity[] = "{s_arena.identity}";'
            )
        body_lines += _emit_work_query(fn, shape_spec)
        body_lines += _emit_arena_query(fn, arena, spec_arenas, shape_spec)
        body_lines += [
            f"inline {out_struct} run_{fn.name}_cuda({shape_spec.dim_params()},",
            f"    const {in_struct}& inputs, double* arena, std::size_t arena_elements,",
            "    cublasHandle_t handle, cudaStream_t stream = nullptr, int* device_nonfinite_flag = nullptr) {",
            *shape_spec.runtime_check_stmts(),
            *fn.runtime_check_stmts(),
            *shape_spec.derived_decls(),
            f"  const std::size_t required = {fn.name}_arena_elements({', '.join(shape_spec.dimensions)});",
            '  if (required && !arena) throw std::invalid_argument("null AOT CUDA arena");',
            '  if (arena_elements < required) throw std::length_error("AOT CUDA arena too small");',
            '  if (!handle) throw std::invalid_argument("null cuBLAS handle");',
            "  generativeqc::tensor::detail::CublasExecutionScope cublas_scope;",
            "  (void)cublas_scope;",
        ]
        for spec in fn.specializations:
            s_plan = spec_plans[spec.suffix]
            body_lines.append(f"  if ({spec.condition}) {{")
            body_lines += _emit_cuda_program_body(
                spec.program,
                s_plan,
                f"{fn.name}_{spec.suffix}",
                out_struct,
                outputs,
                shape_spec,
                kernels,
                indent="  ",
            )
            body_lines.append("  }")
        body_lines += _emit_cuda_program_body(
            fn.program,
            main_plan,
            fn.name,
            out_struct,
            outputs,
            shape_spec,
            kernels,
        )
        body_lines.append("}")
    lines = [
        f"// {banner}",
        "#pragma once",
        "#include <algorithm>",
        "#include <cmath>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <cublas_v2.h>",
        "#include <cuda_runtime.h>",
        "#include <initializer_list>",
        "#include <limits>",
        "#include <mutex>",
        "#include <stdexcept>",
        *_emit_cublas_scope_decls(),
        *_common_preamble(namespace, include_scaled_bilinear=False),
        *_emit_cuda_helpers(include_scaled_bilinear=has_scaled),
        *kernels,
        *body_lines,
        f"}}  // namespace {namespace}",
    ]
    return "\n".join(lines) + "\n"



def _emit_cuda_stage_slice(
    plan: _PreparedProgramPlan,
    kernel_prefix: str,
    shape_spec: RuntimeShapeSpec,
    kernels: list[str],
    start_idx: int,
    stop_idx: int,
    *,
    indent: str = "",
) -> tuple[list[str], dict[Node, str]]:
    """Emit arena slot pointers and CUDA node execution for ``nodes[start_idx:stop_idx]``."""
    nodes, fusion, arena = plan.nodes, plan.fusion, plan.arena
    absorbed = frozenset() if fusion is None else fusion.absorbed
    groups = {} if fusion is None else fusion.groups
    view_aliases = plan.view_aliases
    gemm_overrides = plan.gemm_overrides
    residual_adds = plan.residual_adds
    body_lines: list[str] = []
    if arena.slots:
        body_lines.append(f"{indent}  std::size_t arena_cursor = 0;")
    for slot, size_expr in enumerate(arena.sizes):
        body_lines += [
            f"{indent}  double* const s{slot} = arena + arena_cursor;",
            f"{indent}  (void)s{slot};",
            f"{indent}  arena_cursor = checked_add(arena_cursor, {size_expr});",
        ]
    names: dict[Node, str] = {}
    for idx, node in enumerate(nodes):
        if node.op == "input":
            names[node] = f"inputs.{node.attrs['name']}"
        elif node in absorbed:
            continue
        elif node in view_aliases:
            names[node] = names[view_aliases[node]]
        else:
            names[node] = f"s{arena.node_slots[idx]}"
    for idx in range(start_idx, stop_idx):
        node = nodes[idx]
        if node.op == "input" or node in absorbed:
            continue
        if node in view_aliases:
            if node.op == "reshape":
                src = node.inputs[0]
                src_size = _spec_size(src.spec, shape_spec, checked=True)
                size = _spec_size(node.spec, shape_spec, checked=True)
                body_lines.append(
                    f'{indent}  if ({src_size} != {size}) throw std::invalid_argument("AOT CUDA reshape mismatch");'
                )
            continue
        stmts = (
            _emit_cuda_fused_group(
                groups[node],
                idx,
                kernel_prefix,
                names[node],
                names,
                shape_spec,
                kernels,
                residual_add=residual_adds.get(node),
            )
            if node in groups
            else _emit_cuda_node(
                node,
                idx,
                kernel_prefix,
                names[node],
                names,
                shape_spec,
                kernels,
                gemm_override=gemm_overrides.get(node),
                residual_add=residual_adds.get(node),
            )
        )
        for stmt in stmts:
            body_lines.append(indent + stmt)
    return body_lines, names



def emit_runtime_aot_cuda_split(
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
    """Emit a compact declaration header plus ``shard_count`` parallel CUDA ``.cu`` TUs.

    When a single specialization-free function dominates a shard (exceeding both
    600 compute nodes and 1.35x the mean per-shard node budget), its sequential
    arena-backed kernel sequence is split into two balanced stages across
    separate ``.cu`` TUs to avoid quadratic ``cicc``/``ptxas`` compile blowup
    while preserving the exact public signature, arena layout, and execution order.
    """
    fn_list = tuple(functions)
    if not fn_list:
        raise ValueError("at least one RuntimeAotFunction is required")
    if shard_count < 1:
        raise ValueError(f"shard_count must be >= 1, got {shard_count}")
    _validate_aot_bundle(fn_list, shape_spec)

    header_lines = [
        f"// {banner}",
        "#pragma once",
        "#include <algorithm>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <cublas_v2.h>",
        "#include <cuda_runtime.h>",
        "#include <initializer_list>",
        "#include <limits>",
        "#include <mutex>",
        "#include <stdexcept>",
        *_emit_cublas_scope_decls(),
        *_common_preamble(namespace, include_scaled_bilinear=False),
    ]
    emitted_structs: set[str] = set()
    prepared_by_name: dict[
        str,
        tuple[
            RuntimeAotFunction,
            str,
            str,
            tuple[str, ...],
            _PreparedProgramPlan,
            dict[str, _PreparedProgramPlan],
        ],
    ] = {}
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
        header_lines += [
            f"{out_struct} run_{fn.name}_cuda({shape_spec.dim_params()},",
            f"    const {in_struct}& inputs, double* arena, std::size_t arena_elements,",
            "    cublasHandle_t handle, cudaStream_t stream = nullptr, int* device_nonfinite_flag = nullptr);",
        ]
        prepared_by_name[fn.name] = (
            fn,
            in_struct,
            out_struct,
            outputs,
            main_plan,
            spec_plans,
        )
    header_lines.append(f"}}  // namespace {namespace}")

    # Build shardable work units, splitting any dominant specialization-free
    # function across two sequential arena-backed stages when shard_count >= 2.
    total_nodes = sum(
        sum(len(prog.live_nodes) for prog in fn.all_programs()) for fn in fn_list
    )
    split_threshold = max(600, int(1.35 * total_nodes / shard_count))
    # Each unit is (order_key, weight, kind, fn_name, mid_idx) where kind is
    # "whole", "stage0", or "stage1".
    units: list[tuple[int, int, str, str, int]] = []
    order_seq = 0
    for fn in fn_list:
        _, _, _, _, main_plan, _ = prepared_by_name[fn.name]
        nodes = main_plan.nodes
        absorbed = (
            frozenset() if main_plan.fusion is None else main_plan.fusion.absorbed
        )
        compute_indices = [
            i
            for i, n in enumerate(nodes)
            if n.op != "input" and n not in absorbed and n not in main_plan.view_aliases
        ]
        if (
            shard_count >= 2
            and not fn.specializations
            and len(compute_indices) > split_threshold
        ):
            mid = compute_indices[len(compute_indices) // 2]
            w0 = len(compute_indices) // 2
            w1 = len(compute_indices) - w0
            units.append((order_seq, w0, "stage0", fn.name, mid))
            order_seq += 1
            units.append((order_seq, w1, "stage1", fn.name, mid))
            order_seq += 1
        else:
            weight = sum(len(prog.live_nodes) for prog in fn.all_programs())
            units.append((order_seq, weight, "whole", fn.name, 0))
            order_seq += 1

    if shard_count > len(units):
        raise ValueError(
            f"shard_count ({shard_count}) exceeds work unit count ({len(units)})"
        )
    unit_order = sorted(range(len(units)), key=lambda i: (-units[i][1], units[i][0]))
    loads = [0] * shard_count
    buckets: list[list[int]] = [[] for _ in range(shard_count)]
    for idx in unit_order:
        target = min(range(shard_count), key=lambda s: (loads[s], s))
        buckets[target].append(idx)
        loads[target] += units[idx][1]

    def _slice_uses_scaled_bilinear(
        plan: _PreparedProgramPlan, slice_nodes: Sequence[Node]
    ) -> bool:
        absorbed = frozenset() if plan.fusion is None else plan.fusion.absorbed
        groups = {} if plan.fusion is None else plan.fusion.groups
        for node in slice_nodes:
            if node in absorbed:
                continue
            members = groups[node].members if node in groups else (node,)
            if any(m.op == "scaled_bilinear" for m in members):
                return True
        return False

    dim_args = ", ".join(shape_spec.dimensions)
    shards: list[str] = []
    for shard_idx, bucket in enumerate(buckets):
        shard_units = [units[i] for i in sorted(bucket)]
        shard_has_scaled = False
        kernels: list[str] = []
        body_lines: list[str] = []
        for _, _, kind, fn_name, mid in shard_units:
            fn, in_struct, out_struct, outputs, main_plan, spec_plans = (
                prepared_by_name[fn_name]
            )
            nodes = main_plan.nodes
            if kind == "stage0":
                if _slice_uses_scaled_bilinear(main_plan, nodes[:mid]):
                    shard_has_scaled = True
                slice_lines, _ = _emit_cuda_stage_slice(
                    main_plan, fn.name, shape_spec, kernels, 0, mid
                )
                body_lines += [
                    f"void _run_{fn.name}_stage0_cuda({shape_spec.dim_params()},",
                    f"    const {in_struct}& inputs, double* arena,",
                    "    cublasHandle_t handle, cudaStream_t stream, generativeqc::tensor::detail::CublasExecutionScope& cublas_scope) {",
                    "  (void)handle;",
                    "  (void)stream;",
                    "  (void)cublas_scope;",
                    *shape_spec.derived_decls(),
                    *slice_lines,
                    "}",
                ]
                continue
            if kind == "stage1":
                if _slice_uses_scaled_bilinear(main_plan, nodes[mid:]):
                    shard_has_scaled = True
                inputs = _ordered_inputs(fn.program)
                input_nodes = {
                    n.attrs["name"]: n for n in fn.program.live_nodes if n.op == "input"
                }
                input_checks = [
                    f'  if ({_spec_size(input_nodes[name].spec, shape_spec, checked=True)} && !inputs.{name}) throw std::invalid_argument("null AOT CUDA input {name}");'
                    for name in inputs
                ]
                slice_lines, names = _emit_cuda_stage_slice(
                    main_plan, fn.name, shape_spec, kernels, mid, len(nodes)
                )
                body_lines += [
                    f"void _run_{fn.name}_stage0_cuda({shape_spec.dim_params()},",
                    f"    const {in_struct}& inputs, double* arena,",
                    "    cublasHandle_t handle, cudaStream_t stream, generativeqc::tensor::detail::CublasExecutionScope& cublas_scope);",
                    f"{out_struct} run_{fn.name}_cuda({shape_spec.dim_params()},",
                    f"    const {in_struct}& inputs, double* arena, std::size_t arena_elements,",
                    "    cublasHandle_t handle, cudaStream_t stream, int* device_nonfinite_flag) {",
                    *shape_spec.runtime_check_stmts(),
                    *fn.runtime_check_stmts(),
                    *shape_spec.derived_decls(),
                    f"  const std::size_t required = {fn.name}_arena_elements({dim_args});",
                    '  if (required && !arena) throw std::invalid_argument("null AOT CUDA arena");',
                    '  if (arena_elements < required) throw std::length_error("AOT CUDA arena too small");',
                    '  if (!handle) throw std::invalid_argument("null cuBLAS handle");',
                    "  generativeqc::tensor::detail::CublasExecutionScope cublas_scope;",
                    "  (void)cublas_scope;",
                    *input_checks,
                    f"  _run_{fn.name}_stage0_cuda({dim_args}, inputs, arena, handle, stream, cublas_scope);",
                    *slice_lines,
                    "  if (device_nonfinite_flag) {",
                ]
                for out_node in fn.program.outputs.values():
                    out_sz = _spec_size(out_node.spec, shape_spec, checked=True)
                    body_lines.append(
                        f'    if ({out_sz}) {{ audit_finite_kernel<<<cuda_grid({out_sz}), 256, 0, stream>>>({names[out_node]}, {out_sz}, device_nonfinite_flag); check_cuda_call(cudaGetLastError(), "AOT CUDA audit"); }}'
                    )
                ret_fields = ", ".join(
                    names[fn.program.outputs[name]]
                    if name in fn.program.outputs
                    else "nullptr"
                    for name in outputs
                )
                body_lines += [
                    "  }",
                    f"  return {out_struct}{{{ret_fields}}};",
                    "}",
                ]
                continue

            if any(
                node.op == "scaled_bilinear"
                for prog in fn.all_programs()
                for node in _execution_nodes(prog)
            ):
                shard_has_scaled = True
            body_lines += [
                f"{out_struct} run_{fn.name}_cuda({shape_spec.dim_params()},",
                f"    const {in_struct}& inputs, double* arena, std::size_t arena_elements,",
                "    cublasHandle_t handle, cudaStream_t stream, int* device_nonfinite_flag) {",
                *shape_spec.runtime_check_stmts(),
                *fn.runtime_check_stmts(),
                *shape_spec.derived_decls(),
                f"  const std::size_t required = {fn.name}_arena_elements({dim_args});",
                '  if (required && !arena) throw std::invalid_argument("null AOT CUDA arena");',
                '  if (arena_elements < required) throw std::length_error("AOT CUDA arena too small");',
                '  if (!handle) throw std::invalid_argument("null cuBLAS handle");',
                "  generativeqc::tensor::detail::CublasExecutionScope cublas_scope;",
                "  (void)cublas_scope;",
            ]
            for spec in fn.specializations:
                s_plan = spec_plans[spec.suffix]
                body_lines.append(f"  if ({spec.condition}) {{")
                body_lines += _emit_cuda_program_body(
                    spec.program,
                    s_plan,
                    f"{fn.name}_{spec.suffix}",
                    out_struct,
                    outputs,
                    shape_spec,
                    kernels,
                    indent="  ",
                )
                body_lines.append("  }")
            body_lines += _emit_cuda_program_body(
                fn.program,
                main_plan,
                fn.name,
                out_struct,
                outputs,
                shape_spec,
                kernels,
            )
            body_lines.append("}")
        src_lines = [
            f"// {banner} (CUDA shard {shard_idx + 1}/{shard_count})",
            "#include <cmath>",
            "#include <mutex>",
            f'#include "{header_include}"',
            f"namespace {namespace} {{",
            *_emit_cuda_helpers(include_scaled_bilinear=shard_has_scaled),
            *kernels,
            *body_lines,
            f"}}  // namespace {namespace}",
        ]
        shards.append("\n".join(src_lines) + "\n")
    return "\n".join(header_lines) + "\n", tuple(shards)

