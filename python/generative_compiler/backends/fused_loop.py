"""Domain-agnostic composable elementwise map-reduce loop fusion compiler.

Lowers DAG pipelines of per-element scalar TensorIR stages (plus optional
stateless counter-based PRNG and warp/CTA tail reductions) into a single
fused CUDA / OpenMP C++17 kernel:

1. **Cross-Stage IR Substitution (Register Forwarding)**: Composes stages
   ``[stage_0, stage_1, ..., stage_{k-1}]`` by substituting intermediate outputs
   of stage ``s`` directly into inputs of stage ``s + 1`` in TensorIR,
   eliminating global memory round-trips and extra kernel launches.
2. **Whole-Pipeline Scalar IR Optimization**: Runs :func:`optimize` and
   :func:`prepare_for_backend(..., "scalar")` across the fused multi-stage DAG,
   followed by Sethi-Ullman minimum-register scheduling, FMA contraction,
   reciprocal CSE, and CUDA hardware ``sincos``/``sincosf`` pairing.
3. **Stateless Counter PRNG & Tail Reductions**: Supports optional SplitMix64 +
   Box-Muller normal variates (device counter pointer for zero-recapture CUDA
   Graphs) and fused warp/CTA reductions (``sum`` 1-scalar or 6-vector,
   ``max_pos``, and ``flag_nonzero``).
4. **Dual C++17 / CUDA Emission**: Emits zero-warning C++17/CUDA headers
   (``launch_<name>`` on CUDA + OpenMP ``eval_<name>`` on CPU) and standalone
   C-ABI shared libraries (``compile_fused_loop_bundle``).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import typing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from generative_compiler.backends.cpu.scalar_cpp import emit_scalar_cpp
from generative_compiler.common.cuda_target import (
    normalize_cuda_compile_architecture,
)
from generative_compiler.ir.ir import Node
from generative_compiler.ir.program import Program
from generative_compiler.low_ir.emit_cpp import emit_cpp_kernel
from generative_compiler.low_ir.emit_cuda import emit_cuda_kernel
from generative_compiler.low_ir.emit_hip import emit_hip_kernel
from generative_compiler.low_ir.ir import (
    AtomicAdd,
    BinaryOp,
    BufferParam,
    CastOp,
    Comment,
    Const,
    Expr,
    ForLoop,
    IfStmt,
    KernelFunc,
    KernelParam,
    Let,
    Load,
    LowIrModule,
    ScalarParam,
    Stmt,
    Store,
    Var,
    tensor_dtype_to_low_ir,
)
from generative_compiler.low_ir.lower_tensor import (
    _FUSABLE_POINTWISE_OPS,
    _lower_scalar_op,
)
from generative_compiler.low_ir.passes import optimize_module
from generative_compiler.low_ir.target_backend import (
    TargetCodegenArtifact,
    compile_low_ir_for_target,
)
from generative_compiler.low_ir.verify import verify_module
from generative_compiler.opt.optimize import optimize, prepare_for_backend

if typing.TYPE_CHECKING:
    from generative_compiler.low_ir.legalize import TargetCapabilities

BufferDType = typing.Literal["float64", "float32", "int32"]
ScalarDType = typing.Literal["float64", "float32", "int32", "uint64"]
BufferAccess = typing.Literal["readonly", "readwrite", "writeonly"]
ReductionKind = typing.Literal["sum", "max_pos", "flag_nonzero"]
LoopTarget = typing.Literal["cuda", "hip", "cpp"]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_CTYPE_MAP: dict[str, str] = {
    "float64": "double",
    "float32": "float",
    "int32": "int32_t",
    "uint64": "uint64_t",
}


def _validate_ident(name: str, label: str) -> str:
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid {label}: {name!r}")
    return name


def _buffer_var_names(name: str, components: int) -> tuple[str, ...]:
    if components == 1:
        return (name,)
    return tuple(f"{name}_{c}" for c in range(components))


@dataclass(frozen=True)
class BufferBinding:
    """Contiguous AoS per-element buffer ``buf[n_items * components]``."""

    name: str
    dtype: BufferDType = "float64"
    components: int = 1
    access: BufferAccess = "readonly"
    optional: bool = False
    use_ldg: bool = False

    def __post_init__(self) -> None:
        _validate_ident(self.name, "BufferBinding.name")
        if self.dtype not in ("float64", "float32", "int32"):
            raise ValueError(f"Unsupported buffer dtype: {self.dtype!r}")
        if self.components < 1 or self.components > 16:
            raise ValueError(
                f"BufferBinding.components must be in [1, 16], got {self.components}"
            )
        if self.access not in ("readonly", "readwrite", "writeonly"):
            raise ValueError(f"Unsupported buffer access: {self.access!r}")

    @property
    def var_names(self) -> tuple[str, ...]:
        """Scalar IR variable names corresponding to each buffer component."""
        return _buffer_var_names(self.name, self.components)


@dataclass(frozen=True)
class ScalarBinding:
    """Uniform scalar kernel parameter, with optional device-memory override."""

    name: str
    dtype: ScalarDType = "float64"
    device_override: bool = False

    def __post_init__(self) -> None:
        _validate_ident(self.name, "ScalarBinding.name")
        if self.dtype not in _CTYPE_MAP:
            raise ValueError(f"Unsupported scalar dtype: {self.dtype!r}")


@dataclass(frozen=True)
class CounterRngSpec:
    """Stateless SplitMix64 + Box-Muller Gaussian generator for counter-based PRNG."""

    seed_scalar: str = "rng_seed"
    counter_ptr: str = "rng_counter"
    num_normals: int = 3
    prefix: str = "rng_g"
    step_multiplier: int = 0x517CC1B727220A95
    item_multiplier: int = 0x9E3779B97F4A7C15
    fast_fp32: bool = True
    key_buffer: str | None = None
    key_offset: int = 0

    def __post_init__(self) -> None:
        _validate_ident(self.seed_scalar, "CounterRngSpec.seed_scalar")
        _validate_ident(self.counter_ptr, "CounterRngSpec.counter_ptr")
        _validate_ident(self.prefix, "CounterRngSpec.prefix")
        if self.key_buffer is not None:
            _validate_ident(self.key_buffer, "CounterRngSpec.key_buffer")
        if self.num_normals < 1 or self.num_normals > 8:
            raise ValueError(f"num_normals must be in [1, 8], got {self.num_normals}")

    @property
    def var_names(self) -> tuple[str, ...]:
        """IR input names injected by this counter PRNG."""
        return tuple(f"{self.prefix}{k}" for k in range(self.num_normals))


@dataclass(frozen=True)
class ReductionSpec:
    """Tail reduction emitted after per-element stage evaluation."""

    name: str
    kind: ReductionKind
    input_vars: tuple[str, ...]
    optional: bool = True

    def __post_init__(self) -> None:
        _validate_ident(self.name, "ReductionSpec.name")
        if self.kind == "sum" and len(self.input_vars) not in (1, 6):
            raise ValueError(
                f"sum reduction supports 1 or 6 components, got {len(self.input_vars)}"
            )
        if self.kind in ("max_pos", "flag_nonzero") and len(self.input_vars) != 1:
            raise ValueError(
                f"{self.kind} reduction requires exactly 1 input var, got {len(self.input_vars)}"
            )
        for v in self.input_vars:
            _validate_ident(v, "ReductionSpec.input_vars entry")


@dataclass(frozen=True)
class LoopStageSpec:
    """Single pure TensorIR per-element stage eligible for cross-stage fusion."""

    name: str
    program: Program
    buffers: tuple[BufferBinding, ...]
    scalars: tuple[ScalarBinding, ...] = ()
    rng: CounterRngSpec | None = None
    reductions: tuple[ReductionSpec, ...] = ()
    zero_on_tid0: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_ident(self.name, "LoopStageSpec.name")
        for z in self.zero_on_tid0:
            _validate_ident(z, "zero_on_tid0 name")


@dataclass(frozen=True)
class FusedLoopSpec:
    """Optimized multi-stage fused elementwise + reduction loop specification."""

    name: str
    stage_names: tuple[str, ...]
    fused_program: Program
    buffers: tuple[BufferBinding, ...]
    scalars: tuple[ScalarBinding, ...]
    rng: CounterRngSpec | None
    reductions: tuple[ReductionSpec, ...]
    zero_on_tid0: tuple[str, ...]
    live_inputs: tuple[str, ...]
    output_vars: tuple[str, ...]
    elided_buffers: frozenset[str]


@dataclass(frozen=True)
class FusedLoopArtifact:
    """AOT-compiled standalone C-ABI shared library artifact for fused loops."""

    out_dir: Path
    source_path: Path
    so_path: Path
    target: LoopTarget
    symbol_prefix: str
    specs: tuple[FusedLoopSpec, ...]
    sincos_fused_count: int


def _substitute_inputs_by_name(program: Program, by_name: dict[str, Node]) -> Program:
    """Substitute named scalar input nodes in ``program`` with upstream IR nodes."""
    if not by_name:
        return program
    memo: dict[Node, Node] = {}

    def clone(nd: Node) -> Node:
        if nd in memo:
            return memo[nd]
        if nd.op == "input":
            nm = str(nd.attrs["name"])
            if nm in by_name:
                memo[nd] = by_name[nm]
                return by_name[nm]
            memo[nd] = nd
            return nd
        new_inputs = tuple(clone(a) for a in nd.inputs)
        out = (
            nd
            if new_inputs == nd.inputs
            else Node(nd.op, new_inputs, nd.spec, nd.attributes)
        )
        memo[nd] = out
        return out

    return Program(
        {k: clone(v) for k, v in program.outputs.items()},
        provenance=program.provenance,
    )


def _merge_buffer_access(a: BufferAccess, b: BufferAccess) -> BufferAccess:
    if a == b:
        return a
    if a == "writeonly" and b in ("readonly", "readwrite"):
        return "writeonly"
    if a == "writeonly" and b == "writeonly":
        return "writeonly"
    return "readwrite"


def fuse_loop_stages(
    name: str,
    stages: typing.Sequence[LoopStageSpec],
    *,
    elide_stores: frozenset[str] = frozenset(),
) -> FusedLoopSpec:
    """Fuse a sequence of per-element :class:`LoopStageSpec` objects into one IR DAG.

    Outputs written by an earlier stage are substituted directly into matching
    inputs of downstream stages (register forwarding). Buffers listed in
    ``elide_stores`` have their global stores dropped when only consumed by
    downstream stages in registers.
    """
    _validate_ident(name, "FusedLoopSpec.name")
    if not stages:
        raise ValueError("stages must be non-empty")

    merged_buffers: dict[str, BufferBinding] = {}
    merged_scalars: dict[str, ScalarBinding] = {}
    merged_rng: CounterRngSpec | None = None
    merged_reductions: list[ReductionSpec] = []
    seen_red: set[str] = set()
    zero_ptrs: list[str] = []

    current_values: dict[str, Node] = {}
    all_written_vars: set[str] = set()
    reduction_vars: list[str] = []

    for st in stages:
        for buf in st.buffers:
            if buf.name in merged_buffers:
                prev = merged_buffers[buf.name]
                if prev.dtype != buf.dtype or prev.components != buf.components:
                    raise ValueError(
                        f"Incompatible buffer redeclaration for {buf.name!r}: {prev} vs {buf}"
                    )
                merged_buffers[buf.name] = BufferBinding(
                    name=buf.name,
                    dtype=prev.dtype,
                    components=prev.components,
                    access=_merge_buffer_access(prev.access, buf.access),
                    optional=prev.optional and buf.optional,
                    use_ldg=prev.use_ldg or buf.use_ldg,
                )
            else:
                merged_buffers[buf.name] = buf
        for sc in st.scalars:
            if sc.name in merged_scalars:
                prev_s = merged_scalars[sc.name]
                if prev_s.dtype != sc.dtype:
                    raise ValueError(f"Incompatible scalar dtype for {sc.name!r}")
                merged_scalars[sc.name] = ScalarBinding(
                    name=sc.name,
                    dtype=sc.dtype,
                    device_override=prev_s.device_override or sc.device_override,
                )
            else:
                merged_scalars[sc.name] = sc
        if st.rng is not None:
            if merged_rng is not None and merged_rng != st.rng:
                raise ValueError("Conflicting CounterRngSpec across fused stages")
            merged_rng = st.rng
        for z in st.zero_on_tid0:
            if z not in zero_ptrs:
                zero_ptrs.append(z)

        # Substitute upstream register values into this stage's TensorIR inputs.
        wired = _substitute_inputs_by_name(st.program, current_values)
        for out_k, out_nd in wired.outputs.items():
            current_values[out_k] = out_nd
            all_written_vars.add(out_k)

        for red in st.reductions:
            if red.name in seen_red:
                raise ValueError(f"Duplicate reduction name {red.name!r}")
            seen_red.add(red.name)
            merged_reductions.append(red)
            for rv in red.input_vars:
                if rv not in current_values:
                    raise ValueError(
                        f"Reduction {red.name!r} references missing output {rv!r}"
                    )
                if rv not in reduction_vars:
                    reduction_vars.append(rv)

    # Determine which buffer outputs actually need to be emitted (respecting elide_stores).
    final_outputs: dict[str, Node] = {}
    output_vars: list[str] = []
    for buf in merged_buffers.values():
        if buf.access in ("readwrite", "writeonly") and buf.name not in elide_stores:
            for vn in buf.var_names:
                if vn in current_values and vn not in final_outputs:
                    final_outputs[vn] = current_values[vn]
                    output_vars.append(vn)
    for rv in reduction_vars:
        if rv not in final_outputs:
            final_outputs[rv] = current_values[rv]
            output_vars.append(rv)

    if not final_outputs:
        raise ValueError(f"Fused loop {name!r} produces no outputs or reductions")

    fused_prog = prepare_for_backend(
        optimize(Program(final_outputs)),
        "scalar",
        allow_scalar_boolean=True,
        allow_scalar_where=True,
    )

    # Compute ordered live inputs actually referenced after whole-pipeline optimization.
    live_set = {
        str(nd.attrs["name"]) for nd in fused_prog.live_nodes if nd.op == "input"
    }
    ordered_candidates: list[str] = []
    for buf in merged_buffers.values():
        for vn in buf.var_names:
            if vn not in ordered_candidates:
                ordered_candidates.append(vn)
    for sc in merged_scalars.values():
        if sc.name not in ordered_candidates:
            ordered_candidates.append(sc.name)
    if merged_rng is not None:
        for gn in merged_rng.var_names:
            if gn not in ordered_candidates:
                ordered_candidates.append(gn)

    live_inputs = tuple(nm for nm in ordered_candidates if nm in live_set)
    unknown = sorted(live_set - set(live_inputs))
    if unknown:
        raise ValueError(f"Fused loop {name!r} references undeclared inputs: {unknown}")

    # Drop completely dead elided buffers that are neither read nor stored.
    final_buffers: list[BufferBinding] = []
    for buf in merged_buffers.values():
        reads_any = any(vn in live_set for vn in buf.var_names)
        writes_any = (
            buf.access in ("readwrite", "writeonly")
            and buf.name not in elide_stores
            and any(vn in final_outputs for vn in buf.var_names)
        )
        if not reads_any and not writes_any:
            continue
        if writes_any and not reads_any:
            eff_access: BufferAccess = "writeonly"
        elif reads_any and not writes_any:
            eff_access = "readonly"
        else:
            eff_access = "readwrite"
        final_buffers.append(
            BufferBinding(
                name=buf.name,
                dtype=buf.dtype,
                components=buf.components,
                access=eff_access,
                optional=buf.optional,
                use_ldg=buf.use_ldg,
            )
        )

    return FusedLoopSpec(
        name=name,
        stage_names=tuple(s.name for s in stages),
        fused_program=fused_prog,
        buffers=tuple(final_buffers),
        scalars=tuple(merged_scalars.values()),
        rng=merged_rng,
        reductions=tuple(merged_reductions),
        zero_on_tid0=tuple(zero_ptrs),
        live_inputs=live_inputs,
        output_vars=tuple(output_vars),
        elided_buffers=frozenset(elide_stores),
    )


def _emit_rng_helpers(*, target: LoopTarget | typing.Literal["dual"], ns: str) -> str:
    hd = (
        "GC_LOOP_HD"
        if target == "dual"
        else ("__device__ __forceinline__" if target in ("cuda", "hip") else "inline")
    )
    hd_def = (
        "#if defined(__CUDACC__) || defined(__HIPCC__)\n"
        "#define GC_LOOP_HD __host__ __device__ __forceinline__\n"
        "#else\n"
        "#define GC_LOOP_HD inline\n"
        "#endif\n"
        if target == "dual"
        else ""
    )
    hd_undef = "\n#undef GC_LOOP_HD\n" if target == "dual" else ""
    return f"""{hd_def}namespace {ns} {{

{hd} uint64_t splitmix64(uint64_t x) noexcept {{
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}}

{hd} double u01_f64(uint64_t h) noexcept {{
  return (static_cast<double>(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}}

{hd} float u01_f32(uint64_t h) noexcept {{
  const float v = (static_cast<float>(h >> 40) + 0.5f) * (1.0f / 16777216.0f);
  return v > 1e-7f ? v : 1e-7f;
}}

}}  // namespace {ns}
{hd_undef}"""


def _emit_rng_normals_code(
    rng: CounterRngSpec, *, target: LoopTarget, rng_ns: str, idx_var: str
) -> list[str]:
    is_gpu = target in ("cuda", "hip")
    is_hip = target == "hip"
    if rng.key_buffer is not None:
        if rng.key_offset == 0:
            item_key_expr = f"static_cast<uint64_t>({rng.key_buffer}[{idx_var}])"
        else:
            item_key_expr = f"static_cast<uint64_t>({rng.key_buffer}[{idx_var}] + ({rng.key_offset}))"
    else:
        item_key_expr = f"static_cast<uint64_t>({idx_var})"
    lines: list[str] = [
        f"    const uint64_t _rng_step = ({rng.counter_ptr} != nullptr) ? (*{rng.counter_ptr}) : 0ULL;",
        f"    const uint64_t _rng_sseed = ({rng.counter_ptr} != nullptr) ? ({rng.seed_scalar} ^ (_rng_step * {rng.step_multiplier}ULL)) : {rng.seed_scalar};",
        f"    const uint64_t _rng_base = _rng_sseed ^ ({item_key_expr} * {rng.item_multiplier}ULL);",
    ]
    n_pairs = (rng.num_normals + 1) // 2
    for p in range(n_pairs):
        u_a = 2 * p + 1
        u_b = 2 * p + 2
        g_even = 2 * p
        g_odd = 2 * p + 1
        if rng.fast_fp32:
            log_fn = ("logf" if is_hip else "__logf") if is_gpu else "std::log"
            sqrt_fn = "sqrtf" if is_gpu else "std::sqrt"
            fmax_fn = "fmaxf" if is_gpu else "std::fmax"
            lines.append(
                f"    const float _u{u_a} = {rng_ns}::u01_f32({rng_ns}::splitmix64(_rng_base + {u_a}ULL));"
            )
            lines.append(
                f"    const float _u{u_b} = (static_cast<float>({rng_ns}::splitmix64(_rng_base + {u_b}ULL) >> 40) + 0.5f) * (1.0f / 16777216.0f);"
            )
            lines.append(
                f"    const float _r{p} = {sqrt_fn}({fmax_fn}(-2.0f * {log_fn}(_u{u_a}), 0.0f));"
            )
            if g_odd < rng.num_normals:
                if is_gpu:
                    sc_fn = "sincosf" if is_hip else "__sincosf"
                    lines.append(
                        f"    float _s{p}, _c{p}; {sc_fn}(6.283185307179586f * _u{u_b}, &_s{p}, &_c{p});"
                    )
                else:
                    lines.append(
                        f"    const float _ang{p} = 6.283185307179586f * _u{u_b}; const float _c{p} = std::cos(_ang{p}); const float _s{p} = std::sin(_ang{p});"
                    )
                lines.append(
                    f"    const double {rng.prefix}{g_even} = static_cast<double>(_r{p} * _c{p});"
                )
                lines.append(
                    f"    const double {rng.prefix}{g_odd} = static_cast<double>(_r{p} * _s{p});"
                )
            else:
                cos_fn = ("cosf" if is_hip else "__cosf") if is_gpu else "std::cos"
                lines.append(
                    f"    const double {rng.prefix}{g_even} = static_cast<double>(_r{p} * {cos_fn}(6.283185307179586f * _u{u_b}));"
                )
        else:
            log_fn = "log" if is_gpu else "std::log"
            sqrt_fn = "sqrt" if is_gpu else "std::sqrt"
            lines.append(
                f"    const double _u{u_a} = {rng_ns}::u01_f64({rng_ns}::splitmix64(_rng_base + {u_a}ULL));"
            )
            lines.append(
                f"    const double _u{u_b} = {rng_ns}::u01_f64({rng_ns}::splitmix64(_rng_base + {u_b}ULL));"
            )
            lines.append(
                f"    const double _r{p} = {sqrt_fn}(-2.0 * {log_fn}(_u{u_a}));"
            )
            if g_odd < rng.num_normals:
                if is_gpu:
                    lines.append(
                        f"    double _s{p}, _c{p}; sincos(6.28318530717958647692 * _u{u_b}, &_s{p}, &_c{p});"
                    )
                else:
                    lines.append(
                        f"    const double _ang{p} = 6.28318530717958647692 * _u{u_b}; const double _c{p} = std::cos(_ang{p}); const double _s{p} = std::sin(_ang{p});"
                    )
                lines.append(f"    const double {rng.prefix}{g_even} = _r{p} * _c{p};")
                lines.append(f"    const double {rng.prefix}{g_odd} = _r{p} * _s{p};")
            else:
                cos_fn = "cos" if is_gpu else "std::cos"
                lines.append(
                    f"    const double {rng.prefix}{g_even} = _r{p} * {cos_fn}(6.28318530717958647692 * _u{u_b});"
                )
    return lines


def _build_param_list(
    spec: FusedLoopSpec, *, for_cuda: bool, header_mode: bool
) -> tuple[list[str], list[str]]:
    """Build C/C++ formal parameter list and forwarding argument list."""
    params: list[str] = ["int32_t n_items"]
    fwd: list[str] = ["n_items"]
    restrict = " __restrict__" if for_cuda else ""

    for sc in spec.scalars:
        ct = _CTYPE_MAP[sc.dtype]
        params.append(f"{ct} {sc.name}")
        fwd.append(sc.name)
        if sc.device_override:
            params.append(f"const {ct}*{restrict} d_{sc.name}")
            fwd.append(f"d_{sc.name}")

    if spec.rng is not None:
        params.append(f"uint64_t {spec.rng.seed_scalar}")
        fwd.append(spec.rng.seed_scalar)
        params.append(f"const uint64_t*{restrict} {spec.rng.counter_ptr}")
        fwd.append(spec.rng.counter_ptr)
        if spec.rng.key_buffer is not None:
            params.append(f"const int32_t*{restrict} {spec.rng.key_buffer}")
            fwd.append(spec.rng.key_buffer)

    for buf in spec.buffers:
        ct = _CTYPE_MAP[buf.dtype]
        const_q = "const " if buf.access == "readonly" else ""
        params.append(f"{const_q}{ct}*{restrict} {buf.name}")
        fwd.append(buf.name)

    for red in spec.reductions:
        out_ct = "int32_t" if red.kind == "flag_nonzero" else "double"
        params.append(f"{out_ct}*{restrict} {red.name}")
        fwd.append(red.name)

    for z in spec.zero_on_tid0:
        params.append(f"double*{restrict} {z}")
        fwd.append(z)

    if for_cuda and not header_mode:
        # C ABI stream pointer added separately on extern "C" wrapper.
        pass
    return params, fwd


def _emit_fused_loop_kernel(
    spec: FusedLoopSpec,
    *,
    target: LoopTarget,
    symbol_prefix: str,
    detail_ns: str = "gc_spatial_detail",
    rng_ns: str = "gc_loop_rng",
    block_threads: int = 256,
    header_mode: bool = False,
) -> tuple[str, int]:
    """Emit scalar IR evaluator + fused CUDA, HIP, or OpenMP C++17 loop kernel."""
    is_gpu = target in ("cuda", "hip")
    is_hip = target == "hip"
    scalar_target: typing.Literal["cuda", "cpp"] = "cuda" if is_gpu else "cpp"
    eval_fn = f"{symbol_prefix}_{spec.name}_eval_ir"
    scalar_src = emit_scalar_cpp(
        spec.fused_program,
        function_name=eval_fn,
        input_order=spec.live_inputs,
        output_order=spec.output_vars,
        scalar_type="double",
        target=scalar_target,
        schedule="min_register",
        fused_accumulation=True,
        caller_owned_checks=True,
        direct_scaled_bilinear=True,
        reciprocal_cse=True,
        inline_constants=True,
        prune_dead_locals=True,
        rational_power_lowering=True,
        fuse_sincos=is_gpu,
        allow_where=True,
    )
    sincos_count = scalar_src.count("sincosf(") + scalar_src.count("sincos(")

    # Build per-element load, IR call, and store lines.
    load_lines: list[str] = []
    live_in_set = set(spec.live_inputs)
    for buf in spec.buffers:
        if buf.access == "writeonly":
            continue
        needed = [(c, vn) for c, vn in enumerate(buf.var_names) if vn in live_in_set]
        if not needed:
            continue
        for c, vn in needed:
            idx_expr = f"{buf.components} * tid + {c}" if buf.components > 1 else "tid"
            if is_gpu and buf.use_ldg and buf.access == "readonly":
                raw = f"__ldg({buf.name} + {idx_expr})"
            else:
                raw = f"{buf.name}[{idx_expr}]"
            val_expr = raw if buf.dtype == "float64" else f"static_cast<double>({raw})"
            if buf.optional:
                load_lines.append(
                    f"    const double _in_{vn} = ({buf.name} != nullptr) ? ({val_expr}) : 0.0;"
                )
            else:
                load_lines.append(f"    const double _in_{vn} = {val_expr};")

    if spec.rng is not None:
        load_lines.extend(
            _emit_rng_normals_code(
                spec.rng, target=target, rng_ns=rng_ns, idx_var="tid"
            )
        )

    out_decl_lines = [f"    double _out_{ov} = 0.0;" for ov in spec.output_vars]
    buf_var_set = {vn for buf in spec.buffers for vn in buf.var_names}
    call_in_exprs = [
        f"_in_{nm}" if nm in buf_var_set else nm for nm in spec.live_inputs
    ]
    call_args = [*call_in_exprs, *(f"_out_{ov}" for ov in spec.output_vars)]
    ir_call = f"    {eval_fn}({', '.join(call_args)});"

    store_lines: list[str] = []
    out_set = set(spec.output_vars)
    for buf in spec.buffers:
        if buf.access == "readonly":
            continue
        writes = [(c, vn) for c, vn in enumerate(buf.var_names) if vn in out_set]
        if not writes:
            continue
        ct = _CTYPE_MAP[buf.dtype]
        indent = "      " if buf.optional else "    "
        if buf.optional:
            store_lines.append(f"    if ({buf.name} != nullptr) {{")
        for c, vn in writes:
            idx_expr = f"{buf.components} * tid + {c}" if buf.components > 1 else "tid"
            rhs = (
                f"_out_{vn}"
                if buf.dtype == "float64"
                else f"static_cast<{ct}>(_out_{vn})"
            )
            store_lines.append(f"{indent}{buf.name}[{idx_expr}] = {rhs};")
        if buf.optional:
            store_lines.append("    }")

    # Scalar device overrides.
    override_lines: list[str] = []
    for sc in spec.scalars:
        if sc.device_override:
            if is_gpu:
                override_lines.append(
                    f"  if (d_{sc.name} != nullptr) {sc.name} = __ldg(d_{sc.name});"
                )
            else:
                override_lines.append(
                    f"  if (d_{sc.name} != nullptr) {sc.name} = *d_{sc.name};"
                )

    c_sym = f"{symbol_prefix}_{spec.name}"
    params, fwd = _build_param_list(spec, for_cuda=is_gpu, header_mode=header_mode)

    if is_gpu:
        k_sym = f"{c_sym}_kernel"
        k_qual = "static __global__" if header_mode else "__global__"
        zero_lines = [
            f"  if (tid == 0 && {z} != nullptr) *{z} = 0.0;" for z in spec.zero_on_tid0
        ]
        red_decls: list[str] = []
        red_assigns: list[str] = []
        red_epilogue: list[str] = []
        for red in spec.reductions:
            if red.kind == "sum" and len(red.input_vars) == 1:
                rv = red.input_vars[0]
                red_decls.append(f"  double _red_{red.name} = 0.0;")
                red_assigns.append(f"    _red_{red.name} = _out_{rv};")
                red_epilogue.append(
                    f"  if ({red.name} != nullptr) {detail_ns}::reduce_scalar_cta(_red_{red.name}, {red.name});"
                )
            elif red.kind == "sum" and len(red.input_vars) == 6:
                comps = ", ".join(f"_red_{red.name}_{c} = 0.0" for c in range(6))
                red_decls.append(f"  double {comps};")
                for c, rv in enumerate(red.input_vars):
                    red_assigns.append(f"    _red_{red.name}_{c} = _out_{rv};")
                args6 = ", ".join(f"_red_{red.name}_{c}" for c in range(6))
                red_epilogue.append(
                    f"  if ({red.name} != nullptr) {detail_ns}::reduce_sym_tensor6_cta({args6}, {red.name});"
                )
            elif red.kind == "max_pos":
                rv = red.input_vars[0]
                red_decls.append(f"  double _red_{red.name} = 0.0;")
                red_assigns.append(f"    _red_{red.name} = _out_{rv};")
                red_epilogue.append(
                    f"  if ({red.name} != nullptr && _red_{red.name} > 0.0) {detail_ns}::atomic_max_pos_f64({red.name}, _red_{red.name});"
                )
            elif red.kind == "flag_nonzero":
                rv = red.input_vars[0]
                red_assigns.append(
                    f"    if ({red.name} != nullptr && _out_{rv} > 0.0) *{red.name} = 1;"
                )

        body = "\n".join(
            [
                "  const int32_t tid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                *zero_lines,
                *override_lines,
                *red_decls,
                "  if (tid < n_items) {",
                *load_lines,
                *out_decl_lines,
                ir_call,
                *store_lines,
                *red_assigns,
                "  }",
                *red_epilogue,
            ]
        )
        param_sig = ",\n    ".join(params)
        fwd_sig = ", ".join(fwd)
        if header_mode:
            err_t = "hipError_t" if is_hip else "cudaError_t"
            ok_v = "hipSuccess" if is_hip else "cudaSuccess"
            strm_t = "hipStream_t" if is_hip else "cudaStream_t"
            last_err = "hipGetLastError()" if is_hip else "cudaGetLastError()"
            launch_stmt = (
                f"  hipLaunchKernelGGL({k_sym}, dim3(grid), dim3({block_threads}), 0, stream, {fwd_sig});"
                if is_hip
                else f"  {k_sym}<<<grid, {block_threads}, 0, stream>>>({fwd_sig});"
            )
            wrapper = f"""inline {err_t} launch_{spec.name}(
    {param_sig},
    {strm_t} stream = nullptr) {{
  if (n_items <= 0) return {ok_v};
  const int32_t grid = (n_items + {block_threads - 1}) / {block_threads};
{launch_stmt}
  return {last_err};
}}"""
        elif is_hip:
            wrapper = f"""extern "C" int {c_sym}(
    {param_sig},
    void* stream_ptr) {{
  if (n_items <= 0) return 0;
  const int32_t grid = (n_items + {block_threads - 1}) / {block_threads};
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  hipLaunchKernelGGL({k_sym}, dim3(grid), dim3({block_threads}), 0, stream, {fwd_sig});
  return static_cast<int>(hipGetLastError());
}}"""
        else:
            wrapper = f"""extern "C" int {c_sym}(
    {param_sig},
    void* stream_ptr) {{
  if (n_items <= 0) return 0;
  const int32_t grid = (n_items + {block_threads - 1}) / {block_threads};
  cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
  {k_sym}<<<grid, {block_threads}, 0, stream>>>({fwd_sig});
  return static_cast<int>(cudaGetLastError());
}}"""
        kernel_src = f"""{k_qual} __launch_bounds__({block_threads}) void {k_sym}(
    {param_sig}) {{
{body}
}}

{wrapper}"""
    else:
        # Host C++17 (OpenMP-ready) loop.
        zero_lines = [f"  if ({z} != nullptr) *{z} = 0.0;" for z in spec.zero_on_tid0]
        acc_decls: list[str] = []
        acc_updates: list[str] = []
        acc_commits: list[str] = []
        for red in spec.reductions:
            if red.kind == "sum" and len(red.input_vars) == 1:
                rv = red.input_vars[0]
                acc_decls.append(f"  double _acc_{red.name} = 0.0;")
                acc_updates.append(f"    _acc_{red.name} += _out_{rv};")
                acc_commits.append(
                    f"  if ({red.name} != nullptr) *{red.name} += _acc_{red.name};"
                )
            elif red.kind == "sum" and len(red.input_vars) == 6:
                acc_decls.append(
                    f"  double _acc_{red.name}[6] = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};"
                )
                for c, rv in enumerate(red.input_vars):
                    acc_updates.append(f"    _acc_{red.name}[{c}] += _out_{rv};")
                acc_commits.append(
                    f"  if ({red.name} != nullptr) {{ for (int _c = 0; _c < 6; ++_c) {red.name}[_c] += _acc_{red.name}[_c]; }}"
                )
            elif red.kind == "max_pos":
                rv = red.input_vars[0]
                acc_decls.append(f"  double _acc_{red.name} = 0.0;")
                acc_updates.append(
                    f"    if (_out_{rv} > _acc_{red.name}) _acc_{red.name} = _out_{rv};"
                )
                acc_commits.append(
                    f"  if ({red.name} != nullptr && _acc_{red.name} > *{red.name}) *{red.name} = _acc_{red.name};"
                )
            elif red.kind == "flag_nonzero":
                rv = red.input_vars[0]
                acc_decls.append(f"  int32_t _acc_{red.name} = 0;")
                acc_updates.append(f"    if (_out_{rv} > 0.0) _acc_{red.name} = 1;")
                acc_commits.append(
                    f"  if ({red.name} != nullptr && _acc_{red.name} != 0) *{red.name} = 1;"
                )

        param_sig = ",\n    ".join(params)
        fn_head = (
            f"inline int eval_{spec.name}(\n    {param_sig}) noexcept"
            if header_mode
            else f'extern "C" int {c_sym}(\n    {param_sig},\n    void* stream_ptr)'
        )
        unused_stream = "" if header_mode else "  (void)stream_ptr;\n"
        body = "\n".join(
            [
                *zero_lines,
                "  if (n_items <= 0) return 0;",
                *override_lines,
                *acc_decls,
                "  for (int32_t tid = 0; tid < n_items; ++tid) {",
                *load_lines,
                *out_decl_lines,
                ir_call,
                *store_lines,
                *acc_updates,
                "  }",
                *acc_commits,
                "  return 0;",
            ]
        )
        kernel_src = f"""{fn_head} {{
{unused_stream}{body}
}}"""

    return scalar_src + "\n" + kernel_src + "\n", sincos_count


def can_lower_fused_loop_to_low_ir(spec: FusedLoopSpec) -> bool:
    """Return ``True`` iff ``spec`` can be lowered into pure-AST ``low_ir``."""
    if spec.rng is not None:
        return False
    if spec.zero_on_tid0:
        return False
    if any(sc.device_override for sc in spec.scalars):
        return False
    if any(buf.optional for buf in spec.buffers):
        return False
    if any(red.kind not in ("sum", "flag_nonzero") for red in spec.reductions):
        return False
    for nd in spec.fused_program.live_nodes:
        if nd.spec.shape != ():
            return False
        if nd.op != "input" and nd.op not in _FUSABLE_POINTWISE_OPS:
            return False
        try:
            tensor_dtype_to_low_ir(nd.spec.dtype)
        except ValueError:
            return False
    return True


def lower_fused_loop_to_low_ir(
    spec: FusedLoopSpec,
    *,
    symbol_prefix: str = "gc_loop",
    block_threads: int = 256,
    verify: bool = True,
    optimize: bool = True,
) -> LowIrModule:
    """Lower an eligible :class:`FusedLoopSpec` into a verified, optimized ``LowIrModule``.

    Translates the fused scalar TensorIR DAG, AoS buffer loads/stores, uniform
    scalar parameters, and optional ``sum`` / ``flag_nonzero`` tail reductions
    into a pure-AST ``low_ir`` :class:`~generative_compiler.low_ir.ir.KernelFunc`
    with zero ``RawStmt`` nodes, portable across CUDA, HIP, Metal, CPU C++17,
    and WebGPU WGSL.
    """
    _validate_ident(symbol_prefix, "symbol_prefix")
    if block_threads <= 0:
        raise ValueError(f"block_threads must be positive, got {block_threads}")
    if spec.rng is not None:
        raise ValueError(
            f"FusedLoopSpec {spec.name!r} uses CounterRngSpec, which is not yet supported by low_ir lowering"
        )
    if spec.zero_on_tid0:
        raise ValueError(
            f"FusedLoopSpec {spec.name!r} uses zero_on_tid0 nullable pointers, unsupported by low_ir lowering"
        )
    if any(sc.device_override for sc in spec.scalars):
        raise ValueError(
            f"FusedLoopSpec {spec.name!r} uses nullable scalar device_override, unsupported by low_ir lowering"
        )
    if any(buf.optional for buf in spec.buffers):
        raise ValueError(
            f"FusedLoopSpec {spec.name!r} uses optional nullable buffers, unsupported by low_ir lowering"
        )
    if any(red.kind not in ("sum", "flag_nonzero") for red in spec.reductions):
        raise ValueError(
            f"FusedLoopSpec {spec.name!r} uses unsupported reduction kind for low_ir lowering"
        )

    params: list[KernelParam] = [ScalarParam("n_items", "i32")]
    for sc in spec.scalars:
        params.append(ScalarParam(sc.name, tensor_dtype_to_low_ir(sc.dtype)))
    for buf in spec.buffers:
        params.append(
            BufferParam(
                buf.name,
                tensor_dtype_to_low_ir(buf.dtype),
                readonly=(buf.access == "readonly"),
            )
        )
    for red in spec.reductions:
        red_dt: typing.Literal["i32", "f64"] = (
            "i32" if red.kind == "flag_nonzero" else "f64"
        )
        params.append(BufferParam(red.name, red_dt, readonly=False))

    tid_v = Var("tid", "i32")
    loop_stmts: list[Stmt] = []
    live_in_set = set(spec.live_inputs)
    input_exprs: dict[str, Expr] = {}

    for buf in spec.buffers:
        if buf.access == "writeonly":
            continue
        buf_dt = tensor_dtype_to_low_ir(buf.dtype)
        use_ro = buf.use_ldg and buf.access == "readonly"
        for c, vn in enumerate(buf.var_names):
            if vn not in live_in_set:
                continue
            idx_e: Expr = (
                BinaryOp(
                    "+",
                    BinaryOp("*", Const(buf.components, "i32"), tid_v, "i32"),
                    Const(c, "i32"),
                    "i32",
                )
                if buf.components > 1
                else tid_v
            )
            raw_ld: Expr = Load(buf.name, idx_e, buf_dt, readonly_cache=use_ro)
            val_e: Expr = raw_ld if buf_dt == "f64" else CastOp(raw_ld, "f64")
            let_nm = f"_in_{vn}"
            loop_stmts.append(Let(let_nm, "f64", val_e))
            input_exprs[vn] = Var(let_nm, "f64")

    for sc in spec.scalars:
        sc_dt = tensor_dtype_to_low_ir(sc.dtype)
        sc_v: Expr = Var(sc.name, sc_dt)
        input_exprs[sc.name] = sc_v if sc_dt == "f64" else CastOp(sc_v, "f64")

    tmp_counter = 0

    def _next_tmp(pfx: str) -> str:
        nonlocal tmp_counter
        tmp_counter += 1
        return f"_{pfx}_{tmp_counter}"

    node_exprs: dict[Node, Expr] = {}
    for nd_idx, nd in enumerate(spec.fused_program.live_nodes):
        if nd.spec.shape != ():
            raise ValueError(
                f"FusedLoopSpec {spec.name!r} contains non-scalar node {nd.op!r} with shape {nd.spec.shape}"
            )
        dt = tensor_dtype_to_low_ir(nd.spec.dtype)
        if nd.op == "input":
            in_name = str(nd.attrs["name"])
            if in_name not in input_exprs:
                raise ValueError(
                    f"FusedLoopSpec {spec.name!r} references undeclared input {in_name!r}"
                )
            base_e = input_exprs[in_name]
            node_exprs[nd] = base_e if base_e.dtype == dt else CastOp(base_e, dt)
        elif nd.op == "constant":
            v0 = nd.attrs["values"][0]
            if dt == "bool":
                node_exprs[nd] = Const(bool(v0), "bool")
            else:
                val = Fraction(*v0) if isinstance(v0, tuple) else v0
                node_exprs[nd] = Const(val, dt)
        else:
            if nd.op not in _FUSABLE_POINTWISE_OPS:
                raise ValueError(
                    f"FusedLoopSpec {spec.name!r} uses unsupported op {nd.op!r} for low_ir lowering"
                )
            arg_vals = [node_exprs[inp] for inp in nd.inputs]
            computed = _lower_scalar_op(nd, arg_vals, dt, loop_stmts, _next_tmp)
            let_nm = f"_ir_{nd_idx}"
            loop_stmts.append(Let(let_nm, dt, computed))
            node_exprs[nd] = Var(let_nm, dt)

    out_set = set(spec.output_vars)
    for ov in spec.output_vars:
        out_nd = spec.fused_program.outputs[ov]
        ov_e = node_exprs[out_nd]
        ov_f64 = ov_e if ov_e.dtype == "f64" else CastOp(ov_e, "f64")
        loop_stmts.append(Let(f"_out_{ov}", "f64", ov_f64))

    for buf in spec.buffers:
        if buf.access == "readonly":
            continue
        buf_dt = tensor_dtype_to_low_ir(buf.dtype)
        for c, vn in enumerate(buf.var_names):
            if vn not in out_set:
                continue
            idx_e = (
                BinaryOp(
                    "+",
                    BinaryOp("*", Const(buf.components, "i32"), tid_v, "i32"),
                    Const(c, "i32"),
                    "i32",
                )
                if buf.components > 1
                else tid_v
            )
            ov_v = Var(f"_out_{vn}", "f64")
            rhs_e: Expr = ov_v if buf_dt == "f64" else CastOp(ov_v, buf_dt)
            loop_stmts.append(Store(buf.name, idx_e, rhs_e))

    for red in spec.reductions:
        if red.kind == "flag_nonzero":
            rv = red.input_vars[0]
            loop_stmts.append(
                IfStmt(
                    BinaryOp(">", Var(f"_out_{rv}", "f64"), Const(0.0, "f64"), "bool"),
                    (Store(red.name, Const(0, "i32"), Const(1, "i32")),),
                )
            )
        else:
            for c, rv in enumerate(red.input_vars):
                loop_stmts.append(
                    AtomicAdd(red.name, Const(c, "i32"), Var(f"_out_{rv}", "f64"))
                )

    k_name = f"{symbol_prefix}_{spec.name}_lowir_kernel"
    kernel = KernelFunc(
        name=k_name,
        params=tuple(params),
        body=(
            Comment(
                f"low_ir lowered fused loop {spec.name!r} "
                f"(stages={', '.join(spec.stage_names)})"
            ),
            ForLoop(
                var="tid",
                start=Const(0, "i32"),
                stop=Var("n_items", "i32"),
                step=Const(1, "i32"),
                var_dtype="i32",
                body=tuple(loop_stmts),
                parallel="grid_stride",
            ),
        ),
        launch_bounds=(block_threads, 2 if block_threads <= 512 else 1),
        workgroup_size=(block_threads, 1, 1),
        doc=f"Fused loop {spec.name} lowered via low_ir",
    )

    mod = LowIrModule(
        kernels=(kernel,),
        metadata=(
            ("fused_loop", spec.name),
            ("stages", ",".join(spec.stage_names)),
        ),
    )
    if optimize:
        mod, _ = optimize_module(mod)
    if verify:
        verify_module(mod)
    return mod


def lower_fused_loops_to_low_ir_module(
    specs: typing.Sequence[FusedLoopSpec],
    *,
    symbol_prefix: str = "gc_loop",
    block_threads: int = 256,
    verify: bool = True,
    optimize: bool = True,
) -> LowIrModule:
    """Lower a sequence of eligible :class:`FusedLoopSpec` objects into one ``LowIrModule``."""
    _validate_ident(symbol_prefix, "symbol_prefix")
    if not specs:
        raise ValueError("specs must be non-empty")
    seen: set[str] = set()
    kernels: list[KernelFunc] = []
    for sp in specs:
        if sp.name in seen:
            raise ValueError(f"Duplicate FusedLoopSpec name: {sp.name!r}")
        seen.add(sp.name)
        sub_mod = lower_fused_loop_to_low_ir(
            sp,
            symbol_prefix=symbol_prefix,
            block_threads=block_threads,
            verify=False,
            optimize=False,
        )
        kernels.extend(sub_mod.kernels)
    mod = LowIrModule(
        kernels=tuple(kernels),
        metadata=(
            ("fused_loops", ",".join(sp.name for sp in specs)),
            ("symbol_prefix", symbol_prefix),
        ),
    )
    if optimize:
        mod, _ = optimize_module(mod)
    if verify:
        verify_module(mod)
    return mod


def emit_fused_loop_for_target(
    specs: typing.Sequence[FusedLoopSpec],
    target_name: str,
    *,
    capabilities: TargetCapabilities | None = None,
    symbol_prefix: str = "gc_loop",
    block_threads: int = 256,
    optimize: bool = True,
    verify: bool = True,
    emit_launch_wrappers: bool = False,
) -> TargetCodegenArtifact:
    """Compile eligible :class:`FusedLoopSpec` objects for any registered ``low_ir`` target.

    Supports all built-in targets (``"cuda"``, ``"hip"``, ``"metal"``, ``"cpp"``,
    ``"wgsl"``) as well as any custom plugin registered via
    :func:`~generative_compiler.low_ir.target_backend.register_target_backend`.
    """
    mod = lower_fused_loops_to_low_ir_module(
        specs,
        symbol_prefix=symbol_prefix,
        block_threads=block_threads,
        verify=False,
        optimize=False,
    )
    return compile_low_ir_for_target(
        mod,
        target_name,
        capabilities=capabilities,
        optimize=optimize,
        verify=verify,
        emit_launch_wrappers=emit_launch_wrappers,
    )


def _emit_fused_loop_low_ir_kernel(
    spec: FusedLoopSpec,
    *,
    target: LoopTarget,
    symbol_prefix: str,
    block_threads: int = 256,
) -> tuple[str, int]:
    """Emit a C-ABI CUDA, HIP, or C++17 fused loop via ``lower_fused_loop_to_low_ir``."""
    mod = lower_fused_loop_to_low_ir(
        spec,
        symbol_prefix=symbol_prefix,
        block_threads=block_threads,
    )
    kernel = mod.kernels[0]
    is_cuda = target == "cuda"
    is_hip = target == "hip"
    c_sym = f"{symbol_prefix}_{spec.name}"
    params, fwd = _build_param_list(
        spec, for_cuda=(is_cuda or is_hip), header_mode=False
    )
    param_sig = ",\n    ".join(params)
    fwd_sig = ", ".join(fwd)

    if is_cuda:
        k_src = emit_cuda_kernel(kernel, emit_launch_wrapper=False)
        wrapper = f"""extern "C" int {c_sym}(
    {param_sig},
    void* stream_ptr) {{
  if (n_items <= 0) return 0;
  const int32_t grid = (n_items + {block_threads - 1}) / {block_threads};
  cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
  {kernel.name}<<<grid, {block_threads}, 0, stream>>>({fwd_sig});
  return static_cast<int>(cudaGetLastError());
}}
"""
    elif is_hip:
        k_src = emit_hip_kernel(kernel, emit_launch_wrapper=False)
        wrapper = f"""extern "C" int {c_sym}(
    {param_sig},
    void* stream_ptr) {{
  if (n_items <= 0) return 0;
  const int32_t grid = (n_items + {block_threads - 1}) / {block_threads};
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  hipLaunchKernelGGL({kernel.name}, dim3(grid), dim3({block_threads}), 0, stream, {fwd_sig});
  return static_cast<int>(hipGetLastError());
}}
"""
    else:
        k_src = emit_cpp_kernel(kernel, extern_c=False, enable_openmp=False)
        wrapper = f"""extern "C" int {c_sym}(
    {param_sig},
    void* stream_ptr) {{
  (void)stream_ptr;
  if (n_items <= 0) return 0;
  {kernel.name}({fwd_sig});
  return 0;
}}
"""
    full_src = k_src + "\n" + wrapper
    sincos_count = full_src.count("sincosf(") + full_src.count("sincos(")
    return full_src, sincos_count


def emit_fused_loop_source(
    specs: typing.Sequence[FusedLoopSpec],
    *,
    target: LoopTarget = "cuda",
    symbol_prefix: str = "gc_loop",
    block_threads: int = 256,
    use_low_ir: bool | typing.Literal["auto"] = False,
) -> tuple[str, int]:
    """Emit standalone C-ABI CUDA or C++17 source for fused map-reduce loops.

    When ``use_low_ir=True``, every spec is lowered through
    :func:`lower_fused_loop_to_low_ir` (raising ``ValueError`` if ineligible).
    When ``use_low_ir="auto"``, eligible specs lower through ``low_ir`` while
    specs using nullable overrides, counter PRNG, or CTA max/flag reductions
    fall back to the legacy emitter.
    """
    _validate_ident(symbol_prefix, "symbol_prefix")
    if use_low_ir not in (False, True, "auto"):
        raise ValueError(
            f"use_low_ir must be False, True, or 'auto', got {use_low_ir!r}"
        )
    if not specs:
        raise ValueError("specs must be non-empty")
    seen: set[str] = set()
    for sp in specs:
        if sp.name in seen:
            raise ValueError(f"Duplicate FusedLoopSpec name: {sp.name!r}")
        seen.add(sp.name)

    use_low_ir_flags = [
        (use_low_ir is True)
        or (use_low_ir == "auto" and can_lower_fused_loop_to_low_ir(sp))
        for sp in specs
    ]
    needs_rng = any(
        sp.rng is not None and not flag
        for sp, flag in zip(specs, use_low_ir_flags, strict=True)
    )
    extra_cpp_headers = (
        "#include <cstdlib>\n#include <limits>\n"
        if target == "cpp" and any(use_low_ir_flags)
        else ""
    )
    from generative_compiler.tensor._cuda_spatial_prelude import emit_spatial_prelude

    parts = [
        "// AUTO-GENERATED BY generative-compiler (tensor.fused_loop)\n"
        "// Domain-agnostic fused elementwise + reduction loops lowered from TensorIR.\n"
        + emit_spatial_prelude(target=target, detail_namespace="gc_spatial_detail")
        + extra_cpp_headers
    ]
    if needs_rng:
        parts.append(_emit_rng_helpers(target=target, ns="gc_loop_rng"))

    total_sincos = 0
    for sp, use_li in zip(specs, use_low_ir_flags, strict=True):
        if use_li:
            code, n_sc = _emit_fused_loop_low_ir_kernel(
                sp,
                target=target,
                symbol_prefix=symbol_prefix,
                block_threads=block_threads,
            )
        else:
            code, n_sc = _emit_fused_loop_kernel(
                sp,
                target=target,
                symbol_prefix=symbol_prefix,
                block_threads=block_threads,
            )
        parts.append(code)
        total_sincos += n_sc
    return "\n".join(parts), total_sincos


def emit_fused_loop_header(
    specs: typing.Sequence[FusedLoopSpec],
    *,
    namespace: str = "gc_loops",
    symbol_prefix: str = "gc_loop",
    block_threads: int = 256,
    device_target: typing.Literal["cuda", "hip", "dual_gpu"] = "dual_gpu",
) -> tuple[str, int]:
    """Emit a self-contained C++17 / CUDA / HIP header for fused map-reduce loops.

    Parameters
    ----------
    device_target:
        - ``"dual_gpu"`` (default): Emits both ``#ifdef __CUDACC__`` and
          ``#ifdef __HIPCC__`` device sections alongside unconditional C++17 host
          evaluators so a single header builds on CUDA, ROCm HIP, and CPU-only hosts.
        - ``"cuda"``: Emits CUDA + C++17 sections only.
        - ``"hip"``: Emits ROCm HIP + C++17 sections only.
    """
    _validate_ident(symbol_prefix, "symbol_prefix")
    if device_target not in ("cuda", "hip", "dual_gpu"):
        raise ValueError(
            f"device_target must be 'cuda', 'hip', or 'dual_gpu', got {device_target!r}"
        )
    ns_parts = [p for p in namespace.split("::") if p]
    if not ns_parts or any(not _IDENT_RE.match(p) for p in ns_parts):
        raise ValueError(f"Invalid C++ namespace: {namespace!r}")
    if not specs:
        raise ValueError("specs must be non-empty")
    seen: set[str] = set()
    for sp in specs:
        if sp.name in seen:
            raise ValueError(f"Duplicate FusedLoopSpec name: {sp.name!r}")
        seen.add(sp.name)

    ns_open = "\n".join(f"namespace {p} {{" for p in ns_parts)
    ns_close = "\n".join(f"}}  // namespace {p}" for p in reversed(ns_parts))
    needs_rng = any(sp.rng is not None for sp in specs)

    cuda_blocks: list[str] = []
    hip_blocks: list[str] = []
    cpu_blocks: list[str] = []
    total_sincos = 0
    for sp in specs:
        if device_target in ("cuda", "dual_gpu"):
            cu_code, n_sc = _emit_fused_loop_kernel(
                sp,
                target="cuda",
                symbol_prefix=f"{symbol_prefix}_cu",
                block_threads=block_threads,
                header_mode=True,
            )
            cuda_blocks.append(cu_code)
            total_sincos += n_sc
        if device_target in ("hip", "dual_gpu"):
            hip_code, n_sc_h = _emit_fused_loop_kernel(
                sp,
                target="hip",
                symbol_prefix=f"{symbol_prefix}_hip",
                block_threads=block_threads,
                header_mode=True,
            )
            hip_blocks.append(hip_code)
            if device_target == "hip":
                total_sincos += n_sc_h
        cpu_code, _ = _emit_fused_loop_kernel(
            sp,
            target="cpp",
            symbol_prefix=f"{symbol_prefix}_cpu",
            block_threads=block_threads,
            header_mode=True,
        )
        cpu_blocks.append(cpu_code)

    from generative_compiler.tensor._cuda_spatial_prelude import emit_spatial_prelude

    prelude = emit_spatial_prelude(
        target="dual",
        detail_namespace="gc_spatial_detail",
        include_headers=False,
    )
    rng_hdr = _emit_rng_helpers(target="dual", ns="gc_loop_rng") if needs_rng else ""

    gpu_hdr_include = (
        "#if defined(__HIPCC__)\n"
        "#include <hip/hip_runtime.h>\n"
        "#elif defined(__CUDACC__)\n"
        "#include <cuda_runtime.h>\n"
        "#endif\n\n"
    )
    gpu_sections: list[str] = []
    if hip_blocks:
        gpu_sections.append(
            "#if defined(__HIPCC__)\n" + "\n".join(hip_blocks) + "\n#endif\n"
        )
    if cuda_blocks:
        guard = (
            "#if defined(__CUDACC__) && !defined(__HIPCC__)\n"
            if hip_blocks
            else "#ifdef __CUDACC__\n"
        )
        gpu_sections.append(guard + "\n".join(cuda_blocks) + "\n#endif\n")

    header = (
        "// AUTO-GENERATED BY generative-compiler (tensor.fused_loop)\n"
        "// Domain-agnostic C++17 / CUDA / HIP fused elementwise + reduction loops from TensorIR.\n"
        "#pragma once\n\n"
        "#include <cmath>\n"
        "#include <cstdint>\n"
        f"{gpu_hdr_include}"
        f"{ns_open}\n\n"
        f"{prelude}\n"
        f"{rng_hdr}\n"
        + "\n".join(gpu_sections)
        + "\n"
        + "\n".join(cpu_blocks)
        + f"\n\n{ns_close}\n"
    )
    return header, total_sincos


def _select_compiler_launcher() -> list[str]:
    for tool in ("sccache", "ccache"):
        resolved = shutil.which(tool)
        if resolved is None:
            continue
        probe = subprocess.run(
            [resolved, "--version"], capture_output=True, text=True, check=False
        )
        if probe.returncode == 0:
            return [resolved]
    return []


def compile_fused_loop_bundle(
    specs: typing.Sequence[FusedLoopSpec],
    out_dir: str | Path,
    *,
    target: LoopTarget = "cuda",
    symbol_prefix: str = "gc_loop",
    cuda_archs: typing.Sequence[str] = ("89", "90-virtual"),
    nvcc: str = "nvcc",
    cxx: str = "g++",
    block_threads: int = 256,
    use_low_ir: bool | typing.Literal["auto"] = False,
) -> FusedLoopArtifact:
    """AOT-compile fused map-reduce loops into a standalone C-ABI shared library."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    src, n_sc = emit_fused_loop_source(
        specs,
        target=target,
        symbol_prefix=symbol_prefix,
        block_threads=block_threads,
        use_low_ir=use_low_ir,
    )
    ext = ".cu" if target == "cuda" else ".cpp"
    src_path = target_dir / f"{symbol_prefix}{ext}"
    so_path = target_dir / f"{symbol_prefix}.so"
    src_path.write_text(src, encoding="utf-8")

    launcher = _select_compiler_launcher()
    if target == "cuda":
        nvcc_bin = shutil.which(nvcc) or nvcc
        gencode_flags: list[str] = []
        for raw_arch in cuda_archs:
            if raw_arch.endswith("-virtual"):
                num = raw_arch.removesuffix("-virtual").removeprefix("sm_")
                gencode_flags.extend(
                    ["-gencode", f"arch=compute_{num},code=compute_{num}"]
                )
            else:
                norm = normalize_cuda_compile_architecture(raw_arch)
                num = norm.removesuffix("-real").removesuffix("-virtual")
                gencode_flags.extend(["-gencode", f"arch=compute_{num},code=sm_{num}"])
        cmd = [
            *launcher,
            nvcc_bin,
            "-O3",
            "-std=c++17",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            *gencode_flags,
            "-o",
            str(so_path),
            str(src_path),
        ]
    else:
        cxx_bin = shutil.which(cxx) or cxx
        cmd = [
            *launcher,
            cxx_bin,
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-o",
            str(so_path),
            str(src_path),
            "-lm",
        ]

    proc = subprocess.run(
        cmd, capture_output=True, text=True, check=False, env=os.environ.copy()
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{target} compilation failed for {src_path} (rc={proc.returncode}):\n"
            f"{proc.stderr or proc.stdout}"
        )
    return FusedLoopArtifact(
        out_dir=target_dir,
        source_path=src_path,
        so_path=so_path,
        target=target,
        symbol_prefix=symbol_prefix,
        specs=tuple(specs),
        sincos_fused_count=n_sc,
    )


__all__ = [
    "BufferAccess",
    "BufferBinding",
    "BufferDType",
    "CounterRngSpec",
    "FusedLoopArtifact",
    "FusedLoopSpec",
    "LoopStageSpec",
    "LoopTarget",
    "ReductionKind",
    "ReductionSpec",
    "ScalarBinding",
    "ScalarDType",
    "can_lower_fused_loop_to_low_ir",
    "compile_fused_loop_bundle",
    "emit_fused_loop_for_target",
    "emit_fused_loop_header",
    "emit_fused_loop_source",
    "fuse_loop_stages",
    "lower_fused_loop_to_low_ir",
    "lower_fused_loops_to_low_ir_module",
]
