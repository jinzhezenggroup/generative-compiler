"""Pluggable hardware target backend protocol, registry, and unified compiler driver.

Allows any hardware architecture (GPU, CPU, NPU, WebGPU, or custom accelerator)
to plug into ``generative_compiler.low_ir`` by implementing the thin
:class:`TargetBackend` protocol and registering via
:func:`register_target_backend`.

The unified driver :func:`compile_low_ir_for_target` executes the full
hardware-independent + capability-legalized pipeline in one call:

    LowIrModule
        -> verify_module (pre-opt)
        -> optimize_module (FMA / LICM / CSE / DCE)
        -> backend.legalize_kernel (capability-driven IR-to-IR lowering)
        -> verify_module (post-legalization, enforcing max_shared_bytes)
        -> backend.emit_module -> TargetCodegenArtifact

Five built-in targets are registered by default: ``"cuda"``, ``"cpp"``,
``"wgsl"``, ``"hip"``, and ``"metal"``.

This module is strictly stdlib-only (no NumPy, PyTorch, JAX, or GPU runtime).
"""

from __future__ import annotations

import re
import typing
from dataclasses import dataclass, replace

from .emit_cpp import emit_cpp_kernel, emit_cpp_module
from .emit_cuda import emit_cuda_kernel, emit_cuda_module
from .emit_hip import (
    AMD_MI300X_CAPABILITIES,
    AMD_RDNA3_CAPABILITIES,
    emit_hip_kernel,
    emit_hip_module,
)
from .emit_metal import (
    APPLE_M3_CAPABILITIES,
    APPLE_M3_DF64_CAPABILITIES,
    emit_metal_host_launcher,
    emit_metal_kernel,
    emit_metal_module,
)
from .emit_wgsl import emit_wgsl_kernel, emit_wgsl_module
from .legalize import (
    LegalizationReport,
    TargetCapabilities,
    legalize_kernel_for_capabilities,
    prefers_destination_centric_csr,
)
from .mma import MMA_CUDA_SM80_BF16, MMA_CUDA_SM80_F16, MMA_CUDA_SM80_TF32
from .passes import optimize_module
from .verify import LowIrKernelStats, verify_module

if typing.TYPE_CHECKING:
    from .ir import KernelFunc, KernelParam, LowIrModule

# ---------------------------------------------------------------------------
# Built-in Hardware Capability Presets (CUDA, CPU C++17, WebGPU)
# ---------------------------------------------------------------------------

CUDA_SM80_CAPABILITIES = TargetCapabilities(
    supports_fp64=True,
    supports_fp16=True,
    supports_bf16=True,
    supports_shared_memory=True,
    max_shared_bytes=49152,
    supports_subgroup_reduce=True,
    subgroup_size=32,
    supports_async_copy=True,
    supports_mma=True,
    mma_shapes=(MMA_CUDA_SM80_F16, MMA_CUDA_SM80_BF16, MMA_CUDA_SM80_TF32),
    supports_atomics_f32=True,
    supports_atomics_f64=True,
    max_workgroup_size=1024,
    max_vec_width=4,
)

CUDA_SM89_CAPABILITIES = CUDA_SM80_CAPABILITIES
CUDA_SM90_CAPABILITIES = CUDA_SM80_CAPABILITIES
CUDA_SM120_CAPABILITIES = CUDA_SM80_CAPABILITIES

CPU_CPP_CAPABILITIES = TargetCapabilities(
    supports_fp64=True,
    supports_fp16=False,
    supports_bf16=False,
    supports_shared_memory=True,
    max_shared_bytes=49152,
    supports_subgroup_reduce=False,
    subgroup_size=1,
    supports_async_copy=False,
    supports_mma=False,
    mma_shapes=(),
    supports_atomics_f32=True,
    supports_atomics_f64=True,
    max_workgroup_size=1024,
    max_vec_width=4,
    unified_memory=True,
)

WEBGPU_CAPABILITIES = TargetCapabilities(
    supports_fp64=False,
    supports_fp16=False,
    supports_bf16=False,
    supports_shared_memory=True,
    max_shared_bytes=16384,
    supports_subgroup_reduce=False,
    subgroup_size=32,
    supports_async_copy=False,
    supports_mma=False,
    mma_shapes=(),
    supports_atomics_f32=False,
    supports_atomics_f64=False,
    max_workgroup_size=256,
    max_vec_width=4,
)

WEBGPU_DF64_CAPABILITIES = replace(
    WEBGPU_CAPABILITIES,
    fp64_policy="dekker_df64",
)


# ---------------------------------------------------------------------------
# Codegen Artifact & Pluggable TargetBackend Protocol
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetCodegenArtifact:
    """Immutable codegen bundle returned by :func:`compile_low_ir_for_target`."""

    target_name: str
    file_extension: str
    source: str
    capabilities: TargetCapabilities
    legalization_reports: tuple[LegalizationReport, ...]
    kernel_stats: dict[str, LowIrKernelStats]


@typing.runtime_checkable
class TargetBackend(typing.Protocol):
    """Minimal contract for plugging a hardware target backend into ``low_ir``."""

    @property
    def name(self) -> str:
        """Canonical lowercase registry identifier (e.g. ``'cuda'``, ``'hip'``)."""
        ...

    @property
    def file_extension(self) -> str:
        """Preferred source file extension including leading dot (e.g. ``'.metal'``)."""
        ...

    def default_capabilities(self) -> TargetCapabilities:
        """Return default hardware capabilities for this target."""
        ...

    def legalize_kernel(
        self,
        kernel: KernelFunc,
        caps: TargetCapabilities,
    ) -> tuple[KernelFunc, LegalizationReport]:
        """Legalize ``kernel`` against ``caps`` prior to emission."""
        ...

    def emit_kernel(
        self,
        kernel: KernelFunc,
        *,
        emit_launch_wrapper: bool = False,
    ) -> str:
        """Emit target source code for a single legalized ``KernelFunc``."""
        ...

    def emit_module(
        self,
        module: LowIrModule,
        *,
        standalone: bool = True,
        emit_launch_wrappers: bool = False,
    ) -> str:
        """Emit target source code for an entire legalized ``LowIrModule``."""
        ...


# ---------------------------------------------------------------------------
# Built-in Thin TargetBackend Wrappers
# ---------------------------------------------------------------------------


class CudaTargetBackend:
    """Built-in NVIDIA CUDA C++ backend wrapper (``sm_80`` .. ``sm_120``)."""

    name: str = "cuda"
    file_extension: str = ".cu"

    def __init__(
        self, capabilities: TargetCapabilities = CUDA_SM80_CAPABILITIES
    ) -> None:
        self._capabilities = capabilities

    def default_capabilities(self) -> TargetCapabilities:
        return self._capabilities

    def legalize_kernel(
        self,
        kernel: KernelFunc,
        caps: TargetCapabilities,
    ) -> tuple[KernelFunc, LegalizationReport]:
        return legalize_kernel_for_capabilities(kernel, caps)

    def emit_kernel(
        self,
        kernel: KernelFunc,
        *,
        emit_launch_wrapper: bool = False,
    ) -> str:
        return emit_cuda_kernel(kernel, emit_launch_wrapper=emit_launch_wrapper)

    def emit_module(
        self,
        module: LowIrModule,
        *,
        standalone: bool = True,
        emit_launch_wrappers: bool = False,
    ) -> str:
        return emit_cuda_module(
            module,
            standalone=standalone,
            emit_launch_wrappers=emit_launch_wrappers,
        )


class CppTargetBackend:
    """Built-in portable host CPU C++17 / OpenMP backend wrapper."""

    name: str = "cpp"
    file_extension: str = ".cpp"

    def __init__(
        self,
        capabilities: TargetCapabilities = CPU_CPP_CAPABILITIES,
        *,
        extern_c: bool = True,
        enable_openmp: bool = True,
    ) -> None:
        self._capabilities = capabilities
        self._extern_c = extern_c
        self._enable_openmp = enable_openmp

    def default_capabilities(self) -> TargetCapabilities:
        return self._capabilities

    def legalize_kernel(
        self,
        kernel: KernelFunc,
        caps: TargetCapabilities,
    ) -> tuple[KernelFunc, LegalizationReport]:
        return legalize_kernel_for_capabilities(kernel, caps)

    def emit_kernel(
        self,
        kernel: KernelFunc,
        *,
        emit_launch_wrapper: bool = False,
    ) -> str:
        del emit_launch_wrapper
        return emit_cpp_kernel(
            kernel,
            extern_c=self._extern_c,
            enable_openmp=self._enable_openmp,
        )

    def emit_module(
        self,
        module: LowIrModule,
        *,
        standalone: bool = True,
        emit_launch_wrappers: bool = False,
    ) -> str:
        del emit_launch_wrappers
        return emit_cpp_module(
            module,
            standalone=standalone,
            extern_c=self._extern_c,
            enable_openmp=self._enable_openmp,
        )


class WgslTargetBackend:
    """Built-in WebGPU 1.0 WGSL compute shader backend wrapper."""

    name: str = "wgsl"
    file_extension: str = ".wgsl"

    def __init__(self, capabilities: TargetCapabilities = WEBGPU_CAPABILITIES) -> None:
        self._capabilities = capabilities

    def default_capabilities(self) -> TargetCapabilities:
        return self._capabilities

    def legalize_kernel(
        self,
        kernel: KernelFunc,
        caps: TargetCapabilities,
    ) -> tuple[KernelFunc, LegalizationReport]:
        return legalize_kernel_for_capabilities(kernel, caps)

    def emit_kernel(
        self,
        kernel: KernelFunc,
        *,
        emit_launch_wrapper: bool = False,
    ) -> str:
        del emit_launch_wrapper
        return emit_wgsl_kernel(kernel)

    def emit_module(
        self,
        module: LowIrModule,
        *,
        standalone: bool = True,
        emit_launch_wrappers: bool = False,
    ) -> str:
        del standalone, emit_launch_wrappers
        shader_map = emit_wgsl_module(module)
        return "\n\n".join(shader_map.values())


class HipTargetBackend:
    """Built-in AMD ROCm / HIP C++ backend wrapper (CDNA3 MI300X / RDNA3)."""

    name: str = "hip"
    file_extension: str = ".hip"

    def __init__(
        self,
        capabilities: TargetCapabilities = AMD_MI300X_CAPABILITIES,
        *,
        wavefront_size: int | None = None,
    ) -> None:
        self._capabilities = capabilities
        self._wavefront_size = (
            capabilities.subgroup_size if wavefront_size is None else wavefront_size
        )

    def default_capabilities(self) -> TargetCapabilities:
        return self._capabilities

    def legalize_kernel(
        self,
        kernel: KernelFunc,
        caps: TargetCapabilities,
    ) -> tuple[KernelFunc, LegalizationReport]:
        return legalize_kernel_for_capabilities(kernel, caps)

    def emit_kernel(
        self,
        kernel: KernelFunc,
        *,
        emit_launch_wrapper: bool = False,
    ) -> str:
        return emit_hip_kernel(
            kernel,
            wavefront_size=self._wavefront_size,
            emit_launch_wrapper=emit_launch_wrapper,
        )

    def emit_module(
        self,
        module: LowIrModule,
        *,
        standalone: bool = True,
        emit_launch_wrappers: bool = False,
    ) -> str:
        return emit_hip_module(
            module,
            standalone=standalone,
            wavefront_size=self._wavefront_size,
            emit_launch_wrappers=emit_launch_wrappers,
        )


class MetalTargetBackend:
    """Built-in Apple Silicon Metal Shading Language (MSL) backend wrapper."""

    name: str = "metal"
    file_extension: str = ".metal"

    def __init__(
        self, capabilities: TargetCapabilities = APPLE_M3_CAPABILITIES
    ) -> None:
        self._capabilities = capabilities

    def default_capabilities(self) -> TargetCapabilities:
        return self._capabilities

    def legalize_kernel(
        self,
        kernel: KernelFunc,
        caps: TargetCapabilities,
    ) -> tuple[KernelFunc, LegalizationReport]:
        return legalize_kernel_for_capabilities(kernel, caps)

    def emit_kernel(
        self,
        kernel: KernelFunc,
        *,
        emit_launch_wrapper: bool = False,
    ) -> str:
        del emit_launch_wrapper
        return emit_metal_kernel(kernel)

    def emit_module(
        self,
        module: LowIrModule,
        *,
        standalone: bool = True,
        emit_launch_wrappers: bool = False,
    ) -> str:
        del emit_launch_wrappers
        return emit_metal_module(module, standalone=standalone)

    def emit_host_launcher(
        self,
        module: LowIrModule,
        *,
        fast_math: bool | None = None,
    ) -> str:
        """Emit an Objective-C++ Unified Memory Metal host launcher for ``module``."""
        use_fast_math = (
            self._capabilities.effective_fp64_policy() != "dekker_df64"
            if fast_math is None
            else fast_math
        )
        return emit_metal_host_launcher(module, fast_math=use_fast_math)


# ---------------------------------------------------------------------------
# Public Target Registry & Unified Compiler Driver
# ---------------------------------------------------------------------------

_TARGET_REGISTRY: dict[str, TargetBackend] = {}


def _normalize_target_name(name: str) -> str:
    norm = name.strip().lower()
    if not norm:
        raise ValueError("target backend name must be non-empty")
    return norm


def register_target_backend(
    backend: TargetBackend,
    *,
    overwrite: bool = False,
) -> None:
    """Register a :class:`TargetBackend` in the global ``low_ir`` target registry."""
    if not isinstance(backend, TargetBackend):
        raise TypeError(
            f"backend {backend!r} does not implement the TargetBackend protocol"
        )
    key = _normalize_target_name(backend.name)
    if key in _TARGET_REGISTRY and not overwrite:
        raise ValueError(
            f"target backend {key!r} is already registered (pass overwrite=True to replace)"
        )
    _TARGET_REGISTRY[key] = backend


def unregister_target_backend(name: str) -> None:
    """Remove a registered target backend by name."""
    key = _normalize_target_name(name)
    if key not in _TARGET_REGISTRY:
        raise KeyError(f"unknown target backend: {name!r}")
    del _TARGET_REGISTRY[key]


def get_target_backend(name: str) -> TargetBackend:
    """Look up a registered :class:`TargetBackend` by canonical name."""
    key = _normalize_target_name(name)
    backend = _TARGET_REGISTRY.get(key)
    if backend is None:
        available = ", ".join(sorted(_TARGET_REGISTRY))
        raise KeyError(
            f"unknown target backend {name!r}; registered targets: {available}"
        )
    return backend


def list_target_backends() -> tuple[str, ...]:
    """Return sorted names of all currently registered target backends."""
    return tuple(sorted(_TARGET_REGISTRY))


def compile_low_ir_for_target(
    module: LowIrModule,
    target_name: str,
    *,
    capabilities: TargetCapabilities | None = None,
    optimize: bool = True,
    verify: bool = True,
    emit_launch_wrappers: bool = False,
) -> TargetCodegenArtifact:
    """Compile a ``LowIrModule`` for any registered hardware target.

    Runs the complete target-agnostic and capability-driven pipeline:
    ``verify_module`` -> ``optimize_module`` -> ``backend.legalize_kernel`` ->
    post-legalization ``verify_module`` -> ``backend.emit_module``.
    """
    backend = get_target_backend(target_name)
    caps = backend.default_capabilities() if capabilities is None else capabilities

    if verify:
        verify_module(module)

    cur_mod = module
    if optimize:
        cur_mod, _ = optimize_module(cur_mod)

    legalized_kernels: list[KernelFunc] = []
    reports: list[LegalizationReport] = []
    for k in cur_mod.kernels:
        lk, rep = backend.legalize_kernel(k, caps)
        legalized_kernels.append(lk)
        reports.append(rep)
    legalized_mod = replace(cur_mod, kernels=tuple(legalized_kernels))

    kernel_stats: dict[str, LowIrKernelStats] = (
        verify_module(legalized_mod, max_shared_bytes=caps.max_shared_bytes)
        if verify
        else {}
    )

    source = backend.emit_module(
        legalized_mod,
        standalone=True,
        emit_launch_wrappers=emit_launch_wrappers,
    )

    return TargetCodegenArtifact(
        target_name=backend.name,
        file_extension=backend.file_extension,
        source=source,
        capabilities=caps,
        legalization_reports=tuple(reports),
        kernel_stats=kernel_stats,
    )


def _format_gpu_header_param(p: KernelParam) -> str:
    from .emit_cuda import _format_cuda_param

    return _format_cuda_param(p)


def _emit_gpu_stream_launchers(
    module: LowIrModule,
    *,
    is_hip: bool,
) -> str:
    """Emit inline stream-aware C++17 launch wrappers for every kernel in ``module``."""
    stream_t = "hipStream_t" if is_hip else "cudaStream_t"
    err_t = "hipError_t" if is_hip else "cudaError_t"
    ok_val = "hipSuccess" if is_hip else "cudaSuccess"
    last_err = "hipGetLastError()" if is_hip else "cudaGetLastError()"

    out: list[str] = []
    for k in module.kernels:
        params_str = ", ".join(_format_gpu_header_param(p) for p in k.params)
        arg_names = ", ".join(p.name for p in k.params)
        sep = ", " if params_str else ""
        launch_call = (
            f"  hipLaunchKernelGGL({k.name}, dim3(_grid_x), dim3(_block_x), "
            f"_smem_bytes, _stream{', ' + arg_names if arg_names else ''});"
            if is_hip
            else f"  {k.name}<<<dim3(_grid_x), dim3(_block_x), _smem_bytes, _stream>>>({arg_names});"
        )
        out.append(
            f"inline {err_t} launch_{k.name}(\n"
            f"    {params_str}{sep}uint32_t _grid_x, uint32_t _block_x,\n"
            f"    size_t _smem_bytes = 0, {stream_t} _stream = nullptr) {{\n"
            f"  if (_grid_x == 0u || _block_x == 0u) return {ok_val};\n"
            f"{launch_call}\n"
            f"  return {last_err};\n"
            f"}}\n"
        )
    return "\n".join(out)


def emit_low_ir_dual_header(
    module: LowIrModule,
    *,
    namespace: str = "gc_low_ir",
    device_target: typing.Literal["cuda", "hip", "dual_gpu"] = "dual_gpu",
    optimize: bool = True,
    verify: bool = True,
    hip_wavefront_size: int = 64,
) -> str:
    """Emit a self-contained dual C++17 / CUDA / AMD HIP header from a ``LowIrModule``.

    Runs ``verify_module`` and ``optimize_module`` once on the hardware-agnostic
    ``LowIrModule`` and emits ``static __global__`` device kernels plus inline
    stream-aware ``launch_<kernel>(..., grid_x, block_x, smem_bytes, stream)``
    wrappers guarded by ``__HIPCC__`` and/or ``__CUDACC__``.
    """
    if device_target not in ("cuda", "hip", "dual_gpu"):
        raise ValueError(
            f"Unsupported device_target={device_target!r}; expected 'cuda', 'hip', or 'dual_gpu'"
        )
    ns_parts = [p for p in namespace.split("::") if p]
    if not ns_parts:
        raise ValueError(f"Invalid C++ namespace: {namespace!r}")

    if verify:
        verify_module(module)
    cur_mod = module
    if optimize:
        cur_mod, _ = optimize_module(cur_mod)

    ns_open = "\n".join(f"namespace {p} {{" for p in ns_parts)
    ns_close = "\n".join(f"}}  // namespace {p}" for p in reversed(ns_parts))

    if device_target == "cuda":
        gpu_inc = "#ifdef __CUDACC__\n#include <cuda_runtime.h>\n#endif\n"
    elif device_target == "hip":
        gpu_inc = "#ifdef __HIPCC__\n#include <hip/hip_runtime.h>\n#endif\n"
    else:
        gpu_inc = (
            "#if defined(__HIPCC__)\n"
            "#include <hip/hip_runtime.h>\n"
            "#elif defined(__CUDACC__)\n"
            "#include <cuda_runtime.h>\n"
            "#endif\n"
        )

    sections: list[str] = [
        "// AUTO-GENERATED BY generative-compiler (low_ir.target_backend)",
        "// Hardware-agnostic LowIrModule compiled to CUDA / AMD ROCm HIP header.",
        "#pragma once",
        "",
        "#include <cmath>",
        "#include <cstddef>",
        "#include <cstdint>",
        gpu_inc,
        ns_open,
        "",
    ]

    if device_target in ("hip", "dual_gpu"):
        hip_body = emit_hip_module(
            cur_mod,
            standalone=False,
            wavefront_size=hip_wavefront_size,
            emit_launch_wrappers=False,
        ).replace("\n__global__ ", "\nstatic __global__ ")
        if hip_body.startswith("__global__ "):
            hip_body = "static " + hip_body
        hip_launchers = _emit_gpu_stream_launchers(cur_mod, is_hip=True)
        sections.extend(
            [
                "#if defined(__HIPCC__)",
                hip_body,
                hip_launchers,
            ]
        )

    if device_target in ("cuda", "dual_gpu"):
        cu_body = emit_cuda_module(
            cur_mod,
            standalone=False,
            emit_launch_wrappers=False,
        ).replace("\n__global__ ", "\nstatic __global__ ")
        if cu_body.startswith("__global__ "):
            cu_body = "static " + cu_body
        cu_launchers = _emit_gpu_stream_launchers(cur_mod, is_hip=False)
        guard = (
            "#elif defined(__CUDACC__)"
            if device_target == "dual_gpu"
            else "#if defined(__CUDACC__)"
        )
        sections.extend(
            [
                guard,
                cu_body,
                cu_launchers,
            ]
        )

    sections.extend(["#endif", "", ns_close, ""])
    return "\n".join(sections)


_DUAL_LAUNCH_DECL_RE = re.compile(
    r"(?m)^inline\s+([A-Za-z0-9_:]+)\s+(launch_[A-Za-z0-9_]+)\s*\(([^)]*)\)\s*\{"
)
_PRAGMA_ONCE_LINE_RE = re.compile(r"(?m)^#pragma\s+once[ \t]*\r?\n?")


def split_gpu_dual_header(
    raw_header: str,
    *,
    namespace: str,
    cuda_macro: str = "GC_HAS_CUDA",
    hip_macro: str = "GC_HAS_HIP",
) -> tuple[str, str]:
    """Split a generated CUDA/HIP/C++17 dual header into ``(host_header, device_tu)``.

    Enables pure C++17 host translation units (compiled by ``g++`` / ``clang++``)
    to call generated ``launch_*`` GPU entry points without compiling host code
    through ``nvcc`` / ``hipcc``:

    - ``device_tu``: standalone ``.cu`` / ``.hip`` translation unit with
      ``#pragma once`` stripped (avoiding compiler warnings on main files) and
      top-level ``inline launch_*`` functions promoted to external linkage so
      every GPU kernel fatbin is compiled and linked exactly once.
    - ``host_header``: preserves ``raw_header`` (retaining CPU host evaluators,
      data structs, and direct ``nvcc``/``hipcc`` compatibility) and appends
      ``extern`` declarations for all ``launch_*`` entry points guarded by
      ``(defined(<cuda_macro>) || defined(<hip_macro>)) && !defined(__CUDACC__) && !defined(__HIPCC__)``.
    """
    ns_parts = [p for p in namespace.split("::") if p]
    if not ns_parts:
        raise ValueError(f"Invalid C++ namespace: {namespace!r}")

    # 1. Device TU: remove #pragma once and promote inline launch_* to external linkage.
    device_tu = _PRAGMA_ONCE_LINE_RE.sub("", raw_header, count=1)
    device_tu = _DUAL_LAUNCH_DECL_RE.sub(r"\1 \2(\3) {", device_tu)

    # 2. Extract deduplicated launch_* signatures for pure C++17 host translation units.
    by_name: dict[str, tuple[str, str, str]] = {}
    for m in _DUAL_LAUNCH_DECL_RE.finditer(raw_header):
        ret_t, fn_name, params = m.group(1), m.group(2), m.group(3)
        if fn_name not in by_name or "hip" in by_name[fn_name][0]:
            by_name[fn_name] = (ret_t, fn_name, params)

    if not by_name:
        return raw_header, device_tu

    has_cuda = "<cuda_runtime.h>" in raw_header
    has_hip = "<hip/hip_runtime.h>" in raw_header
    if not has_cuda and not has_hip:
        has_cuda = True
        has_hip = True

    uses_spatial_gpu = any(
        "gc_spatial_detail::gpu_" in ret_t or "gc_spatial_detail::gpu_" in params
        for ret_t, _, params in by_name.values()
    )
    uses_dfp_gpu = any(
        "gc_dfp_" in ret_t or "gc_dfp_" in params
        for ret_t, _, params in by_name.values()
    )
    uses_direct_gpu_types = any(
        tok in ret_t or tok in params
        for ret_t, _, params in by_name.values()
        for tok in ("cudaError_t", "cudaStream_t", "hipError_t", "hipStream_t")
    )

    if has_cuda and has_hip:
        host_guard = f"(defined({cuda_macro}) || defined({hip_macro}))"
        inc_lines = [
            f"#if defined({hip_macro})",
            "#include <hip/hip_runtime.h>",
            "#else",
            "#include <cuda_runtime.h>",
            "#endif",
        ]
    elif has_hip:
        host_guard = f"defined({hip_macro})"
        inc_lines = ["#include <hip/hip_runtime.h>"]
    else:
        host_guard = f"defined({cuda_macro})"
        inc_lines = ["#include <cuda_runtime.h>"]

    lines: list[str] = [
        "",
        "// Pure C++17 host declarations for out-of-line compiled GPU launchers.",
        f"#if {host_guard} && !defined(__CUDACC__) && !defined(__HIPCC__)",
        *inc_lines,
    ]
    for p in ns_parts:
        lines.append(f"namespace {p} {{")

    if uses_spatial_gpu:
        lines.append("namespace gc_spatial_detail {")
        if has_cuda and has_hip:
            lines.extend(
                [
                    f"#if defined({hip_macro})",
                    "using gpu_stream_t = hipStream_t;",
                    "using gpu_error_t = hipError_t;",
                    "#else",
                    "using gpu_stream_t = cudaStream_t;",
                    "using gpu_error_t = cudaError_t;",
                    "#endif",
                ]
            )
        elif has_hip:
            lines.extend(
                [
                    "using gpu_stream_t = hipStream_t;",
                    "using gpu_error_t = hipError_t;",
                ]
            )
        else:
            lines.extend(
                [
                    "using gpu_stream_t = cudaStream_t;",
                    "using gpu_error_t = cudaError_t;",
                ]
            )
        lines.append("}  // namespace gc_spatial_detail")
    if uses_dfp_gpu:
        if has_cuda and has_hip:
            lines.extend(
                [
                    f"#if defined({hip_macro})",
                    "using gc_dfp_stream_t = hipStream_t;",
                    "using gc_dfp_error_t = hipError_t;",
                    "#else",
                    "using gc_dfp_stream_t = cudaStream_t;",
                    "using gc_dfp_error_t = cudaError_t;",
                    "#endif",
                ]
            )
        elif has_hip:
            lines.extend(
                [
                    "using gc_dfp_stream_t = hipStream_t;",
                    "using gc_dfp_error_t = hipError_t;",
                ]
            )
        else:
            lines.extend(
                [
                    "using gc_dfp_stream_t = cudaStream_t;",
                    "using gc_dfp_error_t = cudaError_t;",
                ]
            )

    def _clean_params(params: str, *, to_hip: bool) -> str:
        cleaned = re.sub(r"\b__restrict__\b", "", params)
        if to_hip:
            return cleaned.replace("cudaStream_t", "hipStream_t").replace(
                "cudaError_t", "hipError_t"
            )
        return cleaned.replace("hipStream_t", "cudaStream_t").replace(
            "hipError_t", "cudaError_t"
        )

    def _clean_ret(ret_t: str, *, to_hip: bool) -> str:
        if to_hip:
            return ret_t.replace("cudaError_t", "hipError_t")
        return ret_t.replace("hipError_t", "cudaError_t")

    if uses_direct_gpu_types and has_cuda and has_hip:
        lines.append(f"#if defined({hip_macro})")
        for ret_t, fn_name, params in by_name.values():
            lines.append(
                f"{_clean_ret(ret_t, to_hip=True)} {fn_name}({_clean_params(params, to_hip=True)});"
            )
        lines.append("#else")
        for ret_t, fn_name, params in by_name.values():
            lines.append(
                f"{_clean_ret(ret_t, to_hip=False)} {fn_name}({_clean_params(params, to_hip=False)});"
            )
        lines.append("#endif")
    else:
        to_hip = has_hip and not has_cuda
        for ret_t, fn_name, params in by_name.values():
            lines.append(
                f"{_clean_ret(ret_t, to_hip=to_hip)} {fn_name}({_clean_params(params, to_hip=to_hip)});"
            )

    for p in reversed(ns_parts):
        lines.append(f"}}  // namespace {p}")
    lines.append(f"#endif  // {host_guard} && !__CUDACC__ && !__HIPCC__")
    host_block = "\n".join(lines) + "\n"

    stripped = raw_header.rstrip()
    last_nl = stripped.rfind("\n")
    last_line = stripped[last_nl + 1 :] if last_nl >= 0 else stripped
    if last_line.startswith("#endif") and "#ifndef " in raw_header[:400]:
        host_header = stripped[:last_nl] + "\n" + host_block + last_line + "\n"
    else:
        host_header = stripped + "\n" + host_block

    return host_header, device_tu


# Register the 5 built-in targets on module import.
for _builtin_backend in (
    CudaTargetBackend(),
    CppTargetBackend(),
    WgslTargetBackend(),
    HipTargetBackend(),
    MetalTargetBackend(),
):
    register_target_backend(_builtin_backend)

__all__ = [
    "AMD_MI300X_CAPABILITIES",
    "AMD_RDNA3_CAPABILITIES",
    "APPLE_M3_CAPABILITIES",
    "APPLE_M3_DF64_CAPABILITIES",
    "CPU_CPP_CAPABILITIES",
    "CUDA_SM80_CAPABILITIES",
    "CUDA_SM89_CAPABILITIES",
    "CUDA_SM90_CAPABILITIES",
    "CUDA_SM120_CAPABILITIES",
    "WEBGPU_CAPABILITIES",
    "WEBGPU_DF64_CAPABILITIES",
    "CppTargetBackend",
    "CudaTargetBackend",
    "HipTargetBackend",
    "MetalTargetBackend",
    "TargetBackend",
    "TargetCodegenArtifact",
    "WgslTargetBackend",
    "compile_low_ir_for_target",
    "emit_low_ir_dual_header",
    "get_target_backend",
    "list_target_backends",
    "prefers_destination_centric_csr",
    "register_target_backend",
    "split_gpu_dual_header",
    "unregister_target_backend",
]
