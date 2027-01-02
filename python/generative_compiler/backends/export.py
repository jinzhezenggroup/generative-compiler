"""Unified model-agnostic AOT compilation and export API for TensorIR programs.

Compiles *any* TensorIR :class:`~generative_compiler.tensor.program.Program` or
:class:`DynamicProgram` (from DFT/QC, MLIP, Array API, PyTorch FX, or JAX)
through one coherent interface to standalone artifacts across all supported
deployment targets:

- ``"cpu"``: native C++17 shared library (``<name>.so``) exporting the canonical
  ``<prefix>model_*`` C ABI (``include/generative_compiler/c_api/model.h``).
- ``"cuda"``: zero-LibTorch native CUDA shared library (``<name>.so``) with
  two-tier CUDA Graph LRU acceleration.
- ``"universal"``: single zero-CUDA-``DT_NEEDED`` shared library (``<name>.so``)
  running native C++17/OpenMP on CPU-only hosts and lazily loading an embedded
  ``.rodata`` CUDA payload via ``memfd_create`` on GPU nodes.
- ``"wasm"`` / ``"wasm_mt"``: ES-module WebAssembly SIMD128 (single-threaded
  and Emscripten pthread multi-threaded) with optional Relaxed SIMD FMA.
- ``"webgpu"``: portable WGSL compute shaders + JSON execution plan.

Domain-specific host C ABI wrappers (such as MLIP's LAMMPS ``mlip_cuda.h`` or
browser ``mlip_eval`` bridges) attach cleanly as composable :class:`AbiBridge`
plugins rather than duplicating compiler pipelines.

This module is strictly stdlib-only (zero top-level NumPy imports).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import subprocess
import sys
import typing
from dataclasses import dataclass, field
from pathlib import Path

from generative_compiler.common.cpu_dispatch import (
    detect_cpu_features,
    select_cpu_target,
)
from generative_compiler.common.cpu_target import (
    CPU_TARGETS,
    CpuTargetInfo,
    cpu_target,
)
from generative_compiler.common.cuda_adapter import CudaCompilerAdapter
from generative_compiler.common.cuda_target import (
    cuda_target_info,
    normalize_cuda_architecture,
    normalize_cuda_compile_architecture,
)
from generative_compiler.common.paths import asset_path
from generative_compiler.common.provenance import atomic_json, file_hash

from ..ir.program import Program
from ..tensor.cuda_plan import TensorSchedule, plan_cuda
from ..tensor.cuda_resident_dynamic_emit import pack_cuda_resident_dynamic_bundle
from ..tensor.dynamic_compile import DEFAULT_DYNAMIC_SCHEDULE
from ._export_c_abi import (
    build_linker_version_script,
    build_payload_incbin_asm,
    emit_cpu_model_abi_extras,
    emit_cuda_model_abi_shim,
    emit_universal_model_dispatcher_cpp,
    generic_model_exported_symbols,
)
from .cpu.cpu_resident_dynamic_emit import (
    emit_cpu_resident_dynamic_source,
    pack_cpu_resident_dynamic_bundle,
)
from .wasm.wasm_compile import compile_wasm_cpp, generic_wasm_exported_functions
from .webgpu.webgpu_emit import pack_webgpu_dynamic_bundle

if typing.TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ..ir.contracts import GemmPrecisionMode, WeightStorageDtype
    from ..ir.dynamic_symbolic import DynamicAxisSpec
    from .webgpu.webgpu_emit import WebGPUDeviceCapabilities

ExportTarget = typing.Literal["cpu", "cuda", "universal", "wasm", "wasm_mt", "webgpu"]
_VALID_TARGETS: frozenset[str] = frozenset(
    {"cpu", "cuda", "universal", "wasm", "wasm_mt", "webgpu"}
)
_NATIVE_SO_TARGETS: frozenset[str] = frozenset({"cpu", "cuda", "universal"})


@typing.runtime_checkable
class DynamicProgramLike(typing.Protocol):
    """Structural protocol satisfied by :class:`DynamicProgram` and domain traces (e.g. ``TracedMlipProgram``)."""

    @property
    def program(self) -> Program: ...

    @property
    def weight_feeds(self) -> Mapping[str, typing.Any]: ...

    @property
    def dynamic_axes(self) -> Mapping[str, Mapping[int, DynamicAxisSpec]]: ...

    @property
    def symbol_order(self) -> Sequence[str]: ...

    @property
    def index_target_symbols(self) -> Mapping[str, str]: ...


@dataclass(frozen=True, slots=True)
class DynamicProgram:
    """Domain-agnostic TensorIR compilation unit with symbolic axes and external weights."""

    program: Program
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]] = field(
        default_factory=dict
    )
    symbol_order: tuple[str, ...] = ()
    weight_feeds: Mapping[str, typing.Any] = field(default_factory=dict)
    index_target_symbols: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, typing.Any] = field(default_factory=dict)


def coerce_dynamic_program(
    program: Program | DynamicProgramLike,
    *,
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]] | None = None,
    symbol_order: Sequence[str] | None = None,
    weight_feeds: Mapping[str, typing.Any] | None = None,
    index_target_symbols: Mapping[str, str] | None = None,
) -> DynamicProgram:
    """Normalize a bare :class:`Program` or :class:`DynamicProgramLike` plus optional overrides."""
    if isinstance(program, Program):
        return DynamicProgram(
            program=program,
            dynamic_axes=dict(dynamic_axes or {}),
            symbol_order=tuple(symbol_order or ()),
            weight_feeds=dict(weight_feeds or {}),
            index_target_symbols=dict(index_target_symbols or {}),
        )
    if isinstance(program, DynamicProgramLike):
        meta = dict(program.metadata) if isinstance(program, DynamicProgram) else {}
        return DynamicProgram(
            program=program.program,
            dynamic_axes=dict(
                program.dynamic_axes if dynamic_axes is None else dynamic_axes
            ),
            symbol_order=tuple(
                program.symbol_order if symbol_order is None else symbol_order
            ),
            weight_feeds=dict(
                program.weight_feeds if weight_feeds is None else weight_feeds
            ),
            index_target_symbols=dict(
                program.index_target_symbols
                if index_target_symbols is None
                else index_target_symbols
            ),
            metadata=meta,
        )
    raise TypeError(
        f"Expected Program or DynamicProgramLike, got {type(program).__name__}"
    )


@dataclass(frozen=True, slots=True)
class CpuCompileOptions:
    """Native C++17 shared-library build options for ``target='cpu'`` and ``'universal'``."""

    cxx: str | None = None
    target: (
        typing.Literal["generic", "auto", "x86_64-avx2-fma", "x86_64-avx512f-fma"]
        | CpuTargetInfo
    ) = "generic"
    openmp: bool = True
    threaded: bool = False
    opt_level: str = "-O3"
    strict_fp_contract: bool = True
    compiler_cache: str | None = "ccache"
    strip_binary: bool = True
    keep_source: bool = True


@dataclass(frozen=True, slots=True)
class CudaCompileOptions:
    """Native NVCC shared-library build options for ``target='cuda'`` and ``'universal'``."""

    nvcc: str = "nvcc"
    archs: tuple[str, ...] = ("80",)
    gemm_precision: GemmPrecisionMode | str = "fp32"
    include_ptx: bool = False
    compress_fatbin: bool = True
    enable_csr_edge_fusion: bool = True
    enable_node_local_fusion: bool = True
    compiler_cache: str | None = "ccache"
    strip_binary: bool = True
    keep_source: bool = True


@dataclass(frozen=True, slots=True)
class WasmCompileOptions:
    """Emscripten WASM32 SIMD128 build options for ``target='wasm'`` and ``'wasm_mt'``."""

    emxx: str = "em++"
    opt_level: str = "-O3"
    simd: bool = True
    relaxed_simd: bool = False
    strict_fp_contract: bool | None = None
    pthread_pool_size: int = 4
    stack_size_bytes: int = 1_048_576
    eigen_include_dir: str | Path | None = None
    compiler_cache: str | None = "ccache"


@dataclass(frozen=True, slots=True)
class WebGpuCompileOptions:
    """WebGPU WGSL emission options for ``target='webgpu'``."""

    capabilities: WebGPUDeviceCapabilities | None = None
    reduction_strategy: str = "auto"
    wgsl_filename: str | None = None
    plan_filename: str | None = None


@dataclass(frozen=True, slots=True)
class AbiBridgeOutput:
    """Extra C++/CUDA source, exported symbols, and manifest metadata layered onto a core bundle."""

    source: str = ""
    exported_symbols: tuple[str, ...] = ()
    include_dirs: tuple[Path, ...] = ()
    manifest_extra: Mapping[str, typing.Any] = field(default_factory=dict)
    exclusive_exports: bool = False


@typing.runtime_checkable
class AbiBridge(typing.Protocol):
    """Composable domain C-ABI bridge plugin (implementations live outside ``tensor/``)."""

    @property
    def name(self) -> str: ...

    def validate(self, program: DynamicProgram, target: ExportTarget) -> None: ...

    def emit(
        self,
        *,
        target: typing.Literal["cpu", "cuda", "wasm"],
        core_manifest: Mapping[str, typing.Any],
        prefix: str,
        weights_sha256: str,
        export_c_abi: bool = True,
    ) -> AbiBridgeOutput: ...

    def emit_universal_dispatcher(
        self,
        *,
        cpu_manifest: Mapping[str, typing.Any],
        cuda_manifest: Mapping[str, typing.Any],
        cpu_prefix: str,
        payload_prefix: str,
        weights_sha256: str,
    ) -> AbiBridgeOutput | None: ...


@typing.runtime_checkable
class AbiBridgeProvider(typing.Protocol):
    """Optional structural protocol allowing domain traces to auto-supply an :class:`AbiBridge`."""

    def default_abi_bridge(
        self,
        targets: tuple[ExportTarget, ...],
        *,
        name: str,
        precision_mode: str = "fp32",
    ) -> AbiBridge | None: ...


@dataclass(frozen=True, slots=True)
class CompanionProgram:
    """Secondary TensorIR program (e.g. analytic HVP/JVP) sharing ``weights.bin`` with the primary export."""

    program: Program | DynamicProgramLike
    prefix: str
    bridge: AbiBridge | None = None


@dataclass(frozen=True, slots=True)
class WeightShardInfo:
    """Metadata for one serialized external weight file or shard on disk."""

    file: str
    path: Path
    nbytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class ExportArtifact:
    """Unified on-disk artifact descriptor across single- and multi-target exports."""

    name: str
    targets: tuple[ExportTarget, ...]
    out_dir: Path
    manifest_path: Path
    manifest: dict[str, typing.Any]
    weights_path: Path | None
    weight_shards: tuple[WeightShardInfo, ...]
    so_path: Path | None = None
    cpp_path: Path | None = None
    cu_path: Path | None = None
    wasm_path: Path | None = None
    js_glue_path: Path | None = None
    wasm_mt_path: Path | None = None
    js_mt_glue_path: Path | None = None
    webgpu_wgsl_path: Path | None = None
    webgpu_plan_path: Path | None = None
    companions: Mapping[str, ExportArtifact] = field(default_factory=dict)


def _probe_nvcc_version(nvcc: str) -> tuple[int, int]:
    """Return ``(major, minor)`` version parsed from ``nvcc --version`` (stdlib-only)."""
    ver = (12, 0)
    with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):
        proc = subprocess.run(
            [nvcc, "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        m = re.search(r"release\s+(\d+)\.(\d+)", proc.stdout + proc.stderr)
        if m:
            ver = (int(m.group(1)), int(m.group(2)))
    return ver


def find_cxx_compiler(cxx: str | None = None) -> str:
    """Locate a C++17 compiler executable on PATH."""
    if cxx:
        resolved = shutil.which(cxx) or (cxx if Path(cxx).is_file() else None)
        if resolved:
            return resolved
        raise FileNotFoundError(f"Requested C++ compiler not found: {cxx!r}")
    for cand in (os.environ.get("CXX"), "g++", "clang++", "c++"):
        if cand:
            resolved = shutil.which(cand)
            if resolved:
                return resolved
    raise FileNotFoundError("No C++17 compiler (g++, clang++, or c++) found on PATH.")


def cxx_supports_openmp(cxx: str) -> bool:
    """Probe whether ``cxx`` accepts ``-fopenmp``."""
    try:
        proc = subprocess.run(
            [cxx, "-x", "c++", "-fopenmp", "-fsyntax-only", "-"],
            input="#include <omp.h>\nint f() { return omp_get_max_threads(); }\n",
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0
    except OSError:
        return False


_DEFAULT_CPU_OPTIONS = CpuCompileOptions()
_DEFAULT_CUDA_OPTIONS = CudaCompileOptions()
_DEFAULT_WASM_OPTIONS = WasmCompileOptions()
_DEFAULT_WEBGPU_OPTIONS = WebGpuCompileOptions()


def _resolve_cpu_isa_flags(
    target_spec: (
        typing.Literal["generic", "auto", "x86_64-avx2-fma", "x86_64-avx512f-fma"]
        | CpuTargetInfo
    ),
) -> list[str]:
    """Resolve ISA flags for native C++17 compilation (portable ``generic`` by default)."""
    if isinstance(target_spec, CpuTargetInfo):
        return list(target_spec.compiler_options)
    if target_spec == "generic":
        return []
    if target_spec == "auto":
        decision = select_cpu_target(CPU_TARGETS, detect_cpu_features())
        return list(cpu_target(decision.selected_target).compiler_options)
    known_names = {t.name for t in CPU_TARGETS}
    if target_spec in known_names:
        return list(cpu_target(target_spec).compiler_options)
    raise ValueError(
        f"Unsupported CpuCompileOptions.target={target_spec!r}; expected "
        f"'generic', 'auto', or one of {sorted(known_names)}"
    )


def write_weight_shards(
    out_dir: Path,
    weights_blob: bytes,
    *,
    shard_bytes: int = 0,
    single_filename: str | None = None,
) -> tuple[Path | None, tuple[WeightShardInfo, ...]]:
    """Write ``weights_blob`` as one file (``shard_bytes <= 0``) or SHA-256 shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if shard_bytes <= 0 or len(weights_blob) <= shard_bytes:
        fname = single_filename or "weights-000.bin"
        dest = out_dir / fname
        tmp = out_dir / f".{fname}.tmp.{os.getpid()}"
        try:
            tmp.write_bytes(weights_blob)
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
        info = WeightShardInfo(
            file=fname,
            path=dest,
            nbytes=len(weights_blob),
            sha256=hashlib.sha256(weights_blob).hexdigest(),
        )
        return dest, (info,)

    shards: list[WeightShardInfo] = []
    for idx, off in enumerate(range(0, len(weights_blob), shard_bytes)):
        chunk = weights_blob[off : off + shard_bytes]
        fname = f"weights-{idx:03d}.bin"
        dest = out_dir / fname
        tmp = out_dir / f".{fname}.tmp.{os.getpid()}"
        try:
            tmp.write_bytes(chunk)
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
        shards.append(
            WeightShardInfo(
                file=fname,
                path=dest,
                nbytes=len(chunk),
                sha256=hashlib.sha256(chunk).hexdigest(),
            )
        )
    return None, tuple(shards)


def compile_cpu_shared_library(
    cpp_path: str | Path,
    so_path: str | Path,
    *,
    options: CpuCompileOptions = _DEFAULT_CPU_OPTIONS,
    include_dirs: Sequence[str | Path] = (),
    extra_sources: Sequence[str | Path] = (),
    version_script_path: str | Path | None = None,
) -> tuple[Path, bool]:
    """Compile a C++17 source (plus optional assembly/helper sources) into a shared library.

    Returns ``(so_path, used_openmp)``.
    """
    cxx_bin = find_cxx_compiler(options.cxx)
    use_openmp = (
        bool(options.openmp) and not options.threaded and cxx_supports_openmp(cxx_bin)
    )
    runtime_inc = asset_path("src/tensor")
    c_api_inc = asset_path("include")
    all_incs: list[Path] = [runtime_inc, c_api_inc]
    for inc in include_dirs:
        p = Path(inc)
        if p not in all_incs:
            all_incs.append(p)

    use_ccache = bool(
        options.compiler_cache
        and not extra_sources
        and shutil.which(options.compiler_cache)
    )
    cmd: list[str] = (
        [options.compiler_cache] if use_ccache and options.compiler_cache else []
    )
    cmd.extend(
        [
            cxx_bin,
            "-std=c++17",
            options.opt_level,
            "-fPIC",
            "-shared",
            "-Wno-unused-function",
            *_resolve_cpu_isa_flags(options.target),
        ]
    )
    if options.strict_fp_contract:
        cmd.append("-ffp-contract=off")
    for inc in all_incs:
        cmd.append(f"-I{inc}")
    if use_openmp:
        cmd.append("-fopenmp")
    elif options.threaded:
        cmd.extend(["-pthread", "-DGENERATIVEQC_CPU_RESIDENT_THREADS"])
    if sys.platform.startswith("linux"):
        cmd.append("-Wl,-Bsymbolic-functions")
        if version_script_path is not None:
            cmd.append(f"-Wl,--version-script,{version_script_path}")

    out_so = Path(so_path)
    cmd.append(str(cpp_path))
    cmd.extend(str(s) for s in extra_sources)
    cmd.extend(["-o", str(out_so), "-lm"])
    if os.name == "posix":
        cmd.append("-ldl")

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"C++ compilation failed for {out_so.name} (rc={proc.returncode}):\n"
            f"{proc.stderr or proc.stdout}"
        )
    if options.strip_binary and shutil.which("strip"):
        subprocess.run(["strip", "--strip-unneeded", str(out_so)], check=True)
    return out_so, use_openmp


def compile_cuda_shared_library(
    cu_path: str | Path,
    so_path: str | Path,
    *,
    options: CudaCompileOptions = _DEFAULT_CUDA_OPTIONS,
    include_dirs: Sequence[str | Path] = (),
    uses_cusolver: bool = False,
    soname: str | None = None,
    bsymbolic: bool = False,
    require_nvcc_on_path: bool = False,
) -> tuple[Path, tuple[str, ...]]:
    """Compile a CUDA ``.cu`` source into a standalone shared library via ``nvcc``.

    Returns ``(so_path, canonical_archs)``.
    """
    nvcc_resolved = shutil.which(options.nvcc) or (
        options.nvcc if Path(options.nvcc).is_file() else None
    )
    if require_nvcc_on_path and not nvcc_resolved:
        raise FileNotFoundError(
            f"Universal CPU+CUDA compilation requires `nvcc` on PATH (got nvcc={options.nvcc!r}); "
            "use target='cpu' on CPU-only machines without CUDA Toolkit."
        )
    nvcc_path = Path(nvcc_resolved or options.nvcc).resolve()
    cuda_lib64 = nvcc_path.parents[1] / "lib64"

    canonical_archs = tuple(normalize_cuda_architecture(a) for a in options.archs)
    compile_archs = tuple(normalize_cuda_compile_architecture(a) for a in options.archs)
    primary_arch = (
        min(
            canonical_archs,
            key=lambda a: (
                int(a.removeprefix("sm_")) if a.removeprefix("sm_").isdigit() else 80
            ),
        )
        if canonical_archs
        else "sm_80"
    )
    primary_target = cuda_target_info(primary_arch)

    arch_opts: list[str] = []
    for a in compile_archs:
        num = a.removesuffix("-real").removesuffix("-virtual")
        arch_opts.extend(["-gencode", f"arch=compute_{num},code=sm_{num}"])
    if options.include_ptx and compile_archs:
        last_num = compile_archs[-1].removesuffix("-real").removesuffix("-virtual")
        arch_opts.extend(
            ["-gencode", f"arch=compute_{last_num},code=compute_{last_num}"]
        )

    extra_opts: list[str] = ["-diag-suppress", "177", "-Xcompiler", "-O3"]
    if soname:
        extra_opts.extend(["-Xlinker", f"-soname,{soname}"])
    if bsymbolic:
        extra_opts.extend(["-Xlinker", "-Bsymbolic-functions"])
    if options.compress_fatbin and _probe_nvcc_version(str(nvcc_path)) >= (12, 8):
        extra_opts.append("--compress-mode=size")
    if cuda_lib64.is_dir():
        extra_opts.extend(["-L", str(cuda_lib64), "-Xlinker", f"-rpath,{cuda_lib64}"])

    all_incs: list[Path] = [asset_path("include")]
    for inc in include_dirs:
        p = Path(inc)
        if p not in all_incs:
            all_incs.append(p)

    out_so = Path(so_path)
    adapter = CudaCompilerAdapter(nvcc=nvcc_path, target=primary_target)
    libs = ("cublas", "cusolver", "dl") if uses_cusolver else ("cublas", "dl")
    res = adapter.compile_shared(
        Path(cu_path),
        out_so,
        includes=tuple(all_incs),
        libraries=libs,
        options=tuple(extra_opts),
        architecture_options=tuple(arch_opts) if arch_opts else None,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"nvcc compilation failed for {out_so.name} (rc={res.returncode}):\n"
            f"{res.stderr or res.stdout}"
        )
    if options.strip_binary and shutil.which("strip"):
        subprocess.run(["strip", "--strip-unneeded", str(out_so)], check=True)
    return out_so, canonical_archs


def _normalize_targets(
    target: ExportTarget | Sequence[ExportTarget],
) -> tuple[ExportTarget, ...]:
    raw: tuple[str, ...] = (target,) if isinstance(target, str) else tuple(target)
    if not raw:
        raise ValueError("target must specify at least one ExportTarget")
    seen: list[ExportTarget] = []
    for t in raw:
        if t not in _VALID_TARGETS:
            raise ValueError(
                f"Unsupported export target {t!r}; expected one of {sorted(_VALID_TARGETS)}"
            )
        typed_t = typing.cast("ExportTarget", t)
        if typed_t not in seen:
            seen.append(typed_t)
    native = [t for t in seen if t in _NATIVE_SO_TARGETS]
    if len(native) > 1:
        raise ValueError(
            f"Native shared-library targets {native} cannot be combined in one call; "
            "use target='universal' for a combined CPU+CUDA shared library."
        )
    return tuple(seen)


def _normalize_manifest_symbols(manifest: dict[str, typing.Any]) -> None:
    """Ensure both ``symbols`` and ``symbol_order`` exist on exported manifests."""
    if "symbols" in manifest and "symbol_order" not in manifest:
        manifest["symbol_order"] = list(manifest["symbols"])
    elif "symbol_order" in manifest and "symbols" not in manifest:
        manifest["symbols"] = list(manifest["symbol_order"])


def _export_companion_for_targets(
    comp_name: str,
    comp: CompanionProgram,
    *,
    parent_name: str,
    out_dir: Path,
    targets: tuple[ExportTarget, ...],
    shared_weights_layout: Mapping[str, typing.Any],
    weights_sha256: str,
    schedule: TensorSchedule,
    max_plan_bytes: int,
    weight_storage_dtype: str,
    emit_only: bool,
    wasm: WasmCompileOptions,
    webgpu: WebGpuCompileOptions,
) -> ExportArtifact:
    """Emit/compile a companion program (e.g. analytic HVP) sharing the parent's weights.bin."""
    dyn = coerce_dynamic_program(comp.program)
    plan = plan_cuda(
        dyn.program,
        cuda_target_info("sm_80"),
        max_bytes=max_plan_bytes,
        schedule=schedule,
    )
    comp_stem = f"{parent_name}_{comp_name}"
    cpp_path: Path | None = None
    wasm_path: Path | None = None
    js_glue_path: Path | None = None
    wasm_mt_path: Path | None = None
    js_mt_glue_path: Path | None = None
    webgpu_plan_path: Path | None = None
    webgpu_wgsl_path: Path | None = None
    manifest: dict[str, typing.Any] = {
        "name": comp_stem,
        "companion": comp_name,
        "prefix": comp.prefix,
        "targets": list(targets),
    }

    need_cpp = any(t in ("cpu", "wasm", "wasm_mt") for t in targets)
    if need_cpp:
        cpp_core, core_manifest = emit_cpu_resident_dynamic_source(
            plan,
            dynamic_axes=dyn.dynamic_axes,
            symbol_order=dyn.symbol_order,
            static_input_names=dyn.weight_feeds.keys(),
            index_target_symbols=dyn.index_target_symbols,
            weight_storage_dtype=weight_storage_dtype,
            prefix=comp.prefix,
            shared_weights_layout=shared_weights_layout,
        )
        _normalize_manifest_symbols(core_manifest)
        bridge_out = (
            comp.bridge.emit(
                target="wasm" if ("wasm" in targets or "wasm_mt" in targets) else "cpu",
                core_manifest=core_manifest,
                prefix=comp.prefix,
                weights_sha256=weights_sha256,
                export_c_abi=True,
            )
            if comp.bridge is not None
            else AbiBridgeOutput()
        )
        full_cpp = (
            cpp_core + "\n" + bridge_out.source if bridge_out.source else cpp_core
        )
        cpp_path = out_dir / f"{comp_stem}.cpp"
        cpp_path.write_text(full_cpp, encoding="utf-8")
        manifest.update(
            {
                "emitted_steps": int(core_manifest["emitted_steps"]),
                "gemm_steps": int(core_manifest["gemm_steps"]),
                "static_arena_bytes": int(core_manifest["static_arena_bytes"]),
                "symbols": list(core_manifest["symbols"]),
                "symbol_order": list(core_manifest["symbol_order"]),
            }
        )
        if bridge_out.manifest_extra:
            manifest.update(bridge_out.manifest_extra)

        wasm_exports: list[str] | None = None
        extra_wasm_exports: tuple[str, ...] = ()
        if bridge_out.exported_symbols:
            if bridge_out.exclusive_exports:
                wasm_exports = [
                    s if s.startswith("_") else f"_{s}"
                    for s in bridge_out.exported_symbols
                ]
            else:
                extra_wasm_exports = tuple(
                    s if s.startswith("_") else f"_{s}"
                    for s in bridge_out.exported_symbols
                )

        if "wasm" in targets and not emit_only:
            wasm_path, js_glue_path = compile_wasm_cpp(
                cpp_path,
                out_dir,
                stem=comp_stem,
                prefix=comp.prefix,
                eigen_include_dir=wasm.eigen_include_dir,
                emxx=wasm.emxx,
                compiler_cache=wasm.compiler_cache,
                opt_level=wasm.opt_level,
                simd=wasm.simd,
                relaxed_simd=wasm.relaxed_simd,
                strict_fp_contract=wasm.strict_fp_contract,
                threaded=False,
                stack_size_bytes=wasm.stack_size_bytes,
                exported_functions=wasm_exports,
                extra_exported_functions=extra_wasm_exports,
            )
            manifest["wasm"] = {
                "file": wasm_path.name,
                "bytes": wasm_path.stat().st_size,
                "sha256": file_hash(wasm_path),
                "js_glue": js_glue_path.name,
                "js_bytes": js_glue_path.stat().st_size,
                "js_sha256": file_hash(js_glue_path),
            }
        if "wasm_mt" in targets and not emit_only:
            wasm_mt_path, js_mt_glue_path = compile_wasm_cpp(
                cpp_path,
                out_dir,
                stem=comp_stem,
                prefix=comp.prefix,
                eigen_include_dir=wasm.eigen_include_dir,
                emxx=wasm.emxx,
                compiler_cache=wasm.compiler_cache,
                opt_level=wasm.opt_level,
                simd=wasm.simd,
                relaxed_simd=wasm.relaxed_simd,
                strict_fp_contract=wasm.strict_fp_contract,
                threaded=True,
                pthread_pool_size=wasm.pthread_pool_size,
                stack_size_bytes=wasm.stack_size_bytes,
                exported_functions=wasm_exports,
                extra_exported_functions=extra_wasm_exports,
            )
            manifest["wasm_mt"] = {
                "file": wasm_mt_path.name,
                "bytes": wasm_mt_path.stat().st_size,
                "sha256": file_hash(wasm_mt_path),
                "js_glue": js_mt_glue_path.name,
                "js_bytes": js_mt_glue_path.stat().st_size,
                "js_sha256": file_hash(js_mt_glue_path),
                "max_threads": max(1, min(16, int(wasm.pthread_pool_size))),
            }

    if "webgpu" in targets:
        wgsl_name = f"{comp_name}_kernels.wgsl"
        plan_name = f"{comp_name}_webgpu_plan.json"
        gpu_bundle = pack_webgpu_dynamic_bundle(
            plan,
            dynamic_axes=dyn.dynamic_axes,
            symbol_order=dyn.symbol_order,
            weight_feeds=dyn.weight_feeds,
            weight_storage_dtype=weight_storage_dtype,
            shared_weights_layout=shared_weights_layout,
            capabilities=webgpu.capabilities,
            reduction_strategy=webgpu.reduction_strategy,
            out_dir=out_dir,
            wgsl_filename=wgsl_name,
            plan_filename=plan_name,
        )
        webgpu_plan_path = out_dir / plan_name
        webgpu_wgsl_path = out_dir / wgsl_name
        manifest["webgpu"] = {
            "format": gpu_bundle.plan_json["format"],
            "plan_file": webgpu_plan_path.name,
            "plan_bytes": webgpu_plan_path.stat().st_size,
            "plan_sha256": file_hash(webgpu_plan_path),
            "wgsl_file": webgpu_wgsl_path.name,
            "wgsl_bytes": webgpu_wgsl_path.stat().st_size,
            "wgsl_sha256": file_hash(webgpu_wgsl_path),
            "shader_count": int(gpu_bundle.plan_json["shader_count"]),
            "gemm_dispatches": int(gpu_bundle.plan_json["gemm_dispatches"]),
            "scatter_dispatches": int(gpu_bundle.plan_json["scatter_dispatches"]),
            "max_storage_buffers": int(gpu_bundle.plan_json["max_storage_buffers"]),
            "max_workgroup_bytes": int(gpu_bundle.plan_json["max_workgroup_bytes"]),
        }

    return ExportArtifact(
        name=comp_stem,
        targets=targets,
        out_dir=out_dir,
        manifest_path=out_dir / f"{name_or_default(comp_stem)}.manifest.json",
        manifest=manifest,
        weights_path=None,
        weight_shards=(),
        cpp_path=cpp_path,
        wasm_path=wasm_path,
        js_glue_path=js_glue_path,
        wasm_mt_path=wasm_mt_path,
        js_mt_glue_path=js_mt_glue_path,
        webgpu_wgsl_path=webgpu_wgsl_path,
        webgpu_plan_path=webgpu_plan_path,
    )


def name_or_default(name: str) -> str:
    return name or "model"


def export_program(
    program: Program | DynamicProgramLike,
    out_dir: str | Path,
    *,
    target: ExportTarget | Sequence[ExportTarget] = "cpu",
    name: str = "model",
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]] | None = None,
    symbol_order: Sequence[str] | None = None,
    weight_feeds: Mapping[str, typing.Any] | None = None,
    index_target_symbols: Mapping[str, str] | None = None,
    schedule: TensorSchedule = DEFAULT_DYNAMIC_SCHEDULE,
    max_plan_bytes: int = 64 * 1024**3,
    weight_storage_dtype: WeightStorageDtype | str = "float32",
    shard_bytes: int = 0,
    prefix: str = "gqc_",
    bridge: AbiBridge | typing.Literal["auto"] | None = "auto",
    companions: Mapping[str, CompanionProgram] | None = None,
    manifest_metadata: Mapping[str, typing.Any] | None = None,
    fold_static_weights: bool = True,
    emit_only: bool = False,
    cpu: CpuCompileOptions = _DEFAULT_CPU_OPTIONS,
    cuda: CudaCompileOptions = _DEFAULT_CUDA_OPTIONS,
    wasm: WasmCompileOptions = _DEFAULT_WASM_OPTIONS,
    webgpu: WebGpuCompileOptions = _DEFAULT_WEBGPU_OPTIONS,
) -> ExportArtifact:
    """Compile and package *any* TensorIR program into standalone deployment artifacts.

    Accepts a bare :class:`Program` or any :class:`DynamicProgramLike` (including
    :class:`DynamicProgram` and ``mlip.TracedMlipProgram``). Emits one shared
    weight blob (or SHA-256 shards), canonical ``<prefix>model_*`` C ABI binaries,
    optional domain :class:`AbiBridge` entry points, optional companion programs
    sharing ``weights.bin``, and an atomic ``<name>.manifest.json``.
    """
    dyn = coerce_dynamic_program(
        program,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        weight_feeds=weight_feeds,
        index_target_symbols=index_target_symbols,
    )
    targets = _normalize_targets(target)
    has_cuda = "cuda" in targets
    has_universal = "universal" in targets
    has_cpu = "cpu" in targets
    has_wasm = "wasm" in targets
    has_wasm_mt = "wasm_mt" in targets
    has_webgpu = "webgpu" in targets

    resolved_bridge: AbiBridge | None
    if bridge == "auto":
        inferred_prec = (
            str(cuda.gemm_precision)
            if (has_cuda or has_universal)
            else ("fp64" if str(weight_storage_dtype) == "float64" else "fp32")
        )
        if isinstance(program, AbiBridgeProvider):
            resolved_bridge = program.default_abi_bridge(
                targets, name=name, precision_mode=inferred_prec
            )
        elif isinstance(dyn.metadata.get("abi_bridge"), AbiBridge):
            resolved_bridge = typing.cast("AbiBridge", dyn.metadata["abi_bridge"])
        else:
            resolved_bridge = None
    else:
        resolved_bridge = bridge

    if resolved_bridge is not None:
        for t in targets:
            resolved_bridge.validate(dyn, t)

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name) or "model"

    # Determine primary planning target (minimum SM for CUDA/Universal, sm_80 otherwise).
    canonical_archs: tuple[str, ...] = ()
    if has_cuda or has_universal:
        canonical_archs = tuple(normalize_cuda_architecture(a) for a in cuda.archs)
        primary_arch = (
            min(
                canonical_archs,
                key=lambda a: (
                    int(a.removeprefix("sm_"))
                    if a.removeprefix("sm_").isdigit()
                    else 80
                ),
            )
            if canonical_archs
            else "sm_80"
        )
        plan_target = cuda_target_info(primary_arch)
    else:
        plan_target = cuda_target_info("sm_80")

    # Apply the same static-map & linear-chain compaction as compile_dynamic_program
    # before planning when dynamic axes are present.
    from ..opt.optimize import fold_static_weight_subgraphs
    from ..opt.static_support import compact_static_linear_chains
    from ..tensor.dynamic_compile import (
        _canonicalize_transposed_batched_einsums,
        _fold_static_map_runtime_index_ops,
    )

    work_prog = dyn.program
    work_weights = dict(dyn.weight_feeds)
    work_dyn_axes = dict(dyn.dynamic_axes)
    if work_dyn_axes:
        work_prog = _fold_static_map_runtime_index_ops(
            work_prog, weight_feeds=work_weights, dynamic_axes=work_dyn_axes
        )
    if work_weights and fold_static_weights:
        # Preserve any weight inputs referenced by companion programs that share
        # weights.bin, as well as any dynamic-axis inputs.
        companion_inputs: set[str] = set()
        if companions:
            for comp_spec in companions.values():
                comp_dyn = coerce_dynamic_program(comp_spec.program)
                for nd in comp_dyn.program.nodes:
                    if nd.op == "input":
                        companion_inputs.add(str(nd.attrs["name"]))
        work_prog, work_weights = fold_static_weight_subgraphs(
            work_prog,
            work_weights,
            exclude_names=frozenset(work_dyn_axes) | companion_inputs,
        )
    if work_dyn_axes:
        work_prog = compact_static_linear_chains(
            work_prog,
            dynamic_axes=work_dyn_axes,
            weight_feeds=work_weights,
            index_target_symbols=dyn.index_target_symbols,
        )
    if (has_cuda or has_universal) and work_dyn_axes and cuda.enable_node_local_fusion:
        work_prog = _canonicalize_transposed_batched_einsums(work_prog, max_inner=256)

    plan = plan_cuda(
        work_prog,
        plan_target,
        max_bytes=max_plan_bytes,
        schedule=schedule,
    )

    so_path: Path | None = None
    cpp_path: Path | None = None
    cu_path: Path | None = None
    wasm_path: Path | None = None
    js_glue_path: Path | None = None
    wasm_mt_path: Path | None = None
    js_mt_glue_path: Path | None = None
    webgpu_plan_path: Path | None = None
    webgpu_wgsl_path: Path | None = None

    weights_blob: bytes = b""
    weights_sha256: str = ""
    shared_weights_layout: dict[str, typing.Any] = {}
    core_manifest: dict[str, typing.Any] = {}
    manifest: dict[str, typing.Any] = {
        "format": "gqc-export-v1",
        "name": name,
        "prefix": prefix,
        "targets": list(targets),
        "weight_storage_dtype": str(weight_storage_dtype),
    }

    # --- 1. Emit primary core bundle(s) and establish canonical weights.bin ---
    cuda_bundle_src: str | None = None
    cuda_core_manifest: dict[str, typing.Any] | None = None
    cpu_bundle_src: str | None = None
    cpu_core_manifest: dict[str, typing.Any] | None = None

    if has_universal:
        # Emit CUDA first to establish canonical weights.bin, then CPU sharing exact byte offsets.
        cuda_prefix = f"{prefix}u_cuda_" if resolved_bridge is None else prefix
        cpu_prefix = f"{prefix}u_cpu_" if resolved_bridge is None else f"{prefix}u_"
        cuda_core = pack_cuda_resident_dynamic_bundle(
            plan,
            dynamic_axes=work_dyn_axes,
            symbol_order=dyn.symbol_order,
            weight_feeds=work_weights,
            index_target_symbols=dyn.index_target_symbols,
            gemm_precision=cuda.gemm_precision,
            weight_storage_dtype=weight_storage_dtype,
            prefix=cuda_prefix,
            enable_csr_edge_fusion=cuda.enable_csr_edge_fusion,
            enable_node_local_fusion=cuda.enable_node_local_fusion,
        )
        cuda_core_manifest = dict(cuda_core.manifest)
        _normalize_manifest_symbols(cuda_core_manifest)
        weights_blob = cuda_core.weights_blob
        weights_sha256 = str(
            cuda_core_manifest["weights_bin"].get(
                "sha256", hashlib.sha256(weights_blob).hexdigest()
            )
        )
        shared_weights_layout = dict(cuda_core_manifest["weights_bin"])

        cpu_cpp_core, cpu_man = emit_cpu_resident_dynamic_source(
            plan,
            dynamic_axes=work_dyn_axes,
            symbol_order=dyn.symbol_order,
            static_input_names=work_weights.keys(),
            index_target_symbols=dyn.index_target_symbols,
            weight_storage_dtype=weight_storage_dtype,
            prefix=cpu_prefix,
            shared_weights_layout=shared_weights_layout,
        )
        cpu_core_manifest = dict(cpu_man)
        _normalize_manifest_symbols(cpu_core_manifest)
        core_manifest = cpu_core_manifest

        if resolved_bridge is not None:
            cuda_bridge = resolved_bridge.emit(
                target="cuda",
                core_manifest=cuda_core_manifest,
                prefix=cuda_prefix,
                weights_sha256=weights_sha256,
                export_c_abi=True,
            )
            cpu_bridge = resolved_bridge.emit(
                target="cpu",
                core_manifest=cpu_core_manifest,
                prefix=cpu_prefix,
                weights_sha256=weights_sha256,
                export_c_abi=False,
            )
            disp_bridge = resolved_bridge.emit_universal_dispatcher(
                cpu_manifest=cpu_core_manifest,
                cuda_manifest=cuda_core_manifest,
                cpu_prefix=cpu_prefix,
                payload_prefix=f"{prefix}u_",
                weights_sha256=weights_sha256,
            )
            if disp_bridge is None:
                raise ValueError(
                    f"AbiBridge {resolved_bridge.name!r} does not implement emit_universal_dispatcher for target='universal'"
                )
            if disp_bridge.exclusive_exports:
                cuda_bundle_src = cuda_core.cuda_source + "\n" + cuda_bridge.source
                cpu_bundle_src = (
                    cpu_cpp_core + "\n" + cpu_bridge.source + "\n" + disp_bridge.source
                )
                export_syms = disp_bridge.exported_symbols
            else:
                # Dual-ABI coexistence: expose BOTH canonical model.h (<prefix>model_*)
                # and the domain bridge C ABI from the same universal .so.
                cuda_shim = emit_cuda_model_abi_shim(
                    prefix=cuda_prefix,
                    manifest=cuda_core_manifest,
                    default_weights_filename=f"{name}.weights.bin",
                    include_jit_aliases=False,
                )
                disp_model_cpp = emit_universal_model_dispatcher_cpp(
                    cpu_core_manifest,
                    prefix=prefix,
                    cpu_prefix=cpu_prefix,
                    cuda_prefix=cuda_prefix,
                    payload_sym_prefix=f"{prefix}u_",
                    default_weights_filename=f"{name}.weights.bin",
                )
                cuda_bundle_src = (
                    cuda_core.cuda_source + "\n" + cuda_shim + "\n" + cuda_bridge.source
                )
                cpu_bundle_src = (
                    cpu_cpp_core
                    + "\n"
                    + disp_model_cpp
                    + "\n"
                    + cpu_bridge.source
                    + "\n"
                    + disp_bridge.source
                )
                export_syms = (
                    *generic_model_exported_symbols(prefix, include_file_io=True),
                    *disp_bridge.exported_symbols,
                )
            extra_incs = tuple(
                dict.fromkeys(
                    (
                        *cuda_bridge.include_dirs,
                        *cpu_bridge.include_dirs,
                        *disp_bridge.include_dirs,
                    )
                )
            )
            if disp_bridge.manifest_extra:
                manifest.update(disp_bridge.manifest_extra)
        else:
            cuda_shim = emit_cuda_model_abi_shim(
                prefix=cuda_prefix,
                manifest=cuda_core_manifest,
                default_weights_filename=f"{name}.weights.bin",
                include_jit_aliases=False,
            )
            disp_cpp = emit_universal_model_dispatcher_cpp(
                cpu_core_manifest,
                prefix=prefix,
                cpu_prefix=cpu_prefix,
                cuda_prefix=cuda_prefix,
                payload_sym_prefix=f"{prefix}u_",
                default_weights_filename=f"{name}.weights.bin",
            )
            cuda_bundle_src = cuda_core.cuda_source + "\n" + cuda_shim
            cpu_bundle_src = cpu_cpp_core + "\n" + disp_cpp
            extra_incs = ()
            export_syms = generic_model_exported_symbols(prefix, include_file_io=True)

        # Write weights before compiling/linking.
        single_w_name = f"{name}.weights.bin" if shard_bytes <= 0 else None
        weights_path, weight_shards = write_weight_shards(
            out_root,
            weights_blob,
            shard_bytes=shard_bytes,
            single_filename=single_w_name,
        )

        stage_tag = f".tmp.{os.getpid()}.{id(cuda_core)}"
        tmp_cu = out_root / f"{name}{stage_tag}.cu"
        tmp_payload_so = out_root / f"{name}{stage_tag}.cuda_payload.so"
        tmp_payload_asm = out_root / f"{name}{stage_tag}.payload.S"
        tmp_ver_script = out_root / f"{name}{stage_tag}.exports.map"
        tmp_cpp = out_root / f"{name}{stage_tag}.cpp"
        tmp_so = out_root / f"{name}{stage_tag}.so"
        payload_bytes = 0
        used_openmp = False

        try:
            tmp_cu.write_text(cuda_bundle_src, encoding="utf-8")
            tmp_cpp.write_text(cpu_bundle_src, encoding="utf-8")
            if not emit_only:
                payload_soname = (
                    f"gqc_cuda_payload_{safe_name}_{weights_sha256[:12]}.so"
                )
                compile_cuda_shared_library(
                    tmp_cu,
                    tmp_payload_so,
                    options=cuda,
                    include_dirs=extra_incs,
                    uses_cusolver=bool(cuda_core_manifest.get("uses_cusolver")),
                    soname=payload_soname,
                    bsymbolic=True,
                    require_nvcc_on_path=True,
                )
                payload_bytes = tmp_payload_so.stat().st_size
                tmp_payload_asm.write_text(
                    build_payload_incbin_asm(tmp_payload_so, sym_prefix=f"{prefix}u_"),
                    encoding="utf-8",
                )
                ver_script: Path | None = None
                if export_syms:
                    tmp_ver_script.write_text(
                        build_linker_version_script(export_syms), encoding="utf-8"
                    )
                    ver_script = tmp_ver_script
                _, used_openmp = compile_cpu_shared_library(
                    tmp_cpp,
                    tmp_so,
                    options=cpu,
                    include_dirs=extra_incs,
                    extra_sources=(tmp_payload_asm,),
                    version_script_path=ver_script,
                )
                so_path = out_root / f"{name}.so"
                os.replace(tmp_so, so_path)
            if cpu.keep_source or emit_only:
                cpp_path = out_root / f"{name}.cpp"
                os.replace(tmp_cpp, cpp_path)
            if cuda.keep_source or emit_only:
                cu_path = out_root / f"{name}.cu"
                os.replace(tmp_cu, cu_path)
        finally:
            for p in (
                tmp_cu,
                tmp_payload_so,
                tmp_payload_asm,
                tmp_ver_script,
                tmp_cpp,
                tmp_so,
            ):
                p.unlink(missing_ok=True)

        manifest.update(
            {
                "openmp": used_openmp,
                "cuda_archs": list(canonical_archs),
                "cuda_payload_bytes": payload_bytes,
                "compiler_plan": {
                    "cuda_cublas_gemm_count": cuda_core_manifest.get(
                        "cublas_gemm_count", 0
                    ),
                    "cpu_gemm_steps": cpu_core_manifest.get("gemm_steps", 0),
                    "cpu_emitted_steps": cpu_core_manifest.get("emitted_steps", 0),
                },
            }
        )

    elif has_cuda:
        cuda_core = pack_cuda_resident_dynamic_bundle(
            plan,
            dynamic_axes=work_dyn_axes,
            symbol_order=dyn.symbol_order,
            weight_feeds=work_weights,
            index_target_symbols=dyn.index_target_symbols,
            gemm_precision=cuda.gemm_precision,
            weight_storage_dtype=weight_storage_dtype,
            prefix=prefix,
            enable_csr_edge_fusion=cuda.enable_csr_edge_fusion,
            enable_node_local_fusion=cuda.enable_node_local_fusion,
        )
        cuda_core_manifest = dict(cuda_core.manifest)
        _normalize_manifest_symbols(cuda_core_manifest)
        core_manifest = cuda_core_manifest
        weights_blob = cuda_core.weights_blob
        weights_sha256 = str(
            cuda_core_manifest["weights_bin"].get(
                "sha256", hashlib.sha256(weights_blob).hexdigest()
            )
        )
        shared_weights_layout = dict(cuda_core_manifest["weights_bin"])

        if resolved_bridge is not None:
            b_out = resolved_bridge.emit(
                target="cuda",
                core_manifest=cuda_core_manifest,
                prefix=prefix,
                weights_sha256=weights_sha256,
                export_c_abi=True,
            )
            if b_out.exclusive_exports:
                cuda_bundle_src = cuda_core.cuda_source + "\n" + b_out.source
            else:
                cuda_shim = emit_cuda_model_abi_shim(
                    prefix=prefix,
                    manifest=cuda_core_manifest,
                    default_weights_filename=f"{name}.weights.bin",
                    include_jit_aliases=False,
                )
                cuda_bundle_src = (
                    cuda_core.cuda_source + "\n" + cuda_shim + "\n" + b_out.source
                )
            extra_incs = b_out.include_dirs
            if b_out.manifest_extra:
                manifest.update(b_out.manifest_extra)
        else:
            cuda_shim = emit_cuda_model_abi_shim(
                prefix=prefix,
                manifest=cuda_core_manifest,
                default_weights_filename=f"{name}.weights.bin",
                include_jit_aliases=False,
            )
            cuda_bundle_src = cuda_core.cuda_source + "\n" + cuda_shim
            extra_incs = ()

        single_w_name = f"{name}.weights.bin" if shard_bytes <= 0 else None
        weights_path, weight_shards = write_weight_shards(
            out_root,
            weights_blob,
            shard_bytes=shard_bytes,
            single_filename=single_w_name,
        )

        stage_tag = f".tmp.{os.getpid()}.{id(cuda_core)}"
        tmp_cu = out_root / f"{name}{stage_tag}.cu"
        tmp_so = out_root / f"{name}{stage_tag}.so"
        try:
            tmp_cu.write_text(cuda_bundle_src, encoding="utf-8")
            if not emit_only:
                compile_cuda_shared_library(
                    tmp_cu,
                    tmp_so,
                    options=cuda,
                    include_dirs=extra_incs,
                    uses_cusolver=bool(cuda_core_manifest.get("uses_cusolver")),
                )
                so_path = out_root / f"{name}.so"
                os.replace(tmp_so, so_path)
            if cuda.keep_source or emit_only:
                cu_path = out_root / f"{name}.cu"
                os.replace(tmp_cu, cu_path)
        finally:
            tmp_cu.unlink(missing_ok=True)
            tmp_so.unlink(missing_ok=True)

        manifest.update(
            {
                "cuda_archs": list(canonical_archs),
                "compiler_plan": {
                    "cublas_gemm_count": cuda_core_manifest.get("cublas_gemm_count", 0),
                    "node_local_region_count": cuda_core_manifest.get(
                        "node_local_region_count", 0
                    ),
                    "csr_edge_fused": cuda_core_manifest.get("csr_edge_fused", False),
                    "bss_inline_edge_fused": cuda_core_manifest.get(
                        "bss_inline_edge_fused", False
                    ),
                    "edge_demat_fused": cuda_core_manifest.get(
                        "edge_demat_fused", False
                    ),
                    "edge_demat_saved_e_slots": cuda_core_manifest.get(
                        "edge_demat_saved_e_slots", 0
                    ),
                    "node_local_fused_steps": cuda_core_manifest.get(
                        "node_local_fused_steps", 0
                    ),
                    "dynamic_workspace_slots": len(
                        cuda_core_manifest.get("dynamic_inputs", {})
                    ),
                    "static_arena_bytes": cuda_core_manifest.get(
                        "static_arena_bytes", 0
                    ),
                    "uses_cusolver": bool(
                        cuda_core_manifest.get("uses_cusolver", False)
                    ),
                },
            }
        )

    else:
        # CPU, WASM, WASM-MT, and/or WebGPU targets.
        need_cpp = has_cpu or has_wasm or has_wasm_mt
        if need_cpp:
            cpu_core = pack_cpu_resident_dynamic_bundle(
                plan,
                dynamic_axes=work_dyn_axes,
                symbol_order=dyn.symbol_order,
                weight_feeds=work_weights,
                index_target_symbols=dyn.index_target_symbols,
                weight_storage_dtype=weight_storage_dtype,
                prefix=prefix,
            )
            cpu_core_manifest = dict(cpu_core.manifest)
            _normalize_manifest_symbols(cpu_core_manifest)
            core_manifest = cpu_core_manifest
            weights_blob = cpu_core.weights_blob
            weights_sha256 = str(
                cpu_core_manifest["weights_bin"].get(
                    "sha256", hashlib.sha256(weights_blob).hexdigest()
                )
            )
            shared_weights_layout = dict(cpu_core_manifest["weights_bin"])

            bridge_target: typing.Literal["cpu", "wasm"] = (
                "wasm" if (has_wasm or has_wasm_mt) and not has_cpu else "cpu"
            )
            if resolved_bridge is not None:
                b_out = resolved_bridge.emit(
                    target=bridge_target,
                    core_manifest=cpu_core_manifest,
                    prefix=prefix,
                    weights_sha256=weights_sha256,
                    export_c_abi=True,
                )
                if has_cpu and not b_out.exclusive_exports:
                    model_extras = emit_cpu_model_abi_extras(
                        cpu_core_manifest,
                        prefix=prefix,
                        default_weights_filename=f"{name}.weights.bin",
                    )
                    extra_src = model_extras + "\n" + b_out.source
                else:
                    extra_src = b_out.source
                extra_incs = b_out.include_dirs
                if b_out.manifest_extra:
                    manifest.update(b_out.manifest_extra)
            else:
                b_out = AbiBridgeOutput()
                extra_src = (
                    emit_cpu_model_abi_extras(
                        cpu_core_manifest,
                        prefix=prefix,
                        default_weights_filename=f"{name}.weights.bin",
                    )
                    if has_cpu
                    else ""
                )
                extra_incs = ()

            cpu_bundle_src = (
                cpu_core.cpp_source + "\n" + extra_src
                if extra_src
                else cpu_core.cpp_source
            )
            single_w_name = f"{name}.weights.bin" if shard_bytes <= 0 else None
            weights_path, weight_shards = write_weight_shards(
                out_root,
                weights_blob,
                shard_bytes=shard_bytes,
                single_filename=single_w_name,
            )

            stage_tag = f".tmp.{os.getpid()}.{id(cpu_core)}"
            tmp_cpp = out_root / f"{name}{stage_tag}.cpp"
            tmp_so = out_root / f"{name}{stage_tag}.so"
            try:
                tmp_cpp.write_text(cpu_bundle_src, encoding="utf-8")
                if has_cpu and not emit_only:
                    _, used_openmp = compile_cpu_shared_library(
                        tmp_cpp,
                        tmp_so,
                        options=cpu,
                        include_dirs=extra_incs,
                    )
                    so_path = out_root / f"{name}.so"
                    os.replace(tmp_so, so_path)
                    manifest["openmp"] = used_openmp
                if cpu.keep_source or has_wasm or has_wasm_mt or emit_only:
                    cpp_path = out_root / f"{name}.cpp"
                    os.replace(tmp_cpp, cpp_path)
            finally:
                tmp_cpp.unlink(missing_ok=True)
                tmp_so.unlink(missing_ok=True)

            # Compile WASM / WASM-MT when requested.
            if (has_wasm or has_wasm_mt) and not emit_only:
                assert cpp_path is not None
                wasm_exports: list[str] | None = None
                extra_wasm_exports: tuple[str, ...] = ()
                if b_out.exported_symbols:
                    if b_out.exclusive_exports:
                        wasm_exports = [
                            s if s.startswith("_") else f"_{s}"
                            for s in b_out.exported_symbols
                        ]
                    else:
                        extra_wasm_exports = tuple(
                            s if s.startswith("_") else f"_{s}"
                            for s in b_out.exported_symbols
                        )
                if has_wasm:
                    wasm_path, js_glue_path = compile_wasm_cpp(
                        cpp_path,
                        out_root,
                        stem=name,
                        prefix=prefix,
                        eigen_include_dir=wasm.eigen_include_dir,
                        emxx=wasm.emxx,
                        compiler_cache=wasm.compiler_cache,
                        opt_level=wasm.opt_level,
                        simd=wasm.simd,
                        relaxed_simd=wasm.relaxed_simd,
                        strict_fp_contract=wasm.strict_fp_contract,
                        threaded=False,
                        stack_size_bytes=wasm.stack_size_bytes,
                        exported_functions=wasm_exports,
                        extra_exported_functions=extra_wasm_exports,
                    )
                    manifest["wasm"] = {
                        "file": wasm_path.name,
                        "bytes": wasm_path.stat().st_size,
                        "sha256": file_hash(wasm_path),
                        "js_glue": js_glue_path.name,
                        "js_bytes": js_glue_path.stat().st_size,
                        "js_sha256": file_hash(js_glue_path),
                    }
                if has_wasm_mt:
                    wasm_mt_path, js_mt_glue_path = compile_wasm_cpp(
                        cpp_path,
                        out_root,
                        stem=name,
                        prefix=prefix,
                        eigen_include_dir=wasm.eigen_include_dir,
                        emxx=wasm.emxx,
                        compiler_cache=wasm.compiler_cache,
                        opt_level=wasm.opt_level,
                        simd=wasm.simd,
                        relaxed_simd=wasm.relaxed_simd,
                        strict_fp_contract=wasm.strict_fp_contract,
                        threaded=True,
                        pthread_pool_size=wasm.pthread_pool_size,
                        stack_size_bytes=wasm.stack_size_bytes,
                        exported_functions=wasm_exports,
                        extra_exported_functions=extra_wasm_exports,
                    )
                    manifest["wasm_mt"] = {
                        "file": wasm_mt_path.name,
                        "bytes": wasm_mt_path.stat().st_size,
                        "sha256": file_hash(wasm_mt_path),
                        "js_glue": js_mt_glue_path.name,
                        "js_bytes": js_mt_glue_path.stat().st_size,
                        "js_sha256": file_hash(js_mt_glue_path),
                        "max_threads": max(1, min(16, int(wasm.pthread_pool_size))),
                    }
        else:
            # Pure WebGPU target: pack canonical shared weights via CPU resident packer
            # so WebGPU weights.bin layout stays byte-identical to CPU/WASM/CUDA.
            w_core = pack_cpu_resident_dynamic_bundle(
                plan,
                dynamic_axes=work_dyn_axes,
                symbol_order=dyn.symbol_order,
                weight_feeds=work_weights,
                index_target_symbols=dyn.index_target_symbols,
                weight_storage_dtype=weight_storage_dtype,
                prefix=prefix,
            )
            weights_blob = w_core.weights_blob
            weights_sha256 = str(
                w_core.manifest["weights_bin"].get(
                    "sha256", hashlib.sha256(weights_blob).hexdigest()
                )
            )
            shared_weights_layout = dict(w_core.manifest["weights_bin"])
            wgsl_name = webgpu.wgsl_filename or f"{name}.wgsl"
            plan_name = webgpu.plan_filename or f"{name}.webgpu_plan.json"
            gpu_bundle = pack_webgpu_dynamic_bundle(
                plan,
                dynamic_axes=work_dyn_axes,
                symbol_order=dyn.symbol_order,
                weight_feeds=work_weights,
                weight_storage_dtype=weight_storage_dtype,
                shared_weights_layout=shared_weights_layout,
                capabilities=webgpu.capabilities,
                reduction_strategy=webgpu.reduction_strategy,
                out_dir=out_root,
                wgsl_filename=wgsl_name,
                plan_filename=plan_name,
            )
            core_manifest = dict(gpu_bundle.plan_json)
            core_manifest.setdefault("weights_bin", shared_weights_layout)
            _normalize_manifest_symbols(core_manifest)
            single_w_name = f"{name}.weights.bin" if shard_bytes <= 0 else None
            weights_path, weight_shards = write_weight_shards(
                out_root,
                weights_blob,
                shard_bytes=shard_bytes,
                single_filename=single_w_name,
            )
            webgpu_plan_path = out_root / plan_name
            webgpu_wgsl_path = out_root / wgsl_name
            manifest["webgpu"] = {
                "format": gpu_bundle.plan_json["format"],
                "plan_file": webgpu_plan_path.name,
                "plan_bytes": webgpu_plan_path.stat().st_size,
                "plan_sha256": file_hash(webgpu_plan_path),
                "wgsl_file": webgpu_wgsl_path.name,
                "wgsl_bytes": webgpu_wgsl_path.stat().st_size,
                "wgsl_sha256": file_hash(webgpu_wgsl_path),
                "shader_count": int(gpu_bundle.plan_json["shader_count"]),
                "gemm_dispatches": int(gpu_bundle.plan_json["gemm_dispatches"]),
                "scatter_dispatches": int(gpu_bundle.plan_json["scatter_dispatches"]),
                "max_storage_buffers": int(gpu_bundle.plan_json["max_storage_buffers"]),
                "max_workgroup_bytes": int(gpu_bundle.plan_json["max_workgroup_bytes"]),
            }

    # --- 2. Optional combined WebGPU emission alongside CPU/WASM/CUDA/Universal ---
    if has_webgpu and webgpu_wgsl_path is None:
        wgsl_name = webgpu.wgsl_filename or f"{name}.wgsl"
        plan_name = webgpu.plan_filename or f"{name}.webgpu_plan.json"
        gpu_bundle = pack_webgpu_dynamic_bundle(
            plan,
            dynamic_axes=work_dyn_axes,
            symbol_order=dyn.symbol_order,
            weight_feeds=work_weights,
            weight_storage_dtype=weight_storage_dtype,
            shared_weights_layout=shared_weights_layout or None,
            capabilities=webgpu.capabilities,
            reduction_strategy=webgpu.reduction_strategy,
            out_dir=out_root,
            wgsl_filename=wgsl_name,
            plan_filename=plan_name,
        )
        webgpu_plan_path = out_root / plan_name
        webgpu_wgsl_path = out_root / wgsl_name
        manifest["webgpu"] = {
            "format": gpu_bundle.plan_json["format"],
            "plan_file": webgpu_plan_path.name,
            "plan_bytes": webgpu_plan_path.stat().st_size,
            "plan_sha256": file_hash(webgpu_plan_path),
            "wgsl_file": webgpu_wgsl_path.name,
            "wgsl_bytes": webgpu_wgsl_path.stat().st_size,
            "wgsl_sha256": file_hash(webgpu_wgsl_path),
            "shader_count": int(gpu_bundle.plan_json["shader_count"]),
            "gemm_dispatches": int(gpu_bundle.plan_json["gemm_dispatches"]),
            "scatter_dispatches": int(gpu_bundle.plan_json["scatter_dispatches"]),
            "max_storage_buffers": int(gpu_bundle.plan_json["max_storage_buffers"]),
            "max_workgroup_bytes": int(gpu_bundle.plan_json["max_workgroup_bytes"]),
        }

    # --- 3. Optional companion programs (e.g. analytic HVP) sharing weights.bin ---
    companion_artifacts: dict[str, ExportArtifact] = {}
    if companions:
        for comp_key, comp_spec in companions.items():
            comp_art = _export_companion_for_targets(
                comp_key,
                comp_spec,
                parent_name=name,
                out_dir=out_root,
                targets=targets,
                shared_weights_layout=shared_weights_layout,
                weights_sha256=weights_sha256,
                schedule=schedule,
                max_plan_bytes=max_plan_bytes,
                weight_storage_dtype=str(weight_storage_dtype),
                emit_only=emit_only,
                wasm=wasm,
                webgpu=webgpu,
            )
            companion_artifacts[comp_key] = comp_art
            manifest.setdefault("companions", {})[comp_key] = comp_art.manifest

    # --- 4. Populate canonical manifest fields and persist atomically ---
    for key in (
        "symbols",
        "symbol_order",
        "trace_extents",
        "static_arena_bytes",
        "emitted_steps",
        "gemm_steps",
        "dynamic_inputs",
        "outputs",
        "weights_bin",
    ):
        if key in core_manifest and key not in manifest:
            manifest[key] = core_manifest[key]
    _normalize_manifest_symbols(manifest)

    if so_path is not None and so_path.is_file():
        manifest["so_file"] = so_path.name
        manifest["so_bytes"] = so_path.stat().st_size
        manifest["so_sha256"] = file_hash(so_path)
    manifest["weights"] = {
        "file": weights_path.name if weights_path is not None else None,
        "total_bytes": len(weights_blob),
        "sha256": weights_sha256,
        "shards": [
            {"file": s.file, "bytes": s.nbytes, "sha256": s.sha256}
            for s in weight_shards
        ],
    }
    if weights_path is not None:
        manifest["weights_file"] = weights_path.name
        manifest["weights_bytes"] = len(weights_blob)
        manifest["weights_sha256"] = weights_sha256
    if resolved_bridge is not None:
        manifest["abi_bridge"] = resolved_bridge.name
    if dyn.metadata:
        serializable_meta = {
            k: v for k, v in dyn.metadata.items() if not isinstance(v, AbiBridge)
        }
        if serializable_meta:
            manifest.setdefault("metadata", {}).update(serializable_meta)
    if manifest_metadata:
        manifest.update(manifest_metadata)

    manifest_path = out_root / f"{name}.manifest.json"
    atomic_json(manifest_path, manifest)

    return ExportArtifact(
        name=name,
        targets=targets,
        out_dir=out_root,
        manifest_path=manifest_path,
        manifest=manifest,
        weights_path=weights_path,
        weight_shards=weight_shards,
        so_path=so_path,
        cpp_path=cpp_path,
        cu_path=cu_path,
        wasm_path=wasm_path,
        js_glue_path=js_glue_path,
        wasm_mt_path=wasm_mt_path,
        js_mt_glue_path=js_mt_glue_path,
        webgpu_wgsl_path=webgpu_wgsl_path,
        webgpu_plan_path=webgpu_plan_path,
        companions=companion_artifacts,
    )


__all__ = [
    "AbiBridge",
    "AbiBridgeOutput",
    "AbiBridgeProvider",
    "CompanionProgram",
    "CpuCompileOptions",
    "CudaCompileOptions",
    "DynamicProgram",
    "DynamicProgramLike",
    "ExportArtifact",
    "ExportTarget",
    "WasmCompileOptions",
    "WebGpuCompileOptions",
    "WeightShardInfo",
    "coerce_dynamic_program",
    "compile_cpu_shared_library",
    "compile_cuda_shared_library",
    "cxx_supports_openmp",
    "export_program",
    "find_cxx_compiler",
    "generic_model_exported_symbols",
    "generic_wasm_exported_functions",
    "write_weight_shards",
]
