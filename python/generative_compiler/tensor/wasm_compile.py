"""Generic TensorIR WASM32 SIMD128 AOT compiler and exporter.

Compiles any dynamic-extent :class:`~generative_compiler.tensor.program.Program`
or emitted :class:`~generative_compiler.tensor.cpu_resident_emit.CpuResidentBundle`
into an ES-module WASM32 SIMD128 bundle exposing the model-agnostic
``<prefix>model_*`` resident C ABI (including zero-copy ``<prefix>model_run_bound``),
with optional Emscripten pthreads (WASM-MT), Eigen GEMM acceleration, and
opt-in WebAssembly Relaxed SIMD FMA.

Domain-specific exporters (such as MLIP) delegate to :func:`compile_wasm_cpp`
and append their domain wrapper entry points rather than duplicating Emscripten
build logic.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import typing
from dataclasses import dataclass
from pathlib import Path

from generative_compiler.common.paths import asset_path

if typing.TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .cuda_plan import TensorSchedule
    from .dynamic_symbolic import DynamicAxisSpec
    from .export import DynamicProgramLike
    from .program import Program


def generic_wasm_exported_functions(prefix: str = "gqc_") -> tuple[str, ...]:
    """Return the standard Emscripten exported symbol list for a generic TensorIR bundle."""
    return (
        "_malloc",
        "_free",
        f"_{prefix}model_create",
        f"_{prefix}model_destroy",
        f"_{prefix}model_static_arena_bytes",
        f"_{prefix}model_dynamic_arena_bytes",
        f"_{prefix}model_weights_bytes",
        f"_{prefix}model_load_weights",
        f"_{prefix}model_prepare",
        f"_{prefix}model_slot_ptr",
        f"_{prefix}model_slot_bytes",
        f"_{prefix}model_run",
        f"_{prefix}model_run_bound",
    )


@dataclass(frozen=True)
class WasmProgramArtifact:
    """Exported generic dynamic TensorIR C++17 / WASM32 SIMD128 bundle on disk."""

    name: str
    out_dir: Path
    cpp_path: Path
    weights_path: Path
    manifest_path: Path
    manifest: dict[str, typing.Any]
    wasm_path: Path | None = None
    js_glue_path: Path | None = None
    wasm_mt_path: Path | None = None
    js_mt_glue_path: Path | None = None


def compile_wasm_cpp(
    cpp_path: str | Path,
    out_dir: str | Path,
    *,
    stem: str,
    prefix: str = "gqc_",
    tensor_include_dir: str | Path | None = None,
    eigen_include_dir: str | Path | None = None,
    emxx: str = "em++",
    compiler_cache: str | None = "ccache",
    opt_level: str = "-O3",
    simd: bool = True,
    relaxed_simd: bool = False,
    strict_fp_contract: bool | None = None,
    threaded: bool = False,
    pthread_pool_size: int = 4,
    stack_size_bytes: int = 1_048_576,
    exported_functions: Sequence[str] | None = None,
    extra_exported_functions: Sequence[str] = (),
) -> tuple[Path, Path]:
    """Compile a generated dynamic TensorIR C++17 source into an ES-module WASM32 bundle.

    Parameters
    ----------
    cpp_path:
        Path to the emitted C++17 source (e.g. from ``compile_dynamic_program``
        or a domain wrapper appending extra ``extern "C"`` entry points).
    out_dir:
        Output directory for ``<stem>[_mt].mjs`` and ``<stem>[_mt].wasm``.
    stem:
        Base filename stem (``_mt`` is appended automatically when ``threaded=True``).
    prefix:
        C symbol prefix of the generic ``<prefix>model_*`` ABI when
        ``exported_functions`` is not explicitly overridden.
    simd:
        Enable WebAssembly SIMD128 (``-msimd128``, default ``True``).
    relaxed_simd:
        Opt-in WebAssembly Relaxed SIMD hardware FMA
        (``-mrelaxed-simd -DGENERATIVEQC_WASM_RELAXED_FMA``). Requires ``simd=True``.
    strict_fp_contract:
        When ``True``, passes ``-ffp-contract=off`` for exact separate multiply-add
        semantics. Defaults to ``not relaxed_simd``.
    threaded:
        Enable Emscripten pthreads (WASM-MT) and ``GENERATIVEQC_CPU_RESIDENT_THREADS``.
    exported_functions:
        Complete list of exported symbols. When omitted, exports the generic
        ``<prefix>model_*`` ABI plus ``extra_exported_functions``.
    """
    src_path = Path(cpp_path)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    if relaxed_simd and not simd:
        raise ValueError("relaxed_simd=True requires simd=True")
    if stack_size_bytes < 65536:
        raise ValueError("stack_size_bytes must be at least 65536")

    inc_dir = (
        Path(tensor_include_dir)
        if tensor_include_dir is not None
        else asset_path("src/tensor")
    )
    out_stem = f"{stem}_mt" if threaded else stem
    js_path = out_root / f"{out_stem}.mjs"
    wasm_path = out_root / f"{out_stem}.wasm"

    if exported_functions is not None:
        sym_list = list(exported_functions)
    else:
        seen: set[str] = set()
        sym_list = []
        for fn_name in (
            *generic_wasm_exported_functions(prefix),
            *extra_exported_functions,
        ):
            if fn_name not in seen:
                seen.add(fn_name)
                sym_list.append(fn_name)
    exported_fns = json.dumps(sym_list)

    use_strict_fp = (
        (not relaxed_simd) if strict_fp_contract is None else strict_fp_contract
    )
    base_flags: list[str] = [
        "-std=c++17",
        opt_level,
        "-fno-exceptions",
        "-I",
        str(inc_dir),
    ]
    if simd:
        base_flags.append("-msimd128")
    if relaxed_simd:
        base_flags.extend(["-mrelaxed-simd", "-DGENERATIVEQC_WASM_RELAXED_FMA"])
    if use_strict_fp:
        base_flags.append("-ffp-contract=off")

    pool_n = max(1, min(16, int(pthread_pool_size))) if threaded else 1
    if threaded:
        base_flags.extend(
            [
                "-pthread",
                "-DGENERATIVEQC_CPU_RESIDENT_THREADS",
                # Spawn at most pool_n worker threads (+1 calling thread) so
                # synchronous calls never oversubscribe Emscripten's pthread pool.
                f"-DGENERATIVEQC_CPU_RESIDENT_MAX_THREADS={pool_n + 1}u",
            ]
        )
    if eigen_include_dir is not None:
        base_flags.extend(
            [
                "-DGENERATIVEQC_CPU_RESIDENT_USE_EIGEN",
                "-DEIGEN_NO_DEBUG",
                # Bound Eigen's alloca scratch so GEMM panels never overflow the
                # WASM linear stack.
                "-DEIGEN_STACK_ALLOCATION_LIMIT=32768",
                "-I",
                str(eigen_include_dir),
            ]
        )

    initial_mem = 67108864 if threaded else 33554432
    # Keep WASM-MT at 2 GiB (cross-browser SharedArrayBuffer safety, including Safari)
    # while allowing WASM-ST to grow up to 4 GiB wasm32 linear memory.
    max_mem = 2147483648 if threaded else 4294967296
    link_flags: list[str] = [
        "-sMODULARIZE=1",
        "-sEXPORT_ES6=1",
        "-sALLOW_MEMORY_GROWTH=1",
        f"-sINITIAL_MEMORY={initial_mem}",
        f"-sMAXIMUM_MEMORY={max_mem}",
        f"-sSTACK_SIZE={int(stack_size_bytes)}",
        "-sENVIRONMENT=web,worker,node",
        f"-sEXPORTED_FUNCTIONS={exported_fns}",
        '-sEXPORTED_RUNTIME_METHODS=["HEAPU8","HEAP32","HEAPF64"]',
    ]
    if threaded:
        link_flags.extend(
            [
                "-pthread",
                "-sUSE_PTHREADS=1",
                "-sSHARED_MEMORY=1",
                f"-sPTHREAD_POOL_SIZE={pool_n}",
            ]
        )

    env = dict(os.environ)
    use_ccache = bool(compiler_cache and shutil.which(compiler_cache))
    # Binaryen's wasm-opt -O2/-O3 exhibits superlinear compile time on very large
    # single-function AOT graphs (> 2 MB C++). Splitting compilation (-c at full
    # Clang -O3 -msimd128, cacheable by ccache) from linking (-O1) preserves full
    # LLVM SIMD128 codegen while avoiding quadratic wasm-opt link times.
    large_aot = src_path.stat().st_size > 2_000_000
    if large_aot:
        obj_path = out_root / f"{out_stem}.o"
        compile_cmd: list[str] = (
            [compiler_cache] if use_ccache and compiler_cache else []
        )
        compile_cmd.extend(
            [emxx, *base_flags, "-c", str(src_path), "-o", str(obj_path)]
        )
        link_cmd: list[str] = [emxx, "-O1"]
        if simd:
            link_cmd.append("-msimd128")
        if relaxed_simd:
            link_cmd.append("-mrelaxed-simd")
        link_cmd.extend([str(obj_path), "-o", str(js_path), *link_flags])
        try:
            subprocess.run(compile_cmd, check=True, env=env)
            subprocess.run(link_cmd, check=True, env=env)
        finally:
            obj_path.unlink(missing_ok=True)
    else:
        cmd: list[str] = [compiler_cache] if use_ccache and compiler_cache else []
        cmd.extend([emxx, *base_flags, str(src_path), "-o", str(js_path), *link_flags])
        subprocess.run(cmd, check=True, env=env)
    if not wasm_path.is_file():
        raise RuntimeError(f"Emscripten did not emit expected WASM binary {wasm_path}")
    return wasm_path, js_path


def export_wasm_program(
    program: Program | DynamicProgramLike,
    out_dir: str | Path,
    *,
    name: str = "model",
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]] | None = None,
    symbol_order: Sequence[str] | None = None,
    weight_feeds: Mapping[str, typing.Any] | None = None,
    index_target_symbols: Mapping[str, str] | None = None,
    schedule: TensorSchedule | None = None,
    weight_storage_dtype: str = "float32",
    prefix: str = "gqc_",
    extra_cpp: str = "",
    compile_wasm: bool = False,
    compile_wasm_mt: bool = False,
    relaxed_simd: bool = False,
    pthread_pool_size: int = 4,
    tensor_include_dir: str | Path | None = None,
    eigen_include_dir: str | Path | None = None,
    emxx: str = "em++",
    compiler_cache: str | None = "ccache",
    extra_exported_functions: Sequence[str] = (),
) -> WasmProgramArtifact:
    """Thin convenience wrapper around :func:`~generative_compiler.tensor.export.export_program` for WASM32 SIMD128."""
    from .dynamic_compile import DEFAULT_DYNAMIC_SCHEDULE
    from .export import (
        AbiBridgeOutput,
        DynamicProgram,
        ExportTarget,
        WasmCompileOptions,
        export_program,
    )

    targets: list[ExportTarget] = []
    if compile_wasm:
        targets.append("wasm")
    if compile_wasm_mt:
        targets.append("wasm_mt")
    emit_only = not targets
    if not targets:
        targets.append("wasm")

    bridge = None
    if extra_cpp or extra_exported_functions:
        extra_src = extra_cpp
        extra_syms = tuple(extra_exported_functions)

        class _InlineExtraCppBridge:
            @property
            def name(self) -> str:
                return "inline_wasm_extra"

            def validate(self, program: DynamicProgram, target: ExportTarget) -> None:
                _ = (program, target)
                return None

            def emit(
                self,
                *,
                target: typing.Literal["cpu", "cuda", "wasm"],
                core_manifest: Mapping[str, typing.Any],
                prefix: str,
                weights_sha256: str,
                export_c_abi: bool = True,
            ) -> AbiBridgeOutput:
                return AbiBridgeOutput(
                    source=extra_src,
                    exported_symbols=extra_syms,
                    exclusive_exports=False,
                )

            def emit_universal_dispatcher(
                self,
                *,
                cpu_manifest: Mapping[str, typing.Any],
                cuda_manifest: Mapping[str, typing.Any],
                cpu_prefix: str,
                payload_prefix: str,
                weights_sha256: str,
            ) -> AbiBridgeOutput | None:
                return None

        bridge = _InlineExtraCppBridge()

    # Preserve custom tensor_include_dir override if passed explicitly.
    if tensor_include_dir is not None and not emit_only:
        art = export_program(
            program,
            out_dir,
            target=tuple(targets),
            name=name,
            dynamic_axes=dynamic_axes,
            symbol_order=symbol_order,
            weight_feeds=weight_feeds,
            index_target_symbols=index_target_symbols,
            schedule=DEFAULT_DYNAMIC_SCHEDULE if schedule is None else schedule,
            weight_storage_dtype=weight_storage_dtype,
            prefix=prefix,
            bridge=bridge,
            emit_only=True,
        )
        assert art.cpp_path is not None and art.weights_path is not None
        wasm_path: Path | None = None
        js_glue_path: Path | None = None
        wasm_mt_path: Path | None = None
        js_mt_glue_path: Path | None = None
        if compile_wasm:
            wasm_path, js_glue_path = compile_wasm_cpp(
                art.cpp_path,
                art.out_dir,
                stem=name,
                prefix=prefix,
                tensor_include_dir=tensor_include_dir,
                eigen_include_dir=eigen_include_dir,
                emxx=emxx,
                compiler_cache=compiler_cache,
                relaxed_simd=relaxed_simd,
                threaded=False,
                extra_exported_functions=extra_exported_functions,
            )
        if compile_wasm_mt:
            wasm_mt_path, js_mt_glue_path = compile_wasm_cpp(
                art.cpp_path,
                art.out_dir,
                stem=name,
                prefix=prefix,
                tensor_include_dir=tensor_include_dir,
                eigen_include_dir=eigen_include_dir,
                emxx=emxx,
                compiler_cache=compiler_cache,
                relaxed_simd=relaxed_simd,
                threaded=True,
                pthread_pool_size=pthread_pool_size,
                extra_exported_functions=extra_exported_functions,
            )
        return WasmProgramArtifact(
            name=art.name,
            out_dir=art.out_dir,
            cpp_path=art.cpp_path,
            weights_path=art.weights_path,
            manifest_path=art.manifest_path,
            manifest=art.manifest,
            wasm_path=wasm_path,
            js_glue_path=js_glue_path,
            wasm_mt_path=wasm_mt_path,
            js_mt_glue_path=js_mt_glue_path,
        )

    art = export_program(
        program,
        out_dir,
        target=tuple(targets),
        name=name,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        weight_feeds=weight_feeds,
        index_target_symbols=index_target_symbols,
        schedule=DEFAULT_DYNAMIC_SCHEDULE if schedule is None else schedule,
        weight_storage_dtype=weight_storage_dtype,
        prefix=prefix,
        bridge=bridge,
        emit_only=emit_only,
        wasm=WasmCompileOptions(
            emxx=emxx,
            relaxed_simd=relaxed_simd,
            pthread_pool_size=pthread_pool_size,
            eigen_include_dir=eigen_include_dir,
            compiler_cache=compiler_cache,
        ),
    )
    assert art.cpp_path is not None and art.weights_path is not None
    return WasmProgramArtifact(
        name=art.name,
        out_dir=art.out_dir,
        cpp_path=art.cpp_path,
        weights_path=art.weights_path,
        manifest_path=art.manifest_path,
        manifest=art.manifest,
        wasm_path=art.wasm_path,
        js_glue_path=art.js_glue_path,
        wasm_mt_path=art.wasm_mt_path,
        js_mt_glue_path=art.js_mt_glue_path,
    )


__all__ = [
    "WasmProgramArtifact",
    "compile_wasm_cpp",
    "export_wasm_program",
    "generic_wasm_exported_functions",
]
