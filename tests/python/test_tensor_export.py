"""Tests for the unified model-agnostic TensorIR export API, model.h C ABI, and AbiBridge plugins."""

from __future__ import annotations

import ctypes
import json
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Any, cast

import generative_compiler as gc
import numpy as np
import pytest
from generative_compiler.mlip import (
    MlipModelSpec,
    lammps_abi_bridge,
    molecular_abi_bridge,
)
from generative_compiler.mlip.array_api_trace import ArrayApiTracer, TracedMlipProgram
from generative_compiler.mlip.spec import EdgeGraphInputs, trace_edge_mlip
from generative_compiler.tensor import (
    AbiBridgeOutput,
    AbiBridgeProvider,
    CompanionProgram,
    CpuCompileOptions,
    CudaCompileOptions,
    DynamicProgram,
    DynamicProgramLike,
    ExportArtifact,
    ExportTarget,
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    WasmCompileOptions,
    add,
    broadcast,
    compile_and_load,
    compile_dynamic_program,
    einsum,
    export_program,
    input_tensor,
    load_exported_program,
    tanh,
)
from generative_compiler.tensor._export_c_abi import (
    build_linker_version_script,
    build_payload_incbin_asm,
    emit_universal_model_dispatcher_cpp,
    generic_model_exported_symbols,
)
from generative_compiler.tensor.export import compile_cpu_shared_library


def _make_mlp_dynamic_program() -> tuple[DynamicProgram, np.ndarray, np.ndarray]:
    b_idx = Index("b", IndexSpace("B", "batch", 4))
    k_idx = Index("k", IndexSpace("K", "matrix", 6))
    m_idx = Index("m", IndexSpace("M", "matrix", 5))
    x = input_tensor("X", TensorSpec((b_idx, k_idx), dtype="float32", role="input"))
    w = input_tensor("W", TensorSpec((k_idx, m_idx), dtype="float32", role="input"))
    bias = input_tensor("bias", TensorSpec((m_idx,), dtype="float32", role="input"))
    h = einsum("bk,km->bm", x, w)
    y = tanh(add(h, broadcast(bias, (b_idx, m_idx), (1,))))
    prog = Program({"Y": y})
    w_arr = np.linspace(-0.4, 0.4, 30, dtype=np.float32).reshape(6, 5)
    b_arr = np.linspace(-0.1, 0.2, 5, dtype=np.float32)
    dyn = DynamicProgram(
        program=prog,
        dynamic_axes={"X": {0: "B"}},
        symbol_order=("B",),
        weight_feeds={"W": w_arr, "bias": b_arr},
        metadata={"domain": "generic-mlp"},
    )
    return dyn, w_arr, b_arr


def _make_fake_emxx(tmp_path: Path) -> tuple[Path, Path]:
    fake_emxx = tmp_path / "fake_emxx.py"
    log_path = tmp_path / "emxx_log.jsonl"
    fake_emxx.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
argv = sys.argv[1:]
with open({str(log_path)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(argv) + "\\n")
out = None
for i, tok in enumerate(argv):
    if tok == "-o" and i + 1 < len(argv):
        out = pathlib.Path(argv[i + 1])
if out is not None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("// fake mjs\\n", encoding="utf-8")
    out.with_suffix(".wasm").write_bytes(b"\\x00asm\\x01\\x00\\x00\\x00")
""",
        encoding="utf-8",
    )
    fake_emxx.chmod(fake_emxx.stat().st_mode | stat.S_IEXEC)
    return fake_emxx, log_path


def test_root_exports_and_dynamic_program_protocol() -> None:
    assert gc.export_program is export_program
    assert gc.load_exported_program is load_exported_program
    assert gc.compile_dynamic_program is compile_dynamic_program
    assert gc.compile_and_load is compile_and_load
    assert gc.DynamicProgram is DynamicProgram

    dyn, _, _ = _make_mlp_dynamic_program()
    assert isinstance(dyn, DynamicProgramLike)

    # compile_dynamic_program accepts DynamicProgram directly without unpacking kwargs.
    cpu_bundle = compile_dynamic_program(dyn, backend="cpu")
    assert "gqc_model_run_bound" in cpu_bundle.cpp_source


def test_model_h_compiles_cleanly_as_c99_and_cpp17(tmp_path: Path) -> None:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cc is None or cxx is None:
        pytest.skip("C/C++ compiler not available")
    assert cc is not None and cxx is not None

    inc_dir = Path(__file__).resolve().parents[2] / "include"
    c_src = tmp_path / "check_model_h.c"
    c_src.write_text(
        '#include "generative_compiler/c_api/model.h"\n'
        "int ok(void) { gqc_model_create_fn f = gqc_model_create; (void)f; return GC_MODEL_ABI_VERSION; }\n",
        encoding="utf-8",
    )
    for compiler, std_flag in ((cc, "-std=c99"), (cxx, "-std=c++17")):
        proc = subprocess.run(
            [
                compiler,
                std_flag,
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(inc_dir),
                "-c",
                str(c_src),
                "-o",
                str(tmp_path / "out.o"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{compiler} {std_flag} failed:\n{proc.stderr}"


def test_export_program_cpu_and_load_exported_program_roundtrip(tmp_path: Path) -> None:
    dyn, w_arr, b_arr = _make_mlp_dynamic_program()

    # In-process JIT also accepts DynamicProgram directly.
    jit_runner = compile_and_load(dyn, backend="cpu")
    x_test = np.linspace(-1.0, 1.0, 7 * 6, dtype=np.float32).reshape(7, 6)
    expected = np.tanh(x_test @ w_arr + b_arr)
    np.testing.assert_allclose(jit_runner.run({"X": x_test})["Y"], expected, atol=1e-6)
    jit_runner.close()

    # Standalone AOT CPU export + zero-compiler reload.
    art = export_program(
        dyn,
        tmp_path / "cpu_dist",
        target="cpu",
        name="mlp_cpu",
        cpu=CpuCompileOptions(openmp=False, compiler_cache=None),
    )
    assert isinstance(art, ExportArtifact)
    assert art.so_path is not None and art.so_path.is_file()
    assert art.weights_path is not None and art.weights_path.is_file()
    assert art.manifest_path.is_file()
    assert art.manifest["metadata"]["domain"] == "generic-mlp"

    # Verify canonical model.h C ABI symbols directly via ctypes (including file loader & manifest json).
    lib = ctypes.CDLL(str(art.so_path))
    lib.gqc_model_create.restype = ctypes.c_void_p
    lib.gqc_model_destroy.argtypes = [ctypes.c_void_p]
    lib.gqc_model_load_weights_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.gqc_model_load_weights_file.restype = ctypes.c_int
    lib.gqc_model_manifest_json.restype = ctypes.c_char_p
    lib.gqc_model_last_error.argtypes = [ctypes.c_void_p]
    lib.gqc_model_last_error.restype = ctypes.c_char_p
    lib.gqc_model_run_device.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.gqc_model_run_device.restype = ctypes.c_int

    embedded_manifest = json.loads(lib.gqc_model_manifest_json().decode("utf-8"))
    assert embedded_manifest["symbol_order"] == ["B"]
    ctx = lib.gqc_model_create()
    assert ctx
    try:
        # NULL path triggers dladdr discovery of sibling <stem>.weights.bin.
        assert lib.gqc_model_load_weights_file(ctx, None) == 0
        assert lib.gqc_model_last_error(ctx) == b""
        # Rejecting device pointers cleanly on a CPU-only library.
        in_dev = (ctypes.c_int * 1)(1)
        rc_dev = lib.gqc_model_run_device(
            ctx, 1, None, None, None, in_dev, 0, None, None, None, None, None, 1
        )
        assert rc_dev == -40
    finally:
        lib.gqc_model_destroy(ctx)

    # Zero-compiler Python reload from ExportArtifact, directory, and .so path.
    for handle in (art, art.out_dir, art.so_path):
        reloaded = load_exported_program(handle)
        try:
            for batch in (3, 11):
                xb = np.linspace(-0.8, 0.9, batch * 6, dtype=np.float32).reshape(
                    batch, 6
                )
                ref = np.tanh(xb @ w_arr + b_arr)
                out = reloaded.run({"X": xb})["Y"]
                np.testing.assert_allclose(out, ref, atol=1e-6)
        finally:
            reloaded.close()

    with pytest.raises(ValueError, match="CPU-only"):
        load_exported_program(art, device="cuda")


def test_export_program_multi_target_browser_sharded_and_companion(
    tmp_path: Path,
) -> None:
    dyn, _, _ = _make_mlp_dynamic_program()
    fake_emxx, log_path = _make_fake_emxx(tmp_path)

    # Companion sharing the exact weights blob (e.g. second head / derivative graph).
    comp = CompanionProgram(program=dyn, prefix="gqc_aux_")
    art = export_program(
        dyn,
        tmp_path / "web_dist",
        target=("wasm", "wasm_mt", "webgpu"),
        name="web_mlp",
        shard_bytes=64,
        companions={"aux": comp},
        wasm=WasmCompileOptions(
            emxx=str(fake_emxx),
            relaxed_simd=True,
            pthread_pool_size=2,
            compiler_cache=None,
        ),
    )
    assert art.wasm_path is not None and art.wasm_path.is_file()
    assert art.wasm_mt_path is not None and art.wasm_mt_path.is_file()
    assert art.webgpu_wgsl_path is not None and art.webgpu_wgsl_path.is_file()
    assert art.webgpu_plan_path is not None and art.webgpu_plan_path.is_file()
    assert len(art.weight_shards) >= 2
    assert "aux" in art.companions
    aux_art = art.companions["aux"]
    assert aux_art.wasm_path is not None and aux_art.wasm_path.is_file()
    assert aux_art.wasm_mt_path is not None and aux_art.wasm_mt_path.is_file()
    assert aux_art.webgpu_wgsl_path is not None and aux_art.webgpu_wgsl_path.is_file()

    invocations = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(invocations) == 4  # primary ST+MT + companion ST+MT
    assert any("-mrelaxed-simd" in argv for argv in invocations)
    assert any("-pthread" in argv for argv in invocations)


def test_export_program_universal_emit_only_and_live_mock_payload(
    tmp_path: Path,
) -> None:
    dyn, w_arr, b_arr = _make_mlp_dynamic_program()

    # 1. Verify emit_only=True produces both .cpp (universal dispatcher) and .cu (model.h CUDA shim).
    art_emit = export_program(
        dyn,
        tmp_path / "uni_emit",
        target="universal",
        name="uni_mlp",
        emit_only=True,
        cuda=CudaCompileOptions(archs=("80", "90")),
    )
    assert art_emit.cpp_path is not None and art_emit.cpp_path.is_file()
    assert art_emit.cu_path is not None and art_emit.cu_path.is_file()
    assert art_emit.weights_path is not None and art_emit.weights_path.is_file()
    cpp_txt = art_emit.cpp_path.read_text(encoding="utf-8")
    cu_txt = art_emit.cu_path.read_text(encoding="utf-8")
    assert "gqc_model_run_device" in cpp_txt
    assert "gqc_u_cuda_model_run_device" in cpp_txt
    assert "gqc_u_cuda_model_run_device" in cu_txt

    # 2. Build a real zero-CUDA-DT_NEEDED generic universal .so with a mock embedded CUDA payload
    #    and verify BOTH native CPU host execution AND lazy memfd_create device dispatch!
    mock_payload_cpp = tmp_path / "mock_cuda_payload.cpp"
    mock_payload_cpp.write_text(
        r"""
#include <cstddef>
#include <cstdint>
extern "C" {
void* gqc_u_cuda_model_create() { return new int(42); }
void gqc_u_cuda_model_destroy(void* p) { delete static_cast<int*>(p); }
int gqc_u_cuda_model_load_weights(void*, const unsigned char*, std::size_t) { return 0; }
int gqc_u_cuda_model_prepare(void*, const std::int32_t*, std::size_t) { return 0; }
const char* gqc_u_cuda_model_last_error(void*) { return ""; }
int gqc_u_cuda_model_run_device(
    void*, std::size_t, const std::size_t*, const void* const*, const std::size_t*, const int*,
    std::size_t, const std::size_t*, void* const*, const std::size_t*, const int*, void*, int) {
  return 777;
}
}
""",
        encoding="utf-8",
    )
    mock_payload_so = tmp_path / "mock_cuda_payload.so"
    compile_cpu_shared_library(
        mock_payload_cpp,
        mock_payload_so,
        options=CpuCompileOptions(openmp=False, compiler_cache=None),
    )

    asm_path = tmp_path / "payload.S"
    asm_path.write_text(
        build_payload_incbin_asm(mock_payload_so, sym_prefix="gqc_u_"),
        encoding="utf-8",
    )
    ver_path = tmp_path / "exports.map"
    ver_path.write_text(
        build_linker_version_script(
            generic_model_exported_symbols("gqc_", include_file_io=True)
        ),
        encoding="utf-8",
    )
    uni_so = tmp_path / "uni_emit" / "uni_mlp.so"
    compile_cpu_shared_library(
        art_emit.cpp_path,
        uni_so,
        options=CpuCompileOptions(openmp=False, compiler_cache=None),
        extra_sources=(asm_path,),
        version_script_path=ver_path,
    )
    assert uni_so.is_file()

    # Confirm zero CUDA DT_NEEDED dependencies.
    readelf = shutil.which("readelf")
    if readelf:
        dyn_out = subprocess.check_output([readelf, "-d", str(uni_so)], text=True)
        for bad_lib in ("libcudart", "libcublas", "libcuda"):
            assert bad_lib not in dyn_out

    # Update manifest with compiled .so and reload via load_exported_program!
    man = json.loads(art_emit.manifest_path.read_text(encoding="utf-8"))
    man["so_file"] = uni_so.name
    art_emit.manifest_path.write_text(json.dumps(man), encoding="utf-8")

    reloaded = load_exported_program(art_emit.manifest_path)
    try:
        x_in = np.linspace(-0.5, 0.5, 6 * 6, dtype=np.float32).reshape(6, 6)
        out = reloaded.run({"X": x_in})["Y"]
        np.testing.assert_allclose(out, np.tanh(x_in @ w_arr + b_arr), atol=1e-6)
    finally:
        reloaded.close()

    # Exercise lazy memfd_create dispatch when is_device=1 is passed to gqc_model_run_device.
    lib = ctypes.CDLL(str(uni_so))
    lib.gqc_model_create.restype = ctypes.c_void_p
    lib.gqc_model_destroy.argtypes = [ctypes.c_void_p]
    lib.gqc_model_load_weights_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.gqc_model_load_weights_file.restype = ctypes.c_int
    lib.gqc_model_prepare.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
    ]
    lib.gqc_model_prepare.restype = ctypes.c_int
    lib.gqc_model_run_device.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.gqc_model_run_device.restype = ctypes.c_int

    ctx = lib.gqc_model_create()
    assert ctx
    try:
        assert lib.gqc_model_load_weights_file(ctx, None) == 0
        syms = (ctypes.c_int32 * 1)(4)
        assert lib.gqc_model_prepare(ctx, syms, 1) == 0
        in_dev = (ctypes.c_int * 1)(1)
        rc = lib.gqc_model_run_device(
            ctx, 1, None, None, None, in_dev, 0, None, None, None, None, None, 1
        )
        assert rc == 777
    finally:
        lib.gqc_model_destroy(ctx)


def test_custom_abi_bridge_and_mlip_direct_generic_export(tmp_path: Path) -> None:
    # 1. Custom non-MLIP AbiBridge attached directly to export_program.
    class _CustomHookBridge:
        @property
        def name(self) -> str:
            return "custom_hook"

        def validate(self, program: DynamicProgram, target: ExportTarget) -> None:
            _ = (program, target)
            return None

        def emit(
            self,
            *,
            target: Any,
            core_manifest: Any,
            prefix: str,
            weights_sha256: str,
            export_c_abi: bool = True,
        ) -> AbiBridgeOutput:
            _ = (target, core_manifest, prefix, weights_sha256, export_c_abi)
            return AbiBridgeOutput(
                source='extern "C" int custom_magic_version() { return 2027; }\n',
                exported_symbols=("custom_magic_version",),
                manifest_extra={"custom_bridge": True},
            )

        def emit_universal_dispatcher(
            self,
            *,
            cpu_manifest: Any,
            cuda_manifest: Any,
            cpu_prefix: str,
            payload_prefix: str,
            weights_sha256: str,
        ) -> AbiBridgeOutput | None:
            _ = (
                cpu_manifest,
                cuda_manifest,
                cpu_prefix,
                payload_prefix,
                weights_sha256,
            )
            return None

    dyn, _, _ = _make_mlp_dynamic_program()
    art = export_program(
        dyn,
        tmp_path / "custom_bridge",
        target="cpu",
        name="custom_mod",
        bridge=_CustomHookBridge(),
        cpu=CpuCompileOptions(openmp=False, compiler_cache=None),
    )
    assert art.so_path is not None and art.manifest["custom_bridge"] is True
    lib = ctypes.CDLL(str(art.so_path))
    lib.custom_magic_version.restype = ctypes.c_int
    assert lib.custom_magic_version() == 2027

    # 2. MLIP trace exported BOTH directly (zero MLIP bridge!) AND with lammps_abi_bridge!
    def _toy_pair(inp: EdgeGraphInputs) -> Any:
        xp = inp.xp
        r2 = xp.sum(inp.edge_vec * inp.edge_vec, axis=-1)
        return xp.sum(0.5 * r2)

    traced, spec = trace_edge_mlip(
        _toy_pair,
        architecture="toy-pair",
        rcut=4.0,
        species=("H", "O"),
        edge_dtype="float32",
    )
    assert isinstance(traced, DynamicProgramLike)
    assert isinstance(traced, AbiBridgeProvider)
    assert traced.spec == spec

    # (a) Zero-config auto-detection (bridge="auto" default): NO bridge argument needed!
    #     Produces ONE dual-ABI .so exposing BOTH canonical model.h AND mlip_cuda.h!
    auto_mlip = export_program(
        traced,
        tmp_path / "mlip_auto_cpu",
        target="cpu",
        name="toy_auto",
        cpu=CpuCompileOptions(openmp=False, compiler_cache=None),
    )
    assert auto_mlip.so_path is not None
    assert auto_mlip.manifest["abi_bridge"] == "mlip_lammps_abi"
    auto_lib = ctypes.CDLL(str(auto_mlip.so_path))
    assert hasattr(auto_lib, "gqc_model_run_bound")
    assert hasattr(auto_lib, "gqc_mlip_cuda_eval_host")
    runner = load_exported_program(auto_mlip)
    try:
        ev = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float32)
        out = runner.run({"edge_vec": ev})
        np.testing.assert_allclose(out["energy"], 2.5, atol=1e-5)
        np.testing.assert_allclose(out["edge_grad"], ev, atol=1e-5)
    finally:
        runner.close()

    # (b) Explicit opt-out (bridge=None): pure model.h only, zero MLIP symbols!
    pure_mlip = export_program(
        traced,
        tmp_path / "mlip_pure_cpu",
        target="cpu",
        name="toy_pure",
        bridge=None,
        cpu=CpuCompileOptions(openmp=False, compiler_cache=None),
    )
    assert pure_mlip.so_path is not None
    assert "abi_bridge" not in pure_mlip.manifest
    pure_lib = ctypes.CDLL(str(pure_mlip.so_path))
    assert hasattr(pure_lib, "gqc_model_run_bound")
    assert not hasattr(pure_lib, "gqc_mlip_cuda_eval_host")

    # (c) Auto-detected dual-ABI universal export emits AND compiles BOTH model.h AND mlip_cuda.h
    #     into ONE zero-CUDA-DT_NEEDED .so!
    auto_uni = export_program(
        traced,
        tmp_path / "mlip_auto_uni",
        target="universal",
        name="toy_auto_uni",
        emit_only=True,
    )
    assert auto_uni.cpp_path is not None and auto_uni.cu_path is not None
    assert auto_uni.manifest["abi_bridge"] == "mlip_lammps_abi"
    uni_cpp = auto_uni.cpp_path.read_text(encoding="utf-8")
    uni_cu = auto_uni.cu_path.read_text(encoding="utf-8")
    assert "gqc_model_run_device" in uni_cpp and "gqc_mlip_cuda_eval_host" in uni_cpp
    assert "gqc_model_run_device" in uni_cu and "gqc_mlip_cuda_eval_device" in uni_cu

    dummy_payload = tmp_path / "dummy_dual_payload.bin"
    dummy_payload.write_bytes(b"\x7fELFDUMMY")
    dual_asm = tmp_path / "dual_payload.S"
    dual_asm.write_text(
        build_payload_incbin_asm(dummy_payload, sym_prefix="gqc_u_"),
        encoding="utf-8",
    )
    dual_so = tmp_path / "mlip_auto_uni" / "toy_auto_uni.so"
    compile_cpu_shared_library(
        auto_uni.cpp_path,
        dual_so,
        options=CpuCompileOptions(openmp=False, compiler_cache=None),
        extra_sources=(dual_asm,),
    )
    dual_lib = ctypes.CDLL(str(dual_so))
    assert hasattr(dual_lib, "gqc_model_run_bound")
    assert hasattr(dual_lib, "gqc_mlip_cuda_eval_host")
    man_uni = json.loads(auto_uni.manifest_path.read_text(encoding="utf-8"))
    man_uni["so_file"] = dual_so.name
    auto_uni.manifest_path.write_text(json.dumps(man_uni), encoding="utf-8")
    uni_runner = load_exported_program(auto_uni.manifest_path)
    try:
        ev = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float32)
        out_u = uni_runner.run({"edge_vec": ev})
        np.testing.assert_allclose(out_u["energy"], 2.5, atol=1e-5)
        np.testing.assert_allclose(out_u["edge_grad"], ev, atol=1e-5)
    finally:
        uni_runner.close()

    # (d) Auto-detected coordinate-MLIP WASM export attaches molecular_abi_bridge automatically!
    tr_coord = ArrayApiTracer()
    coords = tr_coord.register_input("coords", (3, 3), dtype="float32")
    atype = tr_coord.register_input("atype", (3,), dtype="int64")
    src_idx = tr_coord.register_input("src_idx", (4,), dtype="int64")
    dst_idx = tr_coord.register_input("dst_idx", (4,), dtype="int64")
    e_bias = tr_coord.register_input("e_bias", (2,), dtype="float32")
    with tr_coord.activate():
        dvec = tr_coord.take(coords, dst_idx, axis=0) - tr_coord.take(
            coords, src_idx, axis=0
        )
        energy = tr_coord.sum(dvec * dvec) + tr_coord.sum(
            tr_coord.take(e_bias, atype, axis=0)
        )
        forces = coords * (-2.0)
    coord_spec = MlipModelSpec(architecture="toy-coord", type_map=("H", "O"), rcut=4.0)
    coord_traced = TracedMlipProgram(
        program=Program({"energy": energy.node, "forces": forces.node}),
        dynamic_axes={
            "coords": {0: "N"},
            "atype": {0: "N"},
            "src_idx": {0: "E"},
            "dst_idx": {0: "E"},
        },
        symbol_order=("N", "E"),
        weight_feeds={"e_bias": np.array([0.1, -0.2], dtype=np.float32)},
        seed_input_name="coords",
        index_target_symbols={"src_idx": "N", "dst_idx": "N"},
        spec=coord_spec,
    )
    fake_emxx, log_path = _make_fake_emxx(tmp_path)
    auto_wasm = export_program(
        coord_traced,
        tmp_path / "mlip_auto_wasm",
        target="wasm",
        name="toy_coord_auto",
        wasm=WasmCompileOptions(emxx=str(fake_emxx), compiler_cache=None),
    )
    assert auto_wasm.manifest["abi_bridge"] == "mlip_molecular_ef_abi"
    wasm_argv = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    exported_arg = next(a for a in wasm_argv if a.startswith("-sEXPORTED_FUNCTIONS="))
    exported_syms = json.loads(exported_arg.split("=", 1)[1])
    assert "_gqc_model_run_bound" in exported_syms
    assert "_mlip_eval" in exported_syms

    # (e) Explicit lammps_abi_bridge & molecular_abi_bridge validation still work cleanly.
    lammps_art = export_program(
        traced,
        tmp_path / "mlip_lammps_cpu",
        target="cpu",
        name="toy_lammps",
        bridge=lammps_abi_bridge(spec, model_id="toy_lammps"),
        cpu=CpuCompileOptions(openmp=False, compiler_cache=None),
    )
    assert lammps_art.so_path is not None
    lammps_lib = ctypes.CDLL(str(lammps_art.so_path))
    assert hasattr(lammps_lib, "gqc_mlip_cuda_eval_host")
    assert hasattr(lammps_lib, "gqc_model_run_bound")

    with pytest.raises(ValueError, match="coordinate-based trace"):
        export_program(
            traced,
            tmp_path / "bad_mol",
            target="wasm",
            emit_only=True,
            bridge=molecular_abi_bridge(spec),
        )


def test_export_program_validation_errors(tmp_path: Path) -> None:
    dyn, _, _ = _make_mlp_dynamic_program()
    with pytest.raises(ValueError, match="cannot be combined"):
        export_program(dyn, tmp_path / "bad", target=("cpu", "cuda"), emit_only=True)
    with pytest.raises(ValueError, match="Unsupported export target"):
        export_program(
            dyn, tmp_path / "bad2", target=cast("ExportTarget", "metal"), emit_only=True
        )

    # Verify dispatcher emitter helper smoke test.
    disp = emit_universal_model_dispatcher_cpp({"symbols": ["B"]})
    assert "gqc_model_run_device" in disp
