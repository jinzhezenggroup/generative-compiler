"""Compile Array-API traced MLIPs to standalone zero-LibTorch CUDA shared libraries.

Bridges :mod:`generative_compiler.mlip.spec` (model-agnostic Array API -> TensorIR
tracing and pluggable frontends) and
:mod:`generative_compiler.tensor.cuda_resident_dynamic_emit` (generic dynamic
CUDA AOT emission) into a self-contained ``<model_id>.so`` +
``<model_id>.weights.bin`` exporting the public model-agnostic C ABI declared in
``include/generativeqc/c_api/mlip_cuda.h``.
"""

from __future__ import annotations

import argparse
import importlib.resources
import json
import shutil
import subprocess
import typing
from dataclasses import dataclass
from pathlib import Path

from generative_compiler.common.cuda_adapter import CudaCompilerAdapter
from generative_compiler.common.cuda_target import (
    cuda_target_info,
    normalize_cuda_architecture,
    normalize_cuda_compile_architecture,
)
from generative_compiler.common.provenance import atomic_json, file_hash
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    CudaResidentDynamicBundle,
)
from generative_compiler.tensor.dynamic_compile import (
    DEFAULT_DYNAMIC_SCHEDULE,
    compile_dynamic_program,
)

from ._cuda_export_bridge import (
    _build_mlip_cuda_bridge as _build_mlip_cuda_bridge,
)
from ._cuda_export_bridge import (
    _escape_c_str as _escape_c_str,
)
from .spec import MlipModelSpec, load_and_trace_mlip

if typing.TYPE_CHECKING:
    from .array_api_trace import TracedMlipProgram

_DEFAULT_CUDA_SCHEDULE = DEFAULT_DYNAMIC_SCHEDULE


def _resolve_mlip_cuda_include_dir() -> Path:
    """Resolve the directory containing ``generativeqc/c_api/mlip_cuda.h``.

    Checks installed wheel assets (``generative_compiler/assets/include``) first,
    then falls back to the repository source checkout (``<repo>/include``).
    """
    candidates: list[Path] = []
    try:
        assets_inc = Path(
            str(
                importlib.resources.files("generative_compiler").joinpath(
                    "assets/include"
                )
            )
        )
        candidates.append(assets_inc)
    except (ImportError, ModuleNotFoundError, OSError, TypeError):
        pass
    # Also check sibling checkout layout (<repo>/include).
    here = Path(__file__).resolve()
    for parent_idx in (3, 4):
        if parent_idx < len(here.parents):
            candidates.append(here.parents[parent_idx] / "include")
    for cand in candidates:
        if (cand / "generative_compiler" / "c_api" / "mlip_cuda.h").is_file() or (
            cand / "generativeqc" / "c_api" / "mlip_cuda.h"
        ).is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate generative_compiler/c_api/mlip_cuda.h in installed package assets "
        f"or repository checkout (searched: {[str(c) for c in candidates]})"
    )


@dataclass(frozen=True)
class MlipCudaArtifact:
    """Exported standalone CUDA MLIP library, external weights, and manifest."""

    out_dir: Path
    so_path: Path
    weights_path: Path
    cu_path: Path
    manifest_path: Path
    manifest: dict[str, typing.Any]


def _probe_smooth_cutoff_verlet_safe(
    traced: typing.Any,
    rcut: float,
) -> bool:
    """Verify via IR execution whether edges at ``r >= rcut`` have zero energy/force contribution.

    A model whose energy and edge gradients vanish identically for ``r >= rcut``
    can safely reuse a ``r < rcut + skin`` Verlet CSR neighbor list across
    ``ago > 0`` MD steps without per-step neighbor list rebuilds or CPU-GPU syncs,
    unlocking 100% CUDA Graph replay hit rates for general non-CSR-fused MLIPs.
    """
    try:
        import numpy as np

        from ..tensor.interpreter import execute as _exec_ir

        prog = traced.program
        in_specs: dict[str, tuple[tuple[int, ...], str]] = {
            str(nd.attrs.get("name")): (
                tuple(int(d) for d in nd.spec.shape),
                str(nd.spec.dtype),
            )
            for nd in prog.nodes
            if nd.op == "input"
        }
        if "edge_vec" not in in_specs or "dst_idx" not in in_specs:
            return False
        if (
            "edge_mask" in in_specs
            or "extended_coord" in in_specs
            or "pair_q" in in_specs
        ):
            return False
        if "energy" not in prog.outputs or "edge_grad" not in prog.outputs:
            return False
        e_tr = int(in_specs["edge_vec"][0][0])
        if e_tr < 4:
            return False
        n_tr = int(in_specs["dst_type"][0][0]) if "dst_type" in in_specs else 3
        if n_tr < 3:
            return False
        ev_dtype = np.float64 if in_specs["edge_vec"][1] == "float64" else np.float32

        def _eval_outer(r_out: float) -> tuple[float, np.ndarray]:
            feeds = dict(traced.weight_feeds)
            ev = np.zeros((e_tr, 3), dtype=ev_dtype)
            r_in = min(0.35 * rcut, 1.5)
            ev[0] = [r_in, 0.0, 0.0]
            ev[1] = [-r_in, 0.0, 0.0]
            ev[2] = [0.0, r_in * 1.2, 0.0]
            ev[3] = [0.0, -r_in * 1.2, 0.0]
            ev[4:, 0] = r_out
            di = np.zeros(e_tr, dtype=np.int64)
            si = np.ones(e_tr, dtype=np.int64)
            di[1], si[1] = 1, 0
            di[2], si[2] = 0, 2
            di[3], si[3] = 2, 0
            dt = np.zeros(n_tr, dtype=np.int64)
            dt[1] = 0
            feeds["edge_vec"] = ev
            feeds["dst_idx"] = di
            if "src_idx" in in_specs:
                feeds["src_idx"] = si
            if "dst_type" in in_specs:
                feeds["dst_type"] = dt
            if "dst_type_e" in in_specs:
                feeds["dst_type_e"] = dt[di]
            if "src_type_e" in in_specs:
                feeds["src_type_e"] = dt[si]
            for nm in in_specs:
                if nm not in feeds:
                    raise KeyError(nm)
            out = _exec_ir(prog, feeds).outputs
            return float(np.asarray(out["energy"]).reshape(())), np.asarray(
                out["edge_grad"], dtype=np.float64
            )

        e1, g1 = _eval_outer(rcut + 0.05)
        e2, g2 = _eval_outer(rcut + 0.50)
        if not (
            np.isfinite(e1)
            and np.isfinite(e2)
            and np.all(np.isfinite(g1))
            and np.all(np.isfinite(g2))
        ):
            return False
        if abs(e2 - e1) > 1e-6:
            return False
        if float(np.max(np.abs(g2[:4] - g1[:4]))) > 1e-6:
            return False
        if e_tr > 4 and (
            float(np.max(np.abs(g1[4:]))) > 1e-6 or float(np.max(np.abs(g2[4:]))) > 1e-6
        ):
            return False
        return True
    except Exception:
        return False


def compile_mlip_cuda_bundle(
    traced: TracedMlipProgram,
    spec: MlipModelSpec,
    out_dir: str | Path,
    *,
    model_id: str,
    species: typing.Sequence[str] | None = None,
    precision_mode: str = "fp32",
    weight_storage_dtype: str = "float32",
    cuda_archs: typing.Sequence[str] = ("120",),
    include_ptx: bool = False,
    compress_fatbin: bool = True,
    nvcc: str = "nvcc",
    strip_binary: bool = True,
    keep_cu: bool = True,
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
) -> MlipCudaArtifact:
    """Compile any Array-API traced edge-graph or dense-nlist MLIP into a standalone CUDA ``.so`` + ``.weights.bin``."""
    # Validate complete edge-graph or dense-nlist CUDA ABI contract before compiling.
    input_names = {nd.attrs["name"] for nd in traced.program.nodes if nd.op == "input"}
    runtime_inputs = input_names - set(traced.weight_feeds.keys()) - {"bar_energy"}
    output_names = set(traced.program.outputs)
    supported_edge_inputs = {
        "edge_vec",
        "dst_idx",
        "src_idx",
        "dst_type",
        "dst_type_e",
        "src_type_e",
        "edge_mask",
        "pair_q",
        "pair_k",
        "pair_dst",
    }
    supported_dense_inputs = {
        "extended_coord",
        "extended_atype",
        "local_atype",
        "nlist",
        "nlist_mask",
        "mapping",
        "local_idx",
    }
    is_dense_nlist = "extended_coord" in runtime_inputs and "coord_grad" in output_names
    if is_dense_nlist:
        unsupported_inputs = sorted(runtime_inputs - supported_dense_inputs)
        if unsupported_inputs:
            raise ValueError(
                "compile_mlip_cuda_bundle (dense-nlist mode) requires runtime inputs "
                f"to be a subset of {sorted(supported_dense_inputs)}; got unsupported "
                f"inputs {unsupported_inputs}"
            )
        if "energy" not in output_names or "coord_grad" not in output_names:
            raise ValueError(
                "compile_mlip_cuda_bundle (dense-nlist mode) requires 'energy' + "
                f"'coord_grad' outputs; got {sorted(output_names)}"
            )
        if not spec.extra_metadata.get("nlist_sel"):
            raise ValueError(
                "compile_mlip_cuda_bundle (dense-nlist mode) requires non-empty "
                "spec.extra_metadata['nlist_sel']"
            )
    else:
        unsupported_inputs = sorted(runtime_inputs - supported_edge_inputs)
        if unsupported_inputs:
            raise ValueError(
                "compile_mlip_cuda_bundle requires an edge-graph trace whose runtime "
                f"inputs are a subset of {sorted(supported_edge_inputs)}; got unsupported "
                f"inputs {unsupported_inputs}"
            )
        if (
            "edge_vec" not in runtime_inputs
            or "energy" not in output_names
            or "edge_grad" not in output_names
        ):
            raise ValueError(
                "compile_mlip_cuda_bundle requires an edge-graph trace with 'edge_vec' "
                "input and 'energy' + 'edge_grad' outputs; got "
                f"inputs={sorted(runtime_inputs)}, outputs={sorted(output_names)}"
            )

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    active_species = tuple(species) if species is not None else tuple(spec.type_map)

    # Normalize SM targets via the shared DFT compiler target catalog.
    # Derive primary_target from the minimum SM in the fatbin so capability-gated
    # kernels (e.g. FP8 e4m3 MMA requiring sm_89+, SMEM opt-in budgets) are valid
    # across every architecture compiled into the shared library.
    canonical_archs = tuple(normalize_cuda_architecture(a) for a in cuda_archs)
    compile_archs = tuple(normalize_cuda_compile_architecture(a) for a in cuda_archs)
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

    # Compile through the unified TensorIR dynamic compiler (shared with DFT/CPU/WebGPU).
    core_bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target=primary_target,
        schedule=_DEFAULT_CUDA_SCHEDULE,
        gemm_precision=precision_mode,
        weight_storage_dtype=weight_storage_dtype,
        prefix="gqc_",
        enable_csr_edge_fusion=enable_csr_edge_fusion,
        enable_node_local_fusion=enable_node_local_fusion,
    )
    assert isinstance(core_bundle, CudaResidentDynamicBundle)
    supports_verlet_skin_reuse = (
        (not bool(core_bundle.manifest.get("csr_edge_fused")))
        and (not is_dense_nlist)
        and _probe_smooth_cutoff_verlet_safe(traced, float(spec.rcut))
    )
    bridge_cu = _build_mlip_cuda_bridge(
        spec,
        core_bundle.manifest,
        model_id=model_id,
        precision_mode=precision_mode,
        species=active_species,
        prefix="gqc_",
        supports_verlet_skin_reuse=supports_verlet_skin_reuse,
    )
    full_cu = core_bundle.cuda_source + "\n" + bridge_cu

    cu_path = target_dir / f"{model_id}.cu"
    weights_path = target_dir / f"{model_id}.weights.bin"
    so_path = target_dir / f"{model_id}.so"
    manifest_path = target_dir / f"{model_id}.manifest.json"

    # Stage into temporary sibling files so an interrupted or failed re-export
    # never corrupts an already-published .so / .weights.bin / manifest pair.
    stage_tag = f".tmp.{id(core_bundle)}"
    tmp_cu = target_dir / f"{model_id}{stage_tag}.cu"
    tmp_weights = target_dir / f"{model_id}{stage_tag}.weights.bin"
    tmp_so = target_dir / f"{model_id}{stage_tag}.so"

    abi_include_dir = _resolve_mlip_cuda_include_dir()
    nvcc_path = Path(shutil.which(nvcc) or nvcc).resolve()
    cuda_lib64 = nvcc_path.parents[1] / "lib64"

    # Build multi-SM gencode options and compile through the shared DFT CudaCompilerAdapter.
    arch_opts: list[str] = []
    for a in compile_archs:
        num = a.removesuffix("-real").removesuffix("-virtual")
        arch_opts.extend(["-gencode", f"arch=compute_{num},code=sm_{num}"])
    if include_ptx and compile_archs:
        last_num = compile_archs[-1].removesuffix("-real").removesuffix("-virtual")
        arch_opts.extend(
            ["-gencode", f"arch=compute_{last_num},code=compute_{last_num}"]
        )

    extra_opts: list[str] = ["-diag-suppress", "177", "-Xcompiler", "-O3"]
    if compress_fatbin:
        from ..tensor.native_jit import _probe_nvcc_version

        if _probe_nvcc_version(str(nvcc_path)) >= (12, 8):
            extra_opts.append("--compress-mode=size")
    if cuda_lib64.is_dir():
        extra_opts.extend(["-L", str(cuda_lib64), "-Xlinker", f"-rpath,{cuda_lib64}"])

    try:
        tmp_cu.write_text(full_cu, encoding="utf-8")
        tmp_weights.write_bytes(core_bundle.weights_blob)

        adapter = CudaCompilerAdapter(nvcc=nvcc_path, target=primary_target)
        libs = (
            ("cublas", "cusolver", "dl")
            if core_bundle.manifest.get("uses_cusolver")
            else ("cublas", "dl")
        )
        compile_res = adapter.compile_shared(
            tmp_cu,
            tmp_so,
            includes=(abi_include_dir,),
            libraries=libs,
            options=tuple(extra_opts),
            architecture_options=tuple(arch_opts) if arch_opts else None,
        )
        if compile_res.returncode != 0:
            raise RuntimeError(
                f"nvcc compilation failed for {model_id} (rc={compile_res.returncode}):\n"
                f"{compile_res.stderr or compile_res.stdout}"
            )
        if strip_binary and shutil.which("strip"):
            subprocess.run(["strip", "--strip-unneeded", str(tmp_so)], check=True)

        manifest = {
            "format": "gqc-mlip-cuda-v1",
            "model_id": model_id,
            "architecture": spec.architecture,
            "precision_mode": precision_mode,
            "rcut_angstrom": spec.rcut,
            "species": list(active_species),
            "cuda_archs": list(canonical_archs),
            "so_file": so_path.name,
            "so_bytes": tmp_so.stat().st_size,
            "so_sha256": file_hash(tmp_so),
            "weights_file": weights_path.name,
            "weights_bytes": len(core_bundle.weights_blob),
            "weights_sha256": core_bundle.manifest["weights_bin"]["sha256"],
            "compiler_plan": {
                "cublas_gemm_count": core_bundle.manifest["cublas_gemm_count"],
                "node_local_region_count": core_bundle.manifest[
                    "node_local_region_count"
                ],
                "csr_edge_fused": core_bundle.manifest["csr_edge_fused"],
                "bss_inline_edge_fused": core_bundle.manifest.get(
                    "bss_inline_edge_fused", False
                ),
                "edge_demat_fused": core_bundle.manifest.get("edge_demat_fused", False),
                "edge_demat_saved_e_slots": core_bundle.manifest.get(
                    "edge_demat_saved_e_slots", 0
                ),
                "edge_demat_saved_bytes_per_edge": core_bundle.manifest.get(
                    "edge_demat_saved_bytes_per_edge", 0
                ),
                "edge_gemm_csr_fused": core_bundle.manifest.get(
                    "edge_gemm_csr_fused", False
                ),
                "edge_gemm_csr_rejection_reason": core_bundle.manifest.get(
                    "edge_gemm_csr_rejection_reason"
                ),
                "edge_gemm_csr_cost": core_bundle.manifest.get("edge_gemm_csr_cost"),
                "bilinear_spline_scatter_count": core_bundle.manifest.get(
                    "bilinear_spline_scatter_count", 0
                ),
                "dyn_slot_count": core_bundle.manifest["dyn_slot_count"],
                "static_arena_bytes": core_bundle.manifest["static_arena_bytes"],
                "fp16_weights_bytes": core_bundle.manifest["fp16_weights_bytes"],
            },
        }
        tmp_weights.replace(weights_path)
        tmp_so.replace(so_path)
        atomic_json(manifest_path, manifest)
        if keep_cu:
            tmp_cu.replace(cu_path)
        else:
            tmp_cu.unlink(missing_ok=True)
    finally:
        tmp_cu.unlink(missing_ok=True)
        tmp_weights.unlink(missing_ok=True)
        tmp_so.unlink(missing_ok=True)
    return MlipCudaArtifact(
        out_dir=target_dir,
        so_path=so_path,
        weights_path=weights_path,
        cu_path=cu_path,
        manifest_path=manifest_path,
        manifest=manifest,
    )


def export_mlip_cuda(
    source: str | Path,
    out_dir: str | Path,
    *,
    model_id: str,
    frontend: str = "auto",
    species: typing.Sequence[str] | None = None,
    precision_mode: str = "fp32",
    weight_storage_dtype: str = "float32",
    cuda_archs: typing.Sequence[str] = ("120",),
    include_ptx: bool = False,
    nvcc: str = "nvcc",
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
    **frontend_kwargs: typing.Any,
) -> MlipCudaArtifact:
    """Model-agnostic edge-graph MLIP -> Array API -> TensorIR -> Native CUDA ``.so`` compiler.

    Supports any edge-graph registered frontend (such as ``"dpa4c"``) or a
    pure-Python Array-API callable specification ``"python:pkg.mod:fn"``.
    """
    if precision_mode == "fp64":
        if "edge_dtype" not in frontend_kwargs:
            frontend_kwargs["edge_dtype"] = "float64"
        if weight_storage_dtype == "float32":
            weight_storage_dtype = "float64"
    traced, spec = load_and_trace_mlip(
        source, frontend=frontend, species=species, **frontend_kwargs
    )
    return compile_mlip_cuda_bundle(
        traced,
        spec,
        out_dir,
        model_id=model_id,
        species=species,
        precision_mode=precision_mode,
        weight_storage_dtype=weight_storage_dtype,
        cuda_archs=cuda_archs,
        include_ptx=include_ptx,
        nvcc=nvcc,
        enable_csr_edge_fusion=enable_csr_edge_fusion,
        enable_node_local_fusion=enable_node_local_fusion,
    )


def export_dpa4c_cuda(
    checkpoint_path: str | Path,
    out_dir: str | Path,
    *,
    model_id: str,
    species: typing.Sequence[str] | None = None,
    precision_mode: str = "fp32",
    spline_step: float = 0.01,
    tabulate_radial: bool = True,
    cuda_archs: typing.Sequence[str] = ("120",),
    include_ptx: bool = False,
    trust_checkpoint: bool = False,
) -> MlipCudaArtifact:
    """Convenience wrapper compiling a DPA4C checkpoint via :func:`export_mlip_cuda`."""
    return export_mlip_cuda(
        checkpoint_path,
        out_dir,
        model_id=model_id,
        frontend="dpa4c",
        species=species,
        precision_mode=precision_mode,
        cuda_archs=cuda_archs,
        include_ptx=include_ptx,
        spline_step=spline_step,
        tabulate_radial=tabulate_radial,
        trust_checkpoint=trust_checkpoint,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        "--checkpoint",
        dest="source",
        required=True,
        help="Model checkpoint path or 'python:module.path:fn' specification",
    )
    parser.add_argument(
        "--frontend",
        default="auto",
        help="Registered MLIP frontend name (default: auto, or 'dpa4c', 'python', ...)",
    )
    parser.add_argument(
        "--out-dir", required=True, help="Output directory for .so + .weights.bin"
    )
    parser.add_argument(
        "--model-id", required=True, help="Output model identifier stem"
    )
    parser.add_argument(
        "--species", nargs="+", default=None, help="Active species subset (e.g. O H)"
    )
    parser.add_argument(
        "--precision",
        choices=("fp64", "fp32", "tf32", "fp16", "bf16", "fp8"),
        default="fp32",
    )
    parser.add_argument("--spline-step", type=float, default=0.01)
    parser.add_argument(
        "--archs", default="120", help="Comma-separated SM archs (e.g. 80,86,89,90,120)"
    )
    parser.add_argument("--include-ptx", action="store_true")
    parser.add_argument("--trust-checkpoint", action="store_true")
    args = parser.parse_args(argv)

    archs = tuple(a.strip() for a in args.archs.split(",") if a.strip())
    art = export_mlip_cuda(
        args.source,
        args.out_dir,
        model_id=args.model_id,
        frontend=args.frontend,
        species=args.species,
        precision_mode=args.precision,
        spline_step=args.spline_step,
        cuda_archs=archs,
        include_ptx=args.include_ptx,
        trust_checkpoint=args.trust_checkpoint,
    )
    print(json.dumps(art.manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
