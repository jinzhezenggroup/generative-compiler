"""Verify canonical 7-layer package architecture, identity compatibility, and isolation."""

from __future__ import annotations

import generative_compiler.ad as gc_ad
import generative_compiler.backends as gc_backends
import generative_compiler.backends.cpu as gc_cpu
import generative_compiler.backends.cuda as gc_cuda
import generative_compiler.backends.wasm as gc_wasm
import generative_compiler.backends.webgpu as gc_webgpu
import generative_compiler.ir as gc_ir
import generative_compiler.low_ir as gc_low_ir
import generative_compiler.opt as gc_opt
import generative_compiler.tensor as gc_tensor
from generative_compiler.tensor import (
    cpu_resident_dynamic_emit,
    cuda_dag_schedule,
    cuda_plan,
    cuda_resident_dynamic_emit,
    cuda_workspace_budget,
    webgpu_emit,
)
from generative_compiler.tensor._cuda_dynamic import (
    fusion_pipeline as tensor_fusion_pipeline,
)


def test_layered_packages_preserve_object_identity_with_tensor_compat_layer() -> None:
    """Canonical layered packages expose the exact same objects as legacy tensor.* paths."""
    assert gc_ir.Program is gc_tensor.Program
    assert gc_ir.IndexSpace is gc_tensor.IndexSpace
    assert gc_ir.Index is gc_tensor.Index
    assert gc_ir.TensorSpec is gc_tensor.TensorSpec
    assert gc_ir.einsum is gc_tensor.einsum

    assert gc_ad.linearize is gc_tensor.linearize
    assert gc_ad.transpose_program is gc_tensor.transpose_program
    assert gc_ad.hessian_program is gc_tensor.hessian_program

    assert gc_opt.optimize is gc_tensor.optimize
    assert gc_opt.rewrite is gc_tensor.rewrite
    assert gc_opt.lower_precision is gc_tensor.lower_precision

    assert (
        gc_cpu.emit_cpu_resident_dynamic_source
        is cpu_resident_dynamic_emit.emit_cpu_resident_dynamic_source
    )
    assert (
        gc_cuda.emit_cuda_resident_dynamic_source
        is cuda_resident_dynamic_emit.emit_cuda_resident_dynamic_source
    )
    assert gc_cuda.plan_cuda is cuda_plan.plan_cuda
    assert gc_cuda.DagOp is cuda_dag_schedule.DagOp
    assert (
        gc_cuda.estimate_dynamic_cuda_workspace
        is cuda_workspace_budget.estimate_dynamic_cuda_workspace
    )
    assert gc_cuda.DynamicFusionPipeline is tensor_fusion_pipeline.DynamicFusionPipeline
    # Monkeypatch compatibility: legacy tensor.cuda_* shims alias the exact
    # canonical module objects under generative_compiler.backends.cuda.
    import generative_compiler.backends.cuda.cuda_plan as canonical_cuda_plan
    import generative_compiler.backends.cuda.cuda_resident_dynamic_emit as canonical_cuda_dyn_emit

    assert cuda_plan is canonical_cuda_plan
    assert cuda_resident_dynamic_emit is canonical_cuda_dyn_emit
    assert (
        gc_wasm.emit_cpu_resident_dynamic_source
        is cpu_resident_dynamic_emit.emit_cpu_resident_dynamic_source
    )
    assert (
        gc_webgpu.emit_webgpu_dynamic_bundle is webgpu_emit.emit_webgpu_dynamic_bundle
    )
    assert gc_backends.cpu is gc_cpu
    assert gc_backends.cuda is gc_cuda
    assert gc_backends.wasm is gc_wasm
    assert gc_backends.webgpu is gc_webgpu


def test_canonical_implementations_live_in_layered_packages() -> None:
    """Canonical classes and functions are owned by layered packages, not tensor/ shims."""
    assert gc_ir.IndexSpace.__module__ == "generative_compiler.ir.types"
    assert gc_ir.Node.__module__ == "generative_compiler.ir.ir"
    assert gc_ir.Program.__module__ == "generative_compiler.ir.program"
    assert (
        gc_ir.propagate_symbolic_shapes.__module__
        == "generative_compiler.ir.dynamic_symbolic"
    )
    assert gc_ir.execute.__module__ == "generative_compiler.ir.interpreter"

    assert gc_ad.linearize.__module__ == "generative_compiler.ad.ad_program"
    assert gc_ad.transpose_program.__module__ == "generative_compiler.ad.ad_program"
    assert gc_ad.hessian_program.__module__ == "generative_compiler.ad.ad_program"
    assert (
        gc_ad.rematerialize_long_lived_dynamic_steps.__module__
        == "generative_compiler.ad.dynamic_remat"
    )

    assert gc_opt.optimize.__module__ == "generative_compiler.opt.optimize"
    assert gc_opt.lower_precision.__module__ == "generative_compiler.opt.precision"
    assert (
        gc_opt.plan_materializations.__module__
        == "generative_compiler.opt.materialization"
    )
    assert gc_opt.analyze_complexity.__module__ == "generative_compiler.opt.complexity"

    assert (
        gc_cpu.CpuResidentBundle.__module__
        == "generative_compiler.backends.cpu.cpu_resident_emit"
    )
    assert (
        gc_cpu.emit_cpu_resident_dynamic_source.__module__
        == "generative_compiler.backends.cpu.cpu_resident_dynamic_emit"
    )
    assert (
        gc_webgpu.emit_webgpu_dynamic_bundle.__module__
        == "generative_compiler.backends.webgpu.webgpu_emit"
    )

    assert gc_cuda.plan_cuda.__module__ == "generative_compiler.backends.cuda.cuda_plan"
    assert (
        gc_cuda.emit_cuda_resident_dynamic_source.__module__
        == "generative_compiler.backends.cuda.cuda_resident_dynamic_emit"
    )
    assert (
        gc_cuda.estimate_dynamic_cuda_workspace.__module__
        == "generative_compiler.backends.cuda.cuda_workspace_budget"
    )
    assert gc_cuda.DagOp.__module__ == "generative_compiler.common.dag_schedule"
    assert (
        gc_cuda.coalesce_symbolic_dag_ops.__module__
        == "generative_compiler.backends.dynamic_runtime.dag_schedule"
    )
    assert (
        gc_cuda.select_chunked_segments.__module__
        == "generative_compiler.backends.dynamic_runtime.dag_schedule"
    )
    assert (
        gc_cuda.DynamicFusionPipeline.__module__
        == "generative_compiler.backends.cuda._cuda_dynamic.fusion_pipeline"
    )


def test_end_to_end_compilation_through_layered_packages() -> None:
    """Build -> AD -> Optimize -> Lower (low_ir) -> Emit (CPU/CUDA/WebGPU) via layered APIs."""
    i = gc_ir.Index("i", gc_ir.IndexSpace("N", "batch", 4))
    j = gc_ir.Index("j", gc_ir.IndexSpace("D", "component", 3))
    x = gc_ir.input_tensor(
        "x", gc_ir.TensorSpec((i, j), "float32", role="input", differentiable=True)
    )
    y = gc_ir.tanh(gc_ir.add(gc_ir.multiply(x, x), x))
    loss = gc_ir.reduce_sum(y, (0, 1))
    prog = gc_ir.Program(outputs={"loss": loss})

    opt_prog = gc_opt.optimize(prog)
    vjp = gc_ad.transpose_program(opt_prog, ("loss",))
    dyn = {"x": {0: "N"}}

    # Layer 4: low_ir multi-target emission
    lowered = gc_low_ir.lower_tensor_program(
        opt_prog, dynamic_axes=dyn, symbol_order=("N",)
    )
    assert "__global__" in lowered.emit_cuda()
    assert 'extern "C"' in lowered.emit_cpp()
    assert len(lowered.emit_wgsl()) >= 1

    # Layer 5: target backends via unified facade
    dp = gc_backends.DynamicProgram(vjp.program, dynamic_axes=dyn, symbol_order=("N",))
    cpu_b = gc_backends.compile_dynamic_program(dp, backend="cpu")
    cuda_b = gc_backends.compile_dynamic_program(dp, backend="cuda")
    wgpu_b = gc_backends.compile_dynamic_program(dp, backend="webgpu")
    assert len(cpu_b.cpp_source) > 100
    assert len(cuda_b.cuda_source) > 100
    assert len(wgpu_b.wgsl_source) > 100
