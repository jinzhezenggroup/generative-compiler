"""Regression tests for promoted downstream public APIs and CUDA AOT extensions."""

from __future__ import annotations

from dataclasses import replace

import pytest
from generative_compiler.ad import derivative_input, rebuild_node, substitute_program
from generative_compiler.ad.ad_program import (
    _derivative_input,
    _rebuild,
    _rebuild_node,
)
from generative_compiler.array_api import (
    TRACE_PATCH_LOCK,
    DeferredIntGather,
)
from generative_compiler.array_api import (
    validation as array_validation,
)
from generative_compiler.array_api._symbolic_int import _DeferredIntGather
from generative_compiler.array_api.tracer import _TRACE_PATCH_LOCK
from generative_compiler.common.capture import GraphCaptureMetrics, _GraphMetrics
from generative_compiler.common.cuda_runtime import (
    _PREPARATION_LOCK,
    CUDA_PREPARATION_LOCK,
    CudaRuntimeMetrics,
    _Metrics,
)
from generative_compiler.common.resources import (
    ResourceEstimate,
    _account,
    account_resource_lifetimes,
)
from generative_compiler.ir import infer_node_spec
from generative_compiler.ir.ir import _infer
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    einsum,
    input_tensor,
    transpose,
)
from generative_compiler.tensor import (
    derivative_input as tensor_derivative_input,
)
from generative_compiler.tensor import (
    infer_node_spec as tensor_infer_node_spec,
)
from generative_compiler.tensor import (
    substitute_program as tensor_substitute_program,
)
from generative_compiler.tensor.cuda_execute import (
    CUDA_PREPARATION_LOCK as EXEC_PREP_LOCK,
)
from generative_compiler.tensor.cuda_execute import (
    CudaRuntimeMetrics as ExecMetrics,
)
from generative_compiler.tensor.native_arena import plan_symbolic_arena
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    _execution_nodes,
    _ordered_outer_products,
    emit_runtime_aot_cuda,
    execution_nodes,
    ordered_outer_products,
    prepare_runtime_program,
)


def test_promoted_public_apis_and_legacy_aliases() -> None:
    """Verify every promoted public symbol matches its backwards-compatible alias."""
    assert CudaRuntimeMetrics is _Metrics
    assert ExecMetrics is CudaRuntimeMetrics
    assert CUDA_PREPARATION_LOCK is _PREPARATION_LOCK
    assert EXEC_PREP_LOCK is CUDA_PREPARATION_LOCK
    assert GraphCaptureMetrics is _GraphMetrics
    assert account_resource_lifetimes is _account
    assert substitute_program is _rebuild
    assert rebuild_node is _rebuild_node
    assert tensor_substitute_program is substitute_program
    assert derivative_input is _derivative_input
    assert tensor_derivative_input is derivative_input
    assert infer_node_spec is _infer
    assert tensor_infer_node_spec is infer_node_spec
    assert DeferredIntGather is _DeferredIntGather
    assert TRACE_PATCH_LOCK is _TRACE_PATCH_LOCK
    assert execution_nodes is _execution_nodes
    assert ordered_outer_products is _ordered_outer_products


def test_account_resource_lifetimes_and_ad_helpers() -> None:
    """Exercise resource lifetime accounting, derivative_input, substitute_program, and infer_node_spec."""
    peaks, phase_peaks = account_resource_lifetimes(
        [
            ResourceEstimate("a", 64, "device:0", 0, 1, kind="persistent"),
            ResourceEstimate("b", 128, "device:0", 1, 2, kind="workspace"),
        ]
    )
    assert peaks["device:0"] == 192
    assert phase_peaks["device:0"] == 1
    res_peaks, _ = account_resource_lifetimes(
        [
            ResourceEstimate("a", 64, "device:0", 0, 1, kind="persistent"),
            ResourceEstimate("b", 128, "device:0", 1, 2, kind="workspace"),
        ],
        resident=True,
    )
    assert res_peaks["device:0"] == 64

    i = Index("i", IndexSpace("n", "orbital", 3))
    x = input_tensor("x", TensorSpec((i,), role="input", differentiable=True))
    dx = derivative_input(x, "dx")
    assert dx.attrs["name"] == "dx"
    assert not dx.spec.differentiable

    prog = Program({"y": add(x, x)})
    rebuilt_nd = rebuild_node(prog.outputs["y"], (dx, dx))
    assert not rebuilt_nd.spec.differentiable
    rebuilt = substitute_program(prog, {x: dx})
    assert not rebuilt.outputs["y"].spec.differentiable
    inferred = infer_node_spec(
        "add", (dx, dx), {"coefficients": ((1, 1), (1, 1))}, dx.spec
    )
    assert inferred.indices == dx.spec.indices
    assert len(array_validation.generic_indices((2, 3))) == 2
    assert array_validation.validate_reshape_shape((-1, 3), 6) == (2, 3)
    assert array_validation.validate_axis(-1, 3, "test") == 2


def _build_outer_chain(
    *,
    expose: bool = False,
    scale: int = 1,
    weight: int = 1,
    permutation: str = "qcadb",
    alias: bool = False,
    with_identity_adds: bool = True,
) -> tuple[Program, RuntimeShapeSpec, dict[int, object]]:
    q = Index("q", IndexSpace("aux", "auxiliary", 5))
    orb = IndexSpace("orbitals", "orbital", 3)
    a, b, c, d = (Index(x, orb) for x in "abcd")
    x = input_tensor("x", TensorSpec((q, a, b), role="input", differentiable=True))
    y = input_tensor("y", TensorSpec((q, c, d), role="input", differentiable=True))
    source = add(x) if alias else x
    product = einsum(f"qab,qcd->{permutation}", source, y, coefficient=weight)
    if with_identity_adds:
        first = add(product, coefficients=(scale,))
        total = einsum(f"{permutation}->cadb", add(first))
        outputs = {"r": total, **({"extra": first} if expose else {})}
    else:
        total = einsum(f"{permutation}->cadb", product)
        outputs = {"r": total, **({"extra": product} if expose else {})}
    prog = Program(outputs)
    nodes = execution_nodes(prog)
    shape = RuntimeShapeSpec.from_spaces(
        dimensions=("v", "aux"), simple_spaces={"orbitals": "v", "aux": "aux"}
    )
    arena = plan_symbolic_arena(
        prog, dimension_symbol=shape.dimension_for_index, execution_nodes=nodes
    )
    if alias:
        slots = dict(arena.node_slots)
        slots[nodes.index(total)] = slots[nodes.index(source)]
        arena = replace(arena, node_slots=slots)
    return prog, shape, dict(ordered_outer_products(prog, nodes, arena))


def test_ordered_outer_products_and_cuda_aot_extensions() -> None:
    """Verify ordered outer-sum fusion, FP32 emission, preamble toggle, and DGEMM hook."""
    _, _, matches = _build_outer_chain()
    assert matches
    assert not _build_outer_chain(expose=True)[2]
    assert not _build_outer_chain(scale=-1)[2]
    assert not _build_outer_chain(weight=2)[2]
    assert not _build_outer_chain(permutation="cqdab")[2]
    assert not _build_outer_chain(permutation="qdbac")[2]
    assert not _build_outer_chain(alias=True)[2]

    direct_prog, shape, direct_matches = _build_outer_chain(with_identity_adds=False)
    assert direct_matches

    fused_fp64 = emit_runtime_aot_cuda(
        [RuntimeAotFunction("outer_fused", direct_prog, fuse_ordered_outer_sums=True)],
        shape,
        namespace="aot_outer_fp64",
        dgemm_hook_macro="CUSTOM_AOT_DGEMM_HOOK",
    )
    assert "#include <string>" in fused_fp64
    assert "cudaGetErrorString(status)" in fused_fp64
    assert "AOT CUDA grid dimension exceeds maxGridSize.x" in fused_fp64
    assert "(n - 1U) / 256U + 1U" in fused_fp64
    assert "CUSTOM_AOT_DGEMM_HOOK" in fused_fp64
    assert "__dmul_rn" in fused_fp64
    assert "outer_fused_outer_sum" in fused_fp64

    fused_fp32 = emit_runtime_aot_cuda(
        [
            RuntimeAotFunction(
                "outer_fused_fp32", direct_prog, fuse_ordered_outer_sums=True
            )
        ],
        shape,
        namespace="aot_outer_fp32",
        scalar_type="float",
        include_header_preamble=False,
        dgemm_hook_macro="CUSTOM_AOT_DGEMM_HOOK",
    )
    assert "#pragma once" not in fused_fp32
    assert "cublasSgemm" in fused_fp32
    assert "float* arena" in fused_fp32
    assert "__fmul_rn" in fused_fp32
    assert "CUSTOM_AOT_DGEMM_HOOK" not in fused_fp32

    m_space = IndexSpace("rows", "orbital", 3)
    n_space = IndexSpace("cols", "orbital", 4)
    i, j = Index("i", m_space), Index("j", n_space)
    t_prog = prepare_runtime_program(
        Program(
            {
                "out": transpose(
                    input_tensor("a", TensorSpec((i, j), role="input")), (1, 0)
                )
            }
        ),
        backend="cuda",
    )
    t_shape = RuntimeShapeSpec.from_spaces(
        dimensions=("m", "n"), simple_spaces={"rows": "m", "cols": "n"}
    )
    default_hdr = emit_runtime_aot_cuda(
        [RuntimeAotFunction("tr", t_prog)], t_shape, namespace="tr_ns"
    )
    assert "#if defined(" not in default_hdr

    with pytest.raises(ValueError, match="scalar_type"):
        emit_runtime_aot_cuda(
            [RuntimeAotFunction("tr", t_prog)],
            t_shape,
            namespace="tr_ns",
            scalar_type="half",
        )
    with pytest.raises(ValueError, match="DGEMM hook macro name"):
        emit_runtime_aot_cuda(
            [RuntimeAotFunction("tr", t_prog)],
            t_shape,
            namespace="tr_ns",
            dgemm_hook_macro="bad-macro!",
        )
