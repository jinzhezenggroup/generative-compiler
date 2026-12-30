"""Systematic compiler testing framework for generative-compiler.

Provides four reusable testing layers:

- :mod:`.oracles`: Cross-backend numerical parity (interpreter, optimizer,
  ``NativeTensorProgram``, ``cpu_resident``, ``cuda_emit``, ``webgpu_emit``),
  dynamic-shape symbolic propagation & runtime parity, and 1st/2nd-order AD
  finite-difference verification.
- :mod:`.op_matrix`: Declarative ``OpCase`` differential matrix driving
  ``array_api.namespace``, ``mlip.array_api_trace.ArrayApiTracer``,
  ``torch_fx`` (``lower_fx_to_tensor_ir`` + ``torch.compile``), and
  ``jax_jaxpr`` (``lower_jaxpr_to_tensor_ir`` + ``compile_jax_function``)
  against NumPy/PyTorch/JAX references.
- :mod:`.strategies`: Hypothesis strategies generating valid, bounded TensorIR
  DAGs with guaranteed safe input domains for property-based fuzzing.
"""

from .builders import build_bilinear_spline_scatter_program
from .op_matrix import (
    InputSpec,
    OpCase,
    make_case_inputs,
    run_array_api_case,
    run_jax_jaxpr_case,
    run_torch_fx_case,
)
from .oracles import (
    assert_ad_parity,
    assert_allclose_typed,
    assert_dynamic_parity,
    assert_program_parity,
    make_generic_input,
)
from .strategies import GeneratedProgram, tensorir_dag_strategy

__all__ = [
    "GeneratedProgram",
    "InputSpec",
    "OpCase",
    "assert_ad_parity",
    "assert_allclose_typed",
    "assert_dynamic_parity",
    "assert_program_parity",
    "build_bilinear_spline_scatter_program",
    "make_case_inputs",
    "make_generic_input",
    "run_array_api_case",
    "run_jax_jaxpr_case",
    "run_torch_fx_case",
    "tensorir_dag_strategy",
]
