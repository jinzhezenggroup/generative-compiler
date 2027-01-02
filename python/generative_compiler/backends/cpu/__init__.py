"""CPU C++17 / OpenMP ahead-of-time and dynamic resident compiler backend.

Target-isolated from CUDA: never imports ``backends.cuda`` or CUDA emitters.
"""

from __future__ import annotations

import importlib
import typing

from ...low_ir.emit_cpp import emit_cpp_kernel, emit_cpp_module
from .cpu_emit import emit_cpu as emit_small_cpu_source
from .cpu_resident_dynamic_emit import (
    emit_cpu_resident_dynamic_source,
    pack_cpu_resident_dynamic_bundle,
)
from .cpu_resident_emit import CpuResidentBundle
from .native_dynamic_cpu import (
    cpu_linalg_include_guard,
    emit_cpu_function,
    emit_cpu_node,
    emit_independent_cpu,
)
from .scalar_cpp import emit_scalar_cpp, emit_scalar_cpp_statement
from .selfhosted_runtime import (
    HostTensor,
    SelfHostedCpuModule,
    SelfHostedLowIrModule,
    compile_selfhosted_cpu,
    compile_selfhosted_low_ir,
    eval_program_selfhosted,
)
from .selfhosted_tabulate import (
    SelfHostedHermiteTable,
    SelfHostedRationalApprox,
    SelfHostedTabulatedRadialResult,
    fit_certified_hermite_1d_table_selfhosted,
    fit_certified_rational_1d_selfhosted,
    fit_hermite_cubic_table_selfhosted,
    fit_hermite_quintic_table_selfhosted,
    tabulate_radial_mlp_program_selfhosted,
)

if typing.TYPE_CHECKING:
    from ..export import CpuCompileOptions
    from .cpu import NativeTensorProgram, emit_cpu

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "CpuCompileOptions": ("generative_compiler.backends.export", "CpuCompileOptions"),
    "NativeTensorProgram": (
        "generative_compiler.backends.cpu.cpu",
        "NativeTensorProgram",
    ),
    "emit_cpu": ("generative_compiler.backends.cpu.cpu", "emit_cpu"),
}


def __getattr__(name: str) -> typing.Any:
    target = _LAZY_ATTRS.get(name)
    if target is not None:
        mod_name, attr = target
        val = getattr(importlib.import_module(mod_name), attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CpuCompileOptions",
    "CpuResidentBundle",
    "HostTensor",
    "NativeTensorProgram",
    "SelfHostedCpuModule",
    "SelfHostedHermiteTable",
    "SelfHostedLowIrModule",
    "SelfHostedRationalApprox",
    "SelfHostedTabulatedRadialResult",
    "compile_selfhosted_cpu",
    "compile_selfhosted_low_ir",
    "cpu_linalg_include_guard",
    "emit_cpp_kernel",
    "emit_cpp_module",
    "emit_cpu",
    "emit_cpu_function",
    "emit_cpu_node",
    "emit_cpu_resident_dynamic_source",
    "emit_independent_cpu",
    "emit_scalar_cpp",
    "emit_scalar_cpp_statement",
    "emit_small_cpu_source",
    "eval_program_selfhosted",
    "fit_certified_hermite_1d_table_selfhosted",
    "fit_certified_rational_1d_selfhosted",
    "fit_hermite_cubic_table_selfhosted",
    "fit_hermite_quintic_table_selfhosted",
    "pack_cpu_resident_dynamic_bundle",
    "tabulate_radial_mlp_program_selfhosted",
]
