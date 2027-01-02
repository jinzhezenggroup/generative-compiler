"""Sensitivity-guided per-region precision search with observable error budgets.

Selects explicit per-region precision contracts (operand conversion, compute,
accumulation, storage, and explicit TensorIR ``cast`` boundaries) subject to
separate caller-defined tolerances on primal values, AD derivatives (JVP/VJP),
and caller-defined derived observables (such as assembled atomic forces or
solver residuals).

Design guarantees:
- **Fail-closed empirical qualification**: every complete candidate (including
  joint multi-region combinations) is validated end-to-end against an FP64
  reference across ALL requested endpoints on independent validation inputs
  before any ranking or timing occurs. Any single failed observable, non-finite
  value, unsupported cast, or missing evidence rejects the candidate.
- **Explicit provenance**: validation reports ``validation_kind="empirical_samples"``
  and explicitly notes that agreement on sampled validation inputs does NOT
  establish an analytical uniform error bound across unseen inputs.
- **Backend contract preservation**: native-dynamic backends invoke
  :func:`generative_compiler.tensor.native_dynamic_common.validate_dynamic_precision_schedule`
  directly and record explicit fallbacks rather than bypassing uniform-storage
  invariants.
- **Weight-aware qualification cache**: :class:`PrecisionQualificationCache`
  keys entries by program logical hash, weight content digest, backend, target,
  input regime signature, and tolerance policy so changing weights invalidates
  cached precision plans automatically.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import math
import os
import time
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction

import numpy as np

from generative_compiler.common.cuda_target import (
    CudaTargetInfo,
    cuda_target_info,
    normalize_cuda_architecture,
)
from generative_compiler.common.precision import PrecisionDirective
from generative_compiler.common.provenance import canonical_hash

from ..ad.autodiff import _jvp_node, _vjp_node, jvp, vjp
from ..ir.interpreter import _evaluate, execute
from ..ir.ir import BINARY_TRANSCENDENTALS, TRANSCENDENTALS, Node
from ..ir.program import Program
from .precision import (
    MIXED_ACCUMULATION_OPS,
    REDUCTION_OPS,
    SENSITIVE_OPS,
    PrecisionSchedule,
    describe_precision,
    lower_precision,
    validate_dynamic_precision_schedule,
)

if typing.TYPE_CHECKING:
    from ..ir.types import TensorSpec

PRECISION_SEARCH_SCHEMA = "generativeqc.tensor.precision-search.v1"
PRECISION_CACHE_SCHEMA = "generativeqc.tensor.precision-qualification-cache.v1"
EMPIRICAL_VALIDATION_KIND: typing.Literal["empirical_samples"] = "empirical_samples"
EMPIRICAL_VALIDATION_DISCLAIMER = (
    "Empirical qualification confirms agreement only on the tested validation "
    "samples and does not establish a uniform analytical error bound across "
    "unseen inputs."
)

ObservableNorm = typing.Literal["max", "rmse", "l2", "rel_max", "rel_l2"]
ObservableNormalization = typing.Literal["total", "per_element", "per_site"]
DerivativeKind = typing.Literal["vjp", "jvp"]
RegionPrecisionTier = typing.Literal[
    "fp64",
    "fp32_accum64",
    "fp32",
    "bf16_accum32",
    "fp16_accum32",
]
RegionFormat = typing.Literal["float64", "float32", "bfloat16", "float16"]
RegionKind = typing.Literal[
    "ordinary",
    "reduction",
    "contraction",
    "sensitive",
    "linalg",
]

_VALID_NORMS = frozenset(("max", "rmse", "l2", "rel_max", "rel_l2"))
_VALID_NORMALIZATIONS = frozenset(("total", "per_element", "per_site"))
_VALID_DERIVATIVE_KINDS = frozenset(("vjp", "jvp"))
_VALID_TIERS: tuple[RegionPrecisionTier, ...] = (
    "fp64",
    "fp32_accum64",
    "fp32",
    "bf16_accum32",
    "fp16_accum32",
)
_VALID_BACKENDS = frozenset(
    ("cpu", "cuda", "native_dynamic", "cpu_dynamic", "cuda_dynamic", "webgpu")
)
_DYNAMIC_UNIFORM_BACKENDS = frozenset(("native_dynamic", "cpu_dynamic", "cuda_dynamic"))

_CONTRACTION_OPS = frozenset(("einsum", "grouped_einsum"))
_ALL_REDUCTION_OPS = frozenset(
    REDUCTION_OPS
    | {
        "runtime_indexed_scatter_add",
        "runtime_segment_sum",
        "grouped_einsum",
    }
)
_LINALG_AND_SPECTRAL_OPS = frozenset(
    (
        "cholesky",
        "triangular_solve",
        "solve",
        "eigh_values",
        "eigh_vectors",
        "fft",
        "ifft",
    )
)
_LOWP_UNSUPPORTED_OPS = frozenset(
    _LINALG_AND_SPECTRAL_OPS
    | {
        "cubic_spline_1d",
        "prng_uniform",
        "prng_normal",
        "external_call",
        "external_call_out",
    }
)
_ALL_SENSITIVE_OPS = frozenset(
    SENSITIVE_OPS
    | TRANSCENDENTALS
    | BINARY_TRANSCENDENTALS
    | _LINALG_AND_SPECTRAL_OPS
    | {"cubic_spline_1d", "conv_nd", "conv_nd_transpose"}
)

# Numeric format limits: (max_finite, min_normal, machine_eps)
_FORMAT_LIMITS: dict[RegionFormat, tuple[float, float, float]] = {
    "float16": (
        float(np.finfo(np.float16).max),
        float(np.finfo(np.float16).tiny),
        2.0**-10,
    ),
    "bfloat16": (
        float.fromhex("0x1.fep+127"),
        float(np.finfo(np.float32).tiny),
        2.0**-7,
    ),
    "float32": (
        float(np.finfo(np.float32).max),
        float(np.finfo(np.float32).tiny),
        2.0**-23,
    ),
    "float64": (
        float(np.finfo(np.float64).max),
        float(np.finfo(np.float64).tiny),
        2.0**-52,
    ),
}

# Tuple: (operand_dtype, compute_dtype, accumulation_dtype, storage_dtype)
_TIER_SPECS: dict[
    RegionPrecisionTier,
    tuple[
        RegionFormat,
        RegionFormat,
        typing.Literal["float32", "float64"],
        typing.Literal["float32", "float64"],
    ],
] = {
    "fp64": ("float64", "float64", "float64", "float64"),
    "fp32_accum64": ("float32", "float32", "float64", "float32"),
    "fp32": ("float32", "float32", "float32", "float32"),
    "bf16_accum32": ("bfloat16", "bfloat16", "float32", "float32"),
    "fp16_accum32": ("float16", "float16", "float32", "float32"),
}

# Relative hardware cost weights (lower is cheaper/faster on target hardware).
_TIER_COST_WEIGHT: dict[RegionPrecisionTier, float] = {
    "fp16_accum32": 1.0,
    "bf16_accum32": 1.2,
    "fp32": 2.0,
    "fp32_accum64": 2.5,
    "fp64": 4.0,
}

# Precision rank from lowest (0) to highest (4).
_TIER_PRECISION_RANK: dict[RegionPrecisionTier, int] = {
    "fp16_accum32": 0,
    "bf16_accum32": 1,
    "fp32": 2,
    "fp32_accum64": 3,
    "fp64": 4,
}


class _CandidateFailure(Exception):
    """Internal fail-closed carrier for candidate lowering/evaluation rejection."""

    def __init__(
        self, reason: str, stage: typing.Literal["lowering", "validation"]
    ) -> None:
        super().__init__(reason)
        self.reason: str = reason
        self.stage: typing.Literal["lowering", "validation"] = stage


def _check_nonempty_str(value: typing.Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


@dataclass(frozen=True)
class ObservableTolerance:
    """Named error tolerance specification for one observable endpoint.

    Supports absolute (``atol``) and relative (``rtol``) terms under five norms
    (``"max"``, ``"rmse"``, ``"l2"``, ``"rel_max"``, ``"rel_l2"``), optional
    explicit ``reference_scale``, physical ``units`` metadata, and
    ``normalization`` (``"total"``, ``"per_element"``, or ``"per_site"``).
    """

    name: str
    norm: ObservableNorm = "max"
    atol: float = 0.0
    rtol: float = 0.0
    reference_scale: float | None = None
    units: str = ""
    normalization: ObservableNormalization = "total"
    site_count: int | None = None
    site_count_input: str | None = None

    def __post_init__(self) -> None:
        _check_nonempty_str(self.name, "observable tolerance name")
        if self.norm not in _VALID_NORMS:
            raise ValueError(
                f"norm must be one of {sorted(_VALID_NORMS)}, got {self.norm!r}"
            )
        if not (
            isinstance(self.atol, (int, float))
            and math.isfinite(self.atol)
            and self.atol >= 0.0
        ):
            raise ValueError(f"atol must be finite and >= 0, got {self.atol!r}")
        if not (
            isinstance(self.rtol, (int, float))
            and math.isfinite(self.rtol)
            and self.rtol >= 0.0
        ):
            raise ValueError(f"rtol must be finite and >= 0, got {self.rtol!r}")
        if self.reference_scale is not None and not (
            isinstance(self.reference_scale, (int, float))
            and math.isfinite(self.reference_scale)
            and self.reference_scale > 0.0
        ):
            raise ValueError(
                f"reference_scale must be finite and > 0, got {self.reference_scale!r}"
            )
        if not isinstance(self.units, str):
            raise TypeError("units must be a string")
        if self.normalization not in _VALID_NORMALIZATIONS:
            raise ValueError(
                f"normalization must be one of {sorted(_VALID_NORMALIZATIONS)}, "
                f"got {self.normalization!r}"
            )
        if self.site_count is not None and (
            type(self.site_count) is not int or self.site_count < 1
        ):
            raise ValueError(
                f"site_count must be a positive int, got {self.site_count!r}"
            )
        if self.site_count_input is not None:
            _check_nonempty_str(self.site_count_input, "site_count_input")
        object.__setattr__(self, "atol", float(self.atol))
        object.__setattr__(self, "rtol", float(self.rtol))
        if self.reference_scale is not None:
            object.__setattr__(self, "reference_scale", float(self.reference_scale))

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "name": self.name,
            "norm": self.norm,
            "atol": self.atol,
            "rtol": self.rtol,
            "reference_scale": self.reference_scale,
            "units": self.units,
            "normalization": self.normalization,
            "site_count": self.site_count,
            "site_count_input": self.site_count_input,
        }


@dataclass(frozen=True)
class DerivativeEndpoint:
    """Explicit JVP or VJP derivative endpoint to qualify alongside primal values.

    For example, conservative forces ``F = -dE/dx`` are expressed as::

        DerivativeEndpoint(
            name="forces",
            kind="vjp",
            output_name="energy",
            input_name="x",
            scale=-1.0,
        )
    """

    name: str
    kind: DerivativeKind
    output_name: str
    input_name: str
    scale: float = 1.0
    cotangent: np.ndarray | None = None
    tangent: np.ndarray | None = None

    def __post_init__(self) -> None:
        _check_nonempty_str(self.name, "derivative endpoint name")
        if self.kind not in _VALID_DERIVATIVE_KINDS:
            raise ValueError(
                f"derivative kind must be 'vjp' or 'jvp', got {self.kind!r}"
            )
        _check_nonempty_str(self.output_name, "derivative output_name")
        _check_nonempty_str(self.input_name, "derivative input_name")
        if not (
            isinstance(self.scale, (int, float))
            and math.isfinite(self.scale)
            and self.scale != 0.0
        ):
            raise ValueError(
                f"derivative scale must be finite and nonzero, got {self.scale!r}"
            )
        object.__setattr__(self, "scale", float(self.scale))
        if self.cotangent is not None:
            arr = np.array(self.cotangent, copy=True)
            arr.flags.writeable = False
            object.__setattr__(self, "cotangent", arr)
        if self.tangent is not None:
            arr = np.array(self.tangent, copy=True)
            arr.flags.writeable = False
            object.__setattr__(self, "tangent", arr)

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "output_name": self.output_name,
            "input_name": self.input_name,
            "scale": self.scale,
            "cotangent_digest": (
                None if self.cotangent is None else _array_digest(self.cotangent)
            ),
            "tangent_digest": (
                None if self.tangent is None else _array_digest(self.tangent)
            ),
        }


def _json_safe_float(value: float) -> float | str:
    """Convert non-finite floats to JSON-safe string tokens for strict serialization."""
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0.0 else "-inf"
    return float(value)


def _fingerprint_callable_value(
    obj: typing.Any,
    *,
    _seen: set[int] | None = None,
    _depth: int = 0,
) -> tuple[bool, typing.Any]:
    """Deterministically fingerprint closure/default/callable state for cache keys.

    Returns ``(cacheable, payload)``. Returns ``(False, ...)`` when encountering
    opaque or cyclic state that cannot be safely content-addressed.
    """
    if _depth > 16:
        return False, "max_depth_exceeded"
    if obj is None or isinstance(obj, (bool, int, str)):
        return True, obj
    if isinstance(obj, float):
        return True, _json_safe_float(obj)
    if isinstance(obj, complex):
        return True, {
            "__type__": "complex",
            "re": _json_safe_float(obj.real),
            "im": _json_safe_float(obj.imag),
        }
    if isinstance(obj, (bytes, bytearray)):
        return True, {
            "__type__": "bytes",
            "sha256": hashlib.sha256(bytes(obj)).hexdigest(),
        }
    if isinstance(obj, Fraction):
        return True, {"__type__": "fraction", "n": obj.numerator, "d": obj.denominator}
    if isinstance(obj, os.PathLike):
        return True, {"__type__": "path", "value": os.fspath(obj)}
    if isinstance(obj, np.ndarray):
        return True, {"__type__": "ndarray", "digest": _array_digest(obj)}
    if isinstance(obj, np.generic):
        return True, {
            "__type__": "np_scalar",
            "dtype": str(obj.dtype),
            "digest": _array_digest(np.asarray(obj)),
        }

    seen = set() if _seen is None else _seen
    obj_id = id(obj)
    if obj_id in seen:
        return False, "cyclic_reference"

    if isinstance(obj, (tuple, list)):
        seen.add(obj_id)
        items: list[typing.Any] = []
        try:
            for item in obj:
                ok, fp = _fingerprint_callable_value(
                    item, _seen=seen, _depth=_depth + 1
                )
                if not ok:
                    return False, fp
                items.append(fp)
        finally:
            seen.remove(obj_id)
        return True, {"__type__": type(obj).__name__, "items": items}

    if isinstance(obj, (set, frozenset)):
        seen.add(obj_id)
        set_items: list[typing.Any] = []
        try:
            for item in obj:
                ok, fp = _fingerprint_callable_value(
                    item, _seen=seen, _depth=_depth + 1
                )
                if not ok:
                    return False, fp
                set_items.append(fp)
        finally:
            seen.remove(obj_id)
        encoded = sorted(canonical_hash(item) for item in set_items)
        return True, {"__type__": type(obj).__name__, "digests": encoded}

    if isinstance(obj, Mapping):
        seen.add(obj_id)
        entries: list[tuple[str, typing.Any]] = []
        try:
            for k, v in obj.items():
                ok_k, fp_k = _fingerprint_callable_value(
                    k, _seen=seen, _depth=_depth + 1
                )
                if not ok_k:
                    return False, fp_k
                ok_v, fp_v = _fingerprint_callable_value(
                    v, _seen=seen, _depth=_depth + 1
                )
                if not ok_v:
                    return False, fp_v
                entries.append((canonical_hash(fp_k), [fp_k, fp_v]))
        finally:
            seen.remove(obj_id)
        entries.sort(key=lambda pair: pair[0])
        return True, {"__type__": "mapping", "entries": [pair[1] for pair in entries]}

    if isinstance(obj, functools.partial):
        seen.add(obj_id)
        try:
            ok_fn, fp_fn = _fingerprint_callable(
                obj.func, _seen=seen, _depth=_depth + 1
            )
            if not ok_fn:
                return False, fp_fn
            ok_a, fp_a = _fingerprint_callable_value(
                obj.args, _seen=seen, _depth=_depth + 1
            )
            if not ok_a:
                return False, fp_a
            ok_kw, fp_kw = _fingerprint_callable_value(
                obj.keywords or {}, _seen=seen, _depth=_depth + 1
            )
            if not ok_kw:
                return False, fp_kw
        finally:
            seen.remove(obj_id)
        return True, {
            "__type__": "partial",
            "func": fp_fn,
            "args": fp_a,
            "keywords": fp_kw,
        }

    if callable(obj):
        return _fingerprint_callable(obj, _seen=seen, _depth=_depth + 1)

    # Custom data-holding instances: hash class identity + __dict__ / __slots__.
    cls = type(obj)
    obj_dict = getattr(obj, "__dict__", None)
    slots = getattr(cls, "__slots__", ())
    if isinstance(slots, str):
        slots = (slots,)
    if obj_dict is not None or slots:
        seen.add(obj_id)
        state: dict[str, typing.Any] = {}
        try:
            if isinstance(obj_dict, dict):
                for k, v in sorted(obj_dict.items()):
                    ok_v, fp_v = _fingerprint_callable_value(
                        v, _seen=seen, _depth=_depth + 1
                    )
                    if not ok_v:
                        return False, fp_v
                    state[str(k)] = fp_v
            for slot_name in slots:
                if hasattr(obj, slot_name):
                    ok_v, fp_v = _fingerprint_callable_value(
                        getattr(obj, slot_name), _seen=seen, _depth=_depth + 1
                    )
                    if not ok_v:
                        return False, fp_v
                    state[str(slot_name)] = fp_v
        finally:
            seen.remove(obj_id)
        return True, {
            "__type__": f"{cls.__module__}.{cls.__qualname__}",
            "state": state,
        }

    return False, f"opaque:{cls.__module__}.{cls.__qualname__}"


def _fingerprint_callable(
    fn: typing.Any,
    *,
    _seen: set[int] | None = None,
    _depth: int = 0,
) -> tuple[bool, typing.Any]:
    """Deterministically fingerprint a Python callable including closure and state."""
    if _depth > 16:
        return False, "max_depth_exceeded"
    if isinstance(fn, functools.partial):
        return _fingerprint_callable_value(fn, _seen=_seen, _depth=_depth)

    seen = set() if _seen is None else _seen
    fn_id = id(fn)
    if fn_id in seen:
        return False, "cyclic_callable"
    seen.add(fn_id)
    try:
        payload: dict[str, typing.Any] = {
            "module": getattr(fn, "__module__", None),
            "qualname": getattr(fn, "__qualname__", type(fn).__qualname__),
        }
        code = getattr(fn, "__code__", None)
        if code is None and callable(fn) and not isinstance(fn, type):
            # Callable object instance: fingerprint __call__ code + instance state.
            call_fn = fn.__call__
            code = getattr(call_fn, "__code__", None)
            cls = type(fn)
            obj_dict = getattr(fn, "__dict__", None)
            slots = getattr(cls, "__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            if obj_dict is None and not slots and code is None:
                return False, f"opaque_callable:{cls.__module__}.{cls.__qualname__}"
            state: dict[str, typing.Any] = {}
            if isinstance(obj_dict, dict):
                for k, v in sorted(obj_dict.items()):
                    ok_v, fp_v = _fingerprint_callable_value(
                        v, _seen=seen, _depth=_depth + 1
                    )
                    if not ok_v:
                        return False, fp_v
                    state[str(k)] = fp_v
            for slot_name in slots:
                if hasattr(fn, slot_name):
                    ok_v, fp_v = _fingerprint_callable_value(
                        getattr(fn, slot_name), _seen=seen, _depth=_depth + 1
                    )
                    if not ok_v:
                        return False, fp_v
                    state[str(slot_name)] = fp_v
            payload["instance_type"] = f"{cls.__module__}.{cls.__qualname__}"
            payload["instance_state"] = state
            fn_for_meta = call_fn
        else:
            fn_for_meta = fn
            bound_self = getattr(fn, "__self__", None)
            if bound_self is not None and not isinstance(bound_self, type):
                ok_s, fp_s = _fingerprint_callable_value(
                    bound_self, _seen=seen, _depth=_depth + 1
                )
                if not ok_s:
                    return False, fp_s
                payload["bound_self"] = fp_s

        if code is not None:
            h = hashlib.sha256()
            h.update(code.co_code)
            h.update(repr(code.co_consts).encode("utf-8"))
            h.update(repr(code.co_varnames).encode("utf-8"))
            h.update(repr(code.co_freevars).encode("utf-8"))
            payload["code_digest"] = h.hexdigest()
        else:
            # Builtin or C callable without __code__: only safe if named in a module.
            if payload["module"] is None or getattr(fn, "__qualname__", None) is None:
                return False, f"opaque_callable:{type(fn).__qualname__}"
            payload["code_digest"] = None

        closure = getattr(fn_for_meta, "__closure__", None)
        if closure:
            closure_fps: list[typing.Any] = []
            for cell in closure:
                try:
                    cell_val = cell.cell_contents
                except ValueError:
                    closure_fps.append({"__empty_cell__": True})
                    continue
                ok_c, fp_c = _fingerprint_callable_value(
                    cell_val, _seen=seen, _depth=_depth + 1
                )
                if not ok_c:
                    return False, fp_c
                closure_fps.append(fp_c)
            payload["closure"] = closure_fps

        defaults = getattr(fn_for_meta, "__defaults__", None)
        if defaults is not None:
            ok_d, fp_d = _fingerprint_callable_value(
                defaults, _seen=seen, _depth=_depth + 1
            )
            if not ok_d:
                return False, fp_d
            payload["defaults"] = fp_d

        kwdefaults = getattr(fn_for_meta, "__kwdefaults__", None)
        if kwdefaults is not None:
            ok_k, fp_k = _fingerprint_callable_value(
                kwdefaults, _seen=seen, _depth=_depth + 1
            )
            if not ok_k:
                return False, fp_k
            payload["kwdefaults"] = fp_k

        return True, payload
    finally:
        seen.remove(fn_id)


@dataclass(frozen=True)
class DerivedObservable:
    """Caller-defined post-processed observable evaluated on candidate & reference.

    ``fn(observables, feeds) -> np.ndarray`` receives a mapping of all evaluated
    primal outputs and derivative endpoints together with the current sample's
    input ``feeds`` (e.g., to assemble conservative atomic forces from edge
    gradients and ``dst_idx``/``src_idx``, or to compute a solver residual).

    Pass ``cache_key`` to supply an explicit deterministic cache identity when
    ``fn`` captures opaque external state; otherwise closures, defaults,
    ``functools.partial`` bindings, and instance state are fingerprinted
    automatically and opaque callables disable caching fail-closed.
    """

    name: str
    fn: Callable[[Mapping[str, np.ndarray], Mapping[str, np.ndarray]], np.ndarray]
    description: str = ""
    cache_key: str | None = None

    def __post_init__(self) -> None:
        _check_nonempty_str(self.name, "derived observable name")
        if not callable(self.fn):
            raise TypeError("derived observable fn must be callable")
        if not isinstance(self.description, str):
            raise TypeError("derived observable description must be a string")
        if self.cache_key is not None:
            _check_nonempty_str(self.cache_key, "derived observable cache_key")

    @property
    def is_cacheable(self) -> bool:
        if self.cache_key is not None:
            return True
        ok, _ = _fingerprint_callable(self.fn)
        return ok

    def to_payload(self) -> dict[str, typing.Any]:
        if self.cache_key is not None:
            return {
                "name": self.name,
                "description": self.description,
                "cache_key": self.cache_key,
                "cacheable": True,
            }
        ok, fp = _fingerprint_callable(self.fn)
        return {
            "name": self.name,
            "description": self.description,
            "cacheable": ok,
            "callable_fingerprint": fp,
        }


@dataclass(frozen=True)
class PrecisionErrorBudget:
    """Complete multi-observable error budget for per-region precision search.

    Every requested derivative endpoint and every derived observable must have
    an explicit entry in ``tolerances`` so no requested quantity can silently
    escape qualification.
    """

    tolerances: tuple[ObservableTolerance, ...]
    derivatives: tuple[DerivativeEndpoint, ...] = ()
    derived_observables: tuple[DerivedObservable, ...] = ()
    require_all_floating_outputs: bool = False

    def __post_init__(self) -> None:
        tols = tuple(self.tolerances)
        derivs = tuple(self.derivatives)
        derived = tuple(self.derived_observables)
        object.__setattr__(self, "tolerances", tols)
        object.__setattr__(self, "derivatives", derivs)
        object.__setattr__(self, "derived_observables", derived)
        if not tols:
            raise ValueError(
                "PrecisionErrorBudget requires at least one ObservableTolerance"
            )
        if any(not isinstance(t, ObservableTolerance) for t in tols):
            raise TypeError("tolerances must contain ObservableTolerance instances")
        if any(not isinstance(d, DerivativeEndpoint) for d in derivs):
            raise TypeError("derivatives must contain DerivativeEndpoint instances")
        if any(not isinstance(o, DerivedObservable) for o in derived):
            raise TypeError(
                "derived_observables must contain DerivedObservable instances"
            )
        tol_names = [t.name for t in tols]
        if len(set(tol_names)) != len(tol_names):
            raise ValueError(
                "duplicate ObservableTolerance names in PrecisionErrorBudget"
            )
        deriv_names = [d.name for d in derivs]
        if len(set(deriv_names)) != len(deriv_names):
            raise ValueError(
                "duplicate DerivativeEndpoint names in PrecisionErrorBudget"
            )
        derived_names = [o.name for o in derived]
        if len(set(derived_names)) != len(derived_names):
            raise ValueError(
                "duplicate DerivedObservable names in PrecisionErrorBudget"
            )
        overlap = set(deriv_names) & set(derived_names)
        if overlap:
            raise ValueError(
                f"derivative and derived observable names must be disjoint: {sorted(overlap)}"
            )
        tol_set = set(tol_names)
        missing_deriv = [name for name in deriv_names if name not in tol_set]
        if missing_deriv:
            raise ValueError(
                f"derivative endpoint(s) missing explicit ObservableTolerance: {missing_deriv}"
            )
        missing_derived = [name for name in derived_names if name not in tol_set]
        if missing_derived:
            raise ValueError(
                f"derived observable(s) missing explicit ObservableTolerance: {missing_derived}"
            )
        if type(self.require_all_floating_outputs) is not bool:
            raise TypeError("require_all_floating_outputs must be a bool")

    @property
    def tolerance_map(self) -> dict[str, ObservableTolerance]:
        return {t.name: t for t in self.tolerances}

    @property
    def policy_digest(self) -> str:
        return canonical_hash(self.to_payload())

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "tolerances": [t.to_payload() for t in self.tolerances],
            "derivatives": [d.to_payload() for d in self.derivatives],
            "derived_observables": [o.to_payload() for o in self.derived_observables],
            "require_all_floating_outputs": self.require_all_floating_outputs,
        }


@dataclass(frozen=True)
class PrecisionRegion:
    """One partitioned compute region and its calibration-stage diagnostics."""

    region_id: str
    node_names: tuple[str, ...]
    ops: tuple[str, ...]
    source_dtype: str
    kind: RegionKind
    element_count: int
    has_mixed_accumulation_ops: bool
    max_abs_operand: float
    min_nonzero_operand: float
    cancellation_ratio: float
    adjoint_sensitivity: float
    protected_reasons: tuple[str, ...] = ()

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "region_id": self.region_id,
            "node_names": list(self.node_names),
            "ops": list(self.ops),
            "source_dtype": self.source_dtype,
            "kind": self.kind,
            "element_count": self.element_count,
            "has_mixed_accumulation_ops": self.has_mixed_accumulation_ops,
            "max_abs_operand": self.max_abs_operand,
            "min_nonzero_operand": self.min_nonzero_operand,
            "cancellation_ratio": self.cancellation_ratio,
            "adjoint_sensitivity": self.adjoint_sensitivity,
            "protected_reasons": list(self.protected_reasons),
        }


@dataclass(frozen=True)
class ObservableErrorSummary:
    """Worst-case empirical validation summary for one observable endpoint."""

    name: str
    source_kind: typing.Literal["output", "vjp", "jvp", "derived"]
    norm: ObservableNorm
    units: str
    normalization: ObservableNormalization
    atol: float
    rtol: float
    worst_error: float
    worst_abs_error: float
    worst_threshold: float
    passed: bool
    sample_count: int

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "name": self.name,
            "source_kind": self.source_kind,
            "norm": self.norm,
            "units": self.units,
            "normalization": self.normalization,
            "atol": _json_safe_float(self.atol),
            "rtol": _json_safe_float(self.rtol),
            "worst_error": _json_safe_float(self.worst_error),
            "worst_abs_error": _json_safe_float(self.worst_abs_error),
            "worst_threshold": _json_safe_float(self.worst_threshold),
            "passed": self.passed,
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True)
class BackendPrecisionDecision:
    """Effective precision lowering decision for one region on a target backend."""

    region_id: str
    node_names: tuple[str, ...]
    requested_tier: RegionPrecisionTier
    effective_tier: RegionPrecisionTier
    operand_dtype: RegionFormat
    compute_dtype: RegionFormat
    accumulation_dtype: typing.Literal["float32", "float64"]
    storage_dtype: typing.Literal["float32", "float64"]
    backend: str
    target: str
    supported: bool
    note: str = ""

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "region_id": self.region_id,
            "node_names": list(self.node_names),
            "requested_tier": self.requested_tier,
            "effective_tier": self.effective_tier,
            "operand_dtype": self.operand_dtype,
            "compute_dtype": self.compute_dtype,
            "accumulation_dtype": self.accumulation_dtype,
            "storage_dtype": self.storage_dtype,
            "backend": self.backend,
            "target": self.target,
            "supported": self.supported,
            "note": self.note,
        }


@dataclass(frozen=True)
class RejectedCandidate:
    """Audit record for one rejected per-region precision candidate."""

    candidate_id: str
    region_tiers: dict[str, RegionPrecisionTier]
    reason: str
    failed_observables: tuple[str, ...]
    worst_observed_errors: dict[str, float]
    stage: typing.Literal["screening", "lowering", "backend", "validation"]

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "candidate_id": self.candidate_id,
            "region_tiers": dict(sorted(self.region_tiers.items())),
            "reason": self.reason,
            "failed_observables": list(self.failed_observables),
            "worst_observed_errors": {
                k: _json_safe_float(v)
                for k, v in sorted(self.worst_observed_errors.items())
            },
            "stage": self.stage,
        }


@dataclass(frozen=True)
class PrecisionSearchResult:
    """Structured result and empirical audit record of per-region precision search."""

    selected_schedule: PrecisionSchedule
    lowered_program: Program
    worst_observed_errors: dict[str, float]
    per_observable_errors: tuple[ObservableErrorSummary, ...]
    cast_traffic_bytes: int
    cast_count: int
    search_time_s: float
    steady_state_time_s: float
    backend_decisions: tuple[BackendPrecisionDecision, ...]
    fallback_reasons: tuple[str, ...]
    rejected_candidates: tuple[RejectedCandidate, ...]
    cache_hit: bool
    validation_kind: typing.Literal["empirical_samples"] = EMPIRICAL_VALIDATION_KIND
    qualified: bool = True
    regions: tuple[PrecisionRegion, ...] = ()
    region_tiers: dict[str, RegionPrecisionTier] = field(default_factory=dict)
    cache_key: str = ""
    weight_digest: str = ""
    validation_sample_count: int = 0
    calibration_sample_count: int = 0
    independent_validation: bool = True
    validation_disclaimer: str = EMPIRICAL_VALIDATION_DISCLAIMER
    baseline_steady_state_time_s: float = 0.0

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "schema": PRECISION_SEARCH_SCHEMA,
            "qualified": self.qualified,
            "validation_kind": self.validation_kind,
            "validation_disclaimer": self.validation_disclaimer,
            "independent_validation": self.independent_validation,
            "calibration_sample_count": self.calibration_sample_count,
            "validation_sample_count": self.validation_sample_count,
            "cache_hit": self.cache_hit,
            "cache_key": self.cache_key,
            "weight_digest": self.weight_digest,
            "selected_schedule": self.selected_schedule.to_payload(),
            "region_tiers": dict(sorted(self.region_tiers.items())),
            "regions": [r.to_payload() for r in self.regions],
            "worst_observed_errors": {
                k: _json_safe_float(v)
                for k, v in sorted(self.worst_observed_errors.items())
            },
            "per_observable_errors": [
                e.to_payload() for e in self.per_observable_errors
            ],
            "cast_traffic_bytes": self.cast_traffic_bytes,
            "cast_count": self.cast_count,
            "search_time_s": self.search_time_s,
            "steady_state_time_s": self.steady_state_time_s,
            "baseline_steady_state_time_s": self.baseline_steady_state_time_s,
            "backend_decisions": [d.to_payload() for d in self.backend_decisions],
            "fallback_reasons": list(self.fallback_reasons),
            "rejected_candidates": [r.to_payload() for r in self.rejected_candidates],
        }


def _clone_search_result(result: PrecisionSearchResult) -> PrecisionSearchResult:
    """Deep-clone mutable dict fields so caller mutations never corrupt cache entries."""
    return replace(
        result,
        worst_observed_errors=dict(result.worst_observed_errors),
        region_tiers=dict(result.region_tiers),
        rejected_candidates=tuple(
            replace(
                rc,
                region_tiers=dict(rc.region_tiers),
                worst_observed_errors=dict(rc.worst_observed_errors),
            )
            for rc in result.rejected_candidates
        ),
    )


class PrecisionQualificationCache:
    """In-memory cache of empirically qualified per-region precision plans.

    Entries are keyed by program logical hash, weight content digest, backend,
    target, allowed precision tiers, input regime signature, region partition,
    and tolerance policy digest. Changing weights, tolerances, backend, target,
    or input regime automatically produces a distinct key and invalidates hits.
    Mutable result fields are deep-cloned on both ``put`` and ``get``.
    """

    def __init__(self) -> None:
        self._entries: dict[str, PrecisionSearchResult] = {}
        self.hits: int = 0
        self.misses: int = 0

    def get(self, key: str) -> PrecisionSearchResult | None:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self.hits += 1
        return _clone_search_result(entry)

    def put(self, key: str, result: PrecisionSearchResult) -> None:
        self._entries[key] = _clone_search_result(result)

    def invalidate(self, key: str) -> bool:
        return self._entries.pop(key, None) is not None

    def clear(self) -> None:
        self._entries.clear()
        self.hits = 0
        self.misses = 0

    def keys(self) -> tuple[str, ...]:
        return tuple(self._entries.keys())

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries


# ---------------------------------------------------------------------------
# Low-precision rounding & array digest helpers
# ---------------------------------------------------------------------------


def _array_digest(arr: np.ndarray) -> str:
    """Content-address one ndarray by shape, dtype, and contiguous raw bytes."""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode("ascii"))
    h.update(b":")
    h.update(str(a.shape).encode("ascii"))
    h.update(b":")
    h.update(a.tobytes())
    return h.hexdigest()


def _round_fp16(arr: np.ndarray, out_dtype: str = "float32") -> np.ndarray:
    """Round an array to IEEE-754 binary16 (FP16), returned in ``out_dtype``."""
    a = np.asarray(arr, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        q16 = a.astype(np.float16)
    return q16.astype(np.dtype(out_dtype))


def _round_bf16(arr: np.ndarray, out_dtype: str = "float32") -> np.ndarray:
    """Round an array to IEEE-754 bfloat16 (round-to-nearest-even)."""
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.dtype(np.uint32))
    is_nan = np.isnan(f32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    with np.errstate(over="ignore"):
        rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    out = rounded.view(np.dtype(np.float32)).copy()
    if np.any(is_nan):
        out = np.where(is_nan, f32, out)
    if out_dtype != "float32":
        return out.astype(np.dtype(out_dtype))
    return out


def _round_to_format(
    arr: np.ndarray, fmt: RegionFormat, out_dtype: str | None = None
) -> np.ndarray:
    """Round a floating array to ``fmt`` and return it in ``out_dtype``."""
    target = (
        ("float64" if fmt == "float64" else "float32")
        if out_dtype is None
        else out_dtype
    )
    if fmt == "float64":
        return np.asarray(arr, dtype=np.float64).astype(np.dtype(target), copy=False)
    if fmt == "float32":
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            q32 = np.asarray(arr, dtype=np.float32)
        return q32.astype(np.dtype(target), copy=False)
    if fmt == "float16":
        return _round_fp16(arr, out_dtype=target)
    if fmt == "bfloat16":
        return _round_bf16(arr, out_dtype=target)
    raise ValueError(f"unsupported precision format: {fmt!r}")


def _round_rational_pair(pair: tuple[int, int], fmt: RegionFormat) -> tuple[int, int]:
    """Quantize a TensorIR rational (num, den) coefficient to ``fmt``."""
    val = float(Fraction(*pair))
    q = float(_round_to_format(np.array(val, dtype=np.float64), fmt, "float64"))
    if not math.isfinite(q):
        raise _CandidateFailure(
            f"coefficient {val} overflowed to non-finite in {fmt}", "validation"
        )
    frac = Fraction(q).limit_denominator(1 << 52)
    return (frac.numerator, frac.denominator)


def _normalize_feeds_sequence(
    feeds: Sequence[Mapping[str, np.ndarray]] | Mapping[str, np.ndarray],
    label: str,
) -> tuple[dict[str, np.ndarray], ...]:
    if isinstance(feeds, Mapping):
        samples: Sequence[Mapping[str, np.ndarray]] = (
            typing.cast("Mapping[str, np.ndarray]", feeds),
        )
    elif isinstance(feeds, Sequence):
        samples = feeds
    else:
        raise TypeError(f"{label} must be a mapping or sequence of mappings")
    if not samples:
        raise ValueError(f"{label} must contain at least one sample")
    normalized: list[dict[str, np.ndarray]] = []
    for idx, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            raise TypeError(
                f"{label}[{idx}] must be a mapping of input names to arrays"
            )
        normalized.append({k: np.asarray(v) for k, v in sample.items()})
    return tuple(normalized)


def _sample_digest(sample: Mapping[str, np.ndarray]) -> str:
    return canonical_hash(
        {name: _array_digest(arr) for name, arr in sorted(sample.items())}
    )


def _program_input_nodes(program: Program) -> dict[str, Node]:
    inputs: dict[str, Node] = {}
    for node in program.nodes:
        if node.op == "input":
            inputs.setdefault(str(node.attrs["name"]), node)
    return inputs


def compute_weight_digest(
    program: Program,
    feeds_list: Sequence[Mapping[str, np.ndarray]],
    *,
    weight_inputs: Sequence[str] | None = None,
) -> str:
    """Compute a content digest over program constants and weight/parameter inputs.

    When ``weight_inputs`` is omitted, automatically includes:
    1. Every ``constant`` node embedded in ``program``.
    2. Every ``input`` node with ``role == "parameter"`` or ``not differentiable``.
    3. Any floating input whose array content is identical across all provided
       samples (catching weight matrices passed as ordinary inputs when
       multiple calibration/validation samples are supplied).
    """
    input_nodes = _program_input_nodes(program)
    selected: set[str] = set()
    if weight_inputs is not None:
        for name in weight_inputs:
            if name not in input_nodes:
                raise ValueError(f"unknown weight input {name!r}")
            selected.add(name)
    else:
        for name, node in input_nodes.items():
            if node.spec.role == "parameter" or (
                not node.spec.differentiable
                and node.spec.dtype in ("float32", "float64", "complex64", "complex128")
            ):
                selected.add(name)
        if len(feeds_list) >= 2:
            for name, node in input_nodes.items():
                if node.spec.dtype not in (
                    "float32",
                    "float64",
                    "complex64",
                    "complex128",
                ):
                    continue
                if all(name in sample for sample in feeds_list):
                    digests = {_array_digest(sample[name]) for sample in feeds_list}
                    if len(digests) == 1:
                        selected.add(name)

    constants_payload = [
        {
            "name": program.debug_names[node],
            "dtype": node.spec.dtype,
            "shape": list(node.spec.shape),
            "values": [
                list(pair) if isinstance(pair, tuple) else pair
                for pair in node.attrs["values"]
            ],
        }
        for node in program.live_nodes
        if node.op == "constant"
    ]
    weights_payload: dict[str, list[str]] = {}
    for name in sorted(selected):
        digests = [
            _array_digest(sample[name]) for sample in feeds_list if name in sample
        ]
        # Deduplicate constant-across-samples weights so 2 vs 3 samples with
        # identical weights produce the exact same weight digest.
        unique_digests = list(dict.fromkeys(digests))
        weights_payload[name] = unique_digests if len(unique_digests) == 1 else digests
    return canonical_hash({"constants": constants_payload, "weights": weights_payload})


def _compute_input_regime_signature(
    program: Program,
    samples: Sequence[Mapping[str, np.ndarray]],
    explicit_regime: str | None,
) -> str:
    """Summarize the input shape/dtype/scale/topology regime for cache keying."""
    if explicit_regime is not None:
        _check_nonempty_str(explicit_regime, "input_regime")
        return explicit_regime
    input_nodes = _program_input_nodes(program)
    summary: dict[str, typing.Any] = {}
    for name, node in sorted(input_nodes.items()):
        if node.spec.dtype in ("int64", "bool"):
            ctrl_digests = sorted(
                {_array_digest(sample[name]) for sample in samples if name in sample}
            )
            summary[name] = {
                "shape": list(node.spec.shape),
                "dtype": node.spec.dtype,
                "control_digests": ctrl_digests,
            }
            continue
        max_abs = 0.0
        min_pos = math.inf
        for sample in samples:
            if name not in sample:
                continue
            arr = sample[name]
            if np.issubdtype(arr.dtype, np.floating) and arr.size > 0:
                a = np.abs(np.asarray(arr, dtype=np.float64))
                if np.isfinite(a).all():
                    max_abs = max(max_abs, float(np.max(a)))
                    nz = a[a > 0.0]
                    if nz.size > 0:
                        min_pos = min(min_pos, float(np.min(nz)))
        # Bucket magnitudes by power-of-2 exponent so nearby samples in the
        # same physical regime share a signature while distinct regimes diverge.
        max_bucket = -999 if max_abs == 0.0 else math.floor(math.log2(max_abs))
        min_bucket = (
            -999 if not math.isfinite(min_pos) else math.floor(math.log2(min_pos))
        )
        summary[name] = {
            "shape": list(node.spec.shape),
            "dtype": node.spec.dtype,
            "max_exp2": max_bucket,
            "min_exp2": min_bucket,
        }
    # Also include extra integer/bool topology feeds (e.g., dst_idx/src_idx/atom_sites
    # used by DerivedObservable or per_site normalization) so topology changes
    # invalidate cached qualifications.
    extra_keys = sorted(
        {key for sample in samples for key in sample if key not in input_nodes}
    )
    extra_topology: dict[str, list[str]] = {}
    for key in extra_keys:
        digests = sorted(
            {
                _array_digest(sample[key])
                for sample in samples
                if key in sample
                and (
                    np.issubdtype(sample[key].dtype, np.integer)
                    or np.issubdtype(sample[key].dtype, np.bool_)
                )
            }
        )
        if digests:
            extra_topology[key] = digests
    if extra_topology:
        summary["__extra_topology__"] = extra_topology
    return canonical_hash(summary)


def compute_qualification_cache_key(
    *,
    program: Program,
    weight_digest: str,
    backend: str,
    target: str,
    allowed_tiers: Sequence[RegionPrecisionTier],
    input_regime: str,
    budget: PrecisionErrorBudget,
    region_map: Mapping[str, str] | None = None,
) -> str:
    """Compute the canonical cache key for empirical precision qualification."""
    canonical_tiers = sorted(set(allowed_tiers), key=lambda t: _TIER_PRECISION_RANK[t])
    return canonical_hash(
        {
            "schema": PRECISION_CACHE_SCHEMA,
            "program_logical_hash": program.logical_hash,
            "weight_digest": weight_digest,
            "backend": backend,
            "target": target,
            "allowed_tiers": canonical_tiers,
            "input_regime": input_regime,
            "tolerance_policy": budget.policy_digest,
            "region_map": (None if region_map is None else sorted(region_map.items())),
        }
    )


# ---------------------------------------------------------------------------
# Region partitioning
# ---------------------------------------------------------------------------


def _region_kind_for_op(op: str) -> RegionKind:
    if op in _CONTRACTION_OPS:
        return "contraction"
    if op in _ALL_REDUCTION_OPS:
        return "reduction"
    if op in _LINALG_AND_SPECTRAL_OPS:
        return "linalg"
    if op in _ALL_SENSITIVE_OPS:
        return "sensitive"
    return "ordinary"


def _is_cancellation_add(node: Node) -> bool:
    if node.op != "add":
        return False
    coeffs = [float(Fraction(*c)) for c in node.attrs["coefficients"]]
    return any(c > 0.0 for c in coeffs) and any(c < 0.0 for c in coeffs)


def partition_precision_regions(
    program: Program,
    *,
    region_map: Mapping[str, str] | None = None,
    max_regions: int = 32,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Partition live floating computed nodes of ``program`` into precision regions.

    Partitioning rules (when ``region_map`` is not explicitly provided):
    - Inputs, constants, casts, and non-floating ops are boundary/non-region nodes.
    - Every contraction (``einsum``, ``grouped_einsum``), reduction, sensitive op,
      and linear-algebra/spectral op starts its own region so its accumulation
      and conditioning semantics can be decided independently.
    - Ordinary single-consumer elementwise/view chains are grouped together.
    - Opposite-sign ``add`` nodes (explicit subtractions) whose single-consumer
      ordinary children share a differentiable input are grouped together into
      one cohesive cancellation region so branches like ``a * x - b * x`` are
      protected or demoted cleanly as a unit while disjoint branches (e.g.
      ``E_fast(y)``) stay in separate regions.
    """
    if not isinstance(program, Program):
        raise TypeError("partition_precision_regions requires a TensorIR Program")
    if type(max_regions) is not int or max_regions < 1:
        raise ValueError("max_regions must be a positive integer")

    names = program.debug_names
    live = program.live_nodes
    fp_computed = [
        node
        for node in live
        if node.spec.dtype in ("float32", "float64")
        and node.op not in ("input", "constant", "cast")
    ]
    if not fp_computed:
        return ()

    if region_map is not None:
        fp_by_name = {names[n]: n for n in fp_computed}
        grouped: dict[str, list[str]] = {}
        assigned: set[str] = set()
        for node_name, reg_id in region_map.items():
            if node_name not in fp_by_name:
                raise ValueError(
                    f"region_map references unknown or non-computed floating node {node_name!r}"
                )
            _check_nonempty_str(reg_id, "region_id")
            grouped.setdefault(reg_id, []).append(node_name)
            assigned.add(node_name)
        for idx, node in enumerate(fp_computed):
            n_name = names[node]
            if n_name not in assigned:
                grouped[f"region_unmapped_{idx}"] = [n_name]
        # Preserve topological order of nodes within each region and deterministic region order.
        name_order_index: dict[str, int] = {
            names[n]: i for i, n in enumerate(fp_computed)
        }
        ordered_regions = [
            (reg_id, tuple(sorted(node_list, key=lambda s: name_order_index[s])))
            for reg_id, node_list in grouped.items()
        ]
        ordered_regions.sort(key=lambda item: name_order_index[item[1][0]])
        return tuple(ordered_regions)

    # Track consumers and upstream differentiable inputs for every live node.
    consumers: dict[Node, list[Node]] = {node: [] for node in live}
    for node in live:
        for child in node.inputs:
            if child in consumers:
                consumers[child].append(node)
    output_set = set(program.outputs.values())

    diff_inputs: dict[Node, frozenset[str]] = {}
    for node in live:
        if node.op == "input":
            diff_inputs[node] = (
                frozenset((str(node.attrs["name"]),))
                if node.spec.differentiable
                else frozenset()
            )
        else:
            acc: set[str] = set()
            for child in node.inputs:
                acc.update(diff_inputs.get(child, ()))
            diff_inputs[node] = frozenset(acc)

    node_to_region: dict[Node, int] = {}
    region_nodes: dict[int, list[Node]] = {}
    region_kind: dict[int, RegionKind] = {}
    region_dtype: dict[int, str] = {}
    next_region = 0

    def _new_region(node: Node, kind: RegionKind) -> int:
        nonlocal next_region
        rid = next_region
        next_region += 1
        node_to_region[node] = rid
        region_nodes[rid] = [node]
        region_kind[rid] = kind
        region_dtype[rid] = node.spec.dtype
        return rid

    def _region_feeds_only(rid: int, target: Node) -> bool:
        members = set(region_nodes[rid])
        for member in members:
            if member in output_set:
                return False
            for cons in consumers[member]:
                if cons not in members and cons is not target:
                    return False
        return True

    for node in fp_computed:
        kind = _region_kind_for_op(node.op)
        if kind != "ordinary":
            _new_region(node, kind)
            continue

        upstream_rids: list[int] = []
        for child in node.inputs:
            if child in node_to_region:
                rid = node_to_region[child]
                if rid not in upstream_rids:
                    upstream_rids.append(rid)

        if (
            len(upstream_rids) == 1
            and region_kind[upstream_rids[0]] == "ordinary"
            and region_dtype[upstream_rids[0]] == node.spec.dtype
            and _region_feeds_only(upstream_rids[0], node)
        ):
            rid = upstream_rids[0]
            node_to_region[node] = rid
            region_nodes[rid].append(node)
            continue

        # Merge single-consumer ordinary siblings into a cancellation subtraction
        # when they share a differentiable input (e.g. a * x - b * x) so the
        # cancellation pair is decided coherently while disjoint branches stay separate.
        if (
            len(upstream_rids) >= 2
            and _is_cancellation_add(node)
            and all(
                region_kind[rid] == "ordinary"
                and region_dtype[rid] == node.spec.dtype
                and _region_feeds_only(rid, node)
                for rid in upstream_rids
            )
        ):
            branch_diff_sets = [
                frozenset().union(*(diff_inputs[m] for m in region_nodes[rid]))
                for rid in upstream_rids
            ]
            shared_diff = set(branch_diff_sets[0])
            for s in branch_diff_sets[1:]:
                shared_diff &= s
            if shared_diff:
                merged_rid = upstream_rids[0]
                for other_rid in upstream_rids[1:]:
                    for member in region_nodes.pop(other_rid):
                        node_to_region[member] = merged_rid
                        region_nodes[merged_rid].append(member)
                    region_kind.pop(other_rid)
                    region_dtype.pop(other_rid)
                node_to_region[node] = merged_rid
                region_nodes[merged_rid].append(node)
                continue

        _new_region(node, "ordinary")

    # Coalesce smallest ordinary regions if an unusually large graph exceeds max_regions.
    order_index = {n: i for i, n in enumerate(fp_computed)}
    while len(region_nodes) > max_regions:
        ordinary_rids = sorted(
            (rid for rid, k in region_kind.items() if k == "ordinary"),
            key=lambda rid: (len(region_nodes[rid]), order_index[region_nodes[rid][0]]),
        )
        if len(ordinary_rids) < 2:
            break
        # Merge two ordinary regions sharing the same dtype.
        merged = False
        for i, rid_a in enumerate(ordinary_rids):
            for rid_b in ordinary_rids[i + 1 :]:
                if region_dtype[rid_a] == region_dtype[rid_b]:
                    region_nodes[rid_a].extend(region_nodes.pop(rid_b))
                    region_kind.pop(rid_b)
                    region_dtype.pop(rid_b)
                    merged = True
                    break
            if merged:
                break
        if not merged:
            break

    ordered = sorted(
        region_nodes.items(),
        key=lambda item: min(order_index[n] for n in item[1]),
    )
    result: list[tuple[str, tuple[str, ...]]] = []
    for idx, (rid, nodes_in_reg) in enumerate(ordered):
        sorted_nodes = sorted(nodes_in_reg, key=lambda n: order_index[n])
        kind_tag = region_kind[rid]
        result.append(
            (f"region_{idx}_{kind_tag}", tuple(names[n] for n in sorted_nodes))
        )
    return tuple(result)


# ---------------------------------------------------------------------------
# High-precision FP64 reference construction & evaluation
# ---------------------------------------------------------------------------


def _promote_program_to_fp64(program: Program) -> tuple[Program, dict[Node, Node]]:
    """Build an exact FP64 mathematical reference TensorIR Program and node map.

    Promotes ``float32`` inputs, constants, and computed ops to ``float64`` and
    removes float32/float64 casts so the reference evaluates the mathematical
    expression in full FP64 without intermediate narrowing. Returns both the
    promoted ``Program`` and the exact ``orig_node -> ref_node`` mapping.
    """
    mapping: dict[Node, Node] = {}
    for node in program.nodes:
        if node.op == "cast":
            src = mapping[node.inputs[0]]
            target_dt = node.attrs["dtype"]
            if target_dt in ("float32", "float64") and src.spec.dtype in (
                "float32",
                "float64",
            ):
                mapping[node] = src
            else:
                promoted_dt = "float64" if target_dt == "float32" else target_dt
                new_spec = replace(node.spec, dtype=promoted_dt)
                mapping[node] = Node(
                    "cast", (src,), new_spec, (("dtype", promoted_dt),)
                )
            continue

        new_dtype = (
            "float64"
            if node.spec.dtype == "float32"
            else ("complex128" if node.spec.dtype == "complex64" else node.spec.dtype)
        )
        new_spec = replace(node.spec, dtype=new_dtype)
        new_inputs = tuple(mapping[child] for child in node.inputs)
        mapping[node] = Node(node.op, new_inputs, new_spec, node.attributes)

    outputs = {name: mapping[node] for name, node in program.outputs.items()}
    definitions = tuple(mapping[node] for node in program.definitions)
    return Program(outputs, definitions), mapping


def _promote_feeds_to_fp64(
    ref_program: Program, feed: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    input_nodes = _program_input_nodes(ref_program)
    promoted: dict[str, np.ndarray] = {}
    for name, arr in feed.items():
        if name in input_nodes:
            target_dt = input_nodes[name].spec.dtype
            promoted[name] = np.asarray(arr, dtype=np.dtype(target_dt))
        else:
            promoted[name] = np.asarray(arr)
    return promoted


def _has_where_op(program: Program) -> bool:
    return any(node.op == "where" for node in program.live_nodes)


def _evaluate_program_endpoints_native(
    program: Program,
    feed: Mapping[str, np.ndarray],
    budget: PrecisionErrorBudget,
    *,
    return_intermediates: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Evaluate primal outputs, JVP/VJP derivatives, and derived observables natively."""
    exec_res = execute(program, feed, debug=return_intermediates)
    observables: dict[str, np.ndarray] = {
        name: np.asarray(val, dtype=np.float64)
        if np.issubdtype(np.asarray(val).dtype, np.floating)
        else np.asarray(val)
        for name, val in exec_res.outputs.items()
    }
    allow_where = _has_where_op(program)
    input_nodes = _program_input_nodes(program)

    for ep in budget.derivatives:
        if ep.kind == "vjp":
            out_spec = program.outputs[ep.output_name].spec
            cot = (
                np.ones(out_spec.shape, dtype=np.dtype(out_spec.dtype))
                if ep.cotangent is None
                else np.asarray(ep.cotangent, dtype=np.dtype(out_spec.dtype))
            )
            res = vjp(
                program,
                feed,
                {ep.output_name: cot},
                inputs=(ep.input_name,),
                allow_comparison_where=allow_where,
            )
            observables[ep.name] = ep.scale * np.asarray(
                res.input_cotangents[ep.input_name], dtype=np.float64
            )
        else:
            in_spec = input_nodes[ep.input_name].spec
            tan = (
                np.ones(in_spec.shape, dtype=np.dtype(in_spec.dtype))
                if ep.tangent is None
                else np.asarray(ep.tangent, dtype=np.dtype(in_spec.dtype))
            )
            res = jvp(
                program,
                feed,
                {ep.input_name: tan},
                outputs=(ep.output_name,),
                allow_comparison_where=allow_where,
            )
            observables[ep.name] = ep.scale * np.asarray(
                res.output_tangents[ep.output_name], dtype=np.float64
            )

    for derived in budget.derived_observables:
        val = np.asarray(derived.fn(observables, feed), dtype=np.float64)
        observables[derived.name] = val

    return observables, exec_res.intermediates


# ---------------------------------------------------------------------------
# Per-region simulated evaluation (primal + VJP + JVP) for sub-FP32 tiers
# ---------------------------------------------------------------------------


class _RetypedSpecHolder:
    """Lightweight proxy exposing only ``.spec`` for autodiff/interpreter rules."""

    __slots__ = ("spec",)

    def __init__(self, spec: TensorSpec) -> None:
        self.spec = spec


class _ProxyNode:
    """Lightweight node view with retyped floating dtype and quantized coeffs."""

    __slots__ = ("attributes", "attrs", "inputs", "op", "spec")

    def __init__(
        self,
        node: Node,
        target_dtype: str,
        *,
        operand_fmt: RegionFormat,
    ) -> None:
        self.op = node.op
        self.spec = replace(node.spec, dtype=target_dtype)
        self.inputs = tuple(
            _RetypedSpecHolder(
                replace(child.spec, dtype=target_dtype)
                if child.spec.dtype in ("float32", "float64")
                else child.spec
            )
            for child in node.inputs
        )
        attrs = dict(node.attrs)
        if operand_fmt in ("float16", "bfloat16"):
            if node.op == "add" and "coefficients" in attrs:
                attrs["coefficients"] = tuple(
                    _round_rational_pair(pair, operand_fmt)
                    for pair in attrs["coefficients"]
                )
            elif node.op in ("einsum", "grouped_einsum") and "coefficient" in attrs:
                attrs["coefficient"] = _round_rational_pair(
                    attrs["coefficient"], operand_fmt
                )
            elif node.op == "power" and "exponent" in attrs:
                attrs["exponent"] = _round_rational_pair(attrs["exponent"], operand_fmt)
        self.attrs = attrs
        self.attributes = tuple(attrs.items())


def _is_floating_array(arr: np.ndarray) -> bool:
    return bool(np.issubdtype(arr.dtype, np.floating))


def _evaluate_program_endpoints_simulated(
    program: Program,
    feed: Mapping[str, np.ndarray],
    node_tiers: Mapping[Node, RegionPrecisionTier],
    budget: PrecisionErrorBudget,
) -> dict[str, np.ndarray]:
    """Execute primal + VJP + JVP + derived observables under per-node tiers.

    For nodes assigned ``fp16_accum32`` or ``bf16_accum32``, every floating
    operand and rational coefficient is explicitly rounded to IEEE FP16 / BF16
    at the region op boundary, while reductions and contractions accumulate in
    FP32. Both forward evaluation and VJP/JVP differentiation apply the exact
    same operand/coefficient quantization so derivative sensitivity to operand
    rounding (such as ``(1 + 2**-12)*x - 1*x`` at ``x = 0``) is captured
    faithfully.
    """
    live = program.live_nodes
    names = program.debug_names
    values: dict[Node, np.ndarray] = {}
    proxy_cache: dict[Node, _ProxyNode] = {}

    def _node_tier(node: Node) -> RegionPrecisionTier:
        if node in node_tiers:
            return node_tiers[node]
        return "fp64" if node.spec.dtype == "float64" else "fp32"

    with np.errstate(divide="raise", invalid="raise", over="raise"):
        for node in live:
            if node.op in ("input", "constant"):
                try:
                    val = np.asarray(_evaluate(node, [], feed, None))
                except (FloatingPointError, OverflowError, ValueError) as exc:
                    raise _CandidateFailure(
                        f"evaluation error at {names[node]} ({node.op}): {exc}",
                        "validation",
                    ) from exc
                if _is_floating_array(val) and not np.isfinite(val).all():
                    raise _CandidateFailure(
                        f"non-finite tensor at {names[node]} ({node.op})", "validation"
                    )
                values[node] = val
                continue

            if node.op == "cast":
                try:
                    val = values[node.inputs[0]].astype(node.spec.dtype, copy=True)
                except (FloatingPointError, OverflowError, ValueError) as exc:
                    raise _CandidateFailure(
                        f"cast error at {names[node]}: {exc}", "validation"
                    ) from exc
                if _is_floating_array(val) and not np.isfinite(val).all():
                    raise _CandidateFailure(
                        f"non-finite cast at {names[node]}", "validation"
                    )
                values[node] = val
                continue

            if node.spec.dtype not in ("float32", "float64"):
                op_vals = [values[child] for child in node.inputs]
                try:
                    val = np.asarray(_evaluate(node, op_vals, feed, None))
                except (FloatingPointError, OverflowError, ValueError) as exc:
                    raise _CandidateFailure(
                        f"evaluation error at {names[node]} ({node.op}): {exc}",
                        "validation",
                    ) from exc
                values[node] = val
                continue

            tier = _node_tier(node)
            op_fmt, comp_fmt, accum_dtype, storage_dtype = _TIER_SPECS[tier]

            # Round floating operands to operand_dtype inside the compute dtype.
            compute_container = (
                "float32"
                if (comp_fmt == "float32" and accum_dtype == "float64")
                else accum_dtype
            )
            rounded_ops: list[np.ndarray] = []
            for child in node.inputs:
                arr = values[child]
                if child.spec.dtype in ("float32", "float64"):
                    q = _round_to_format(arr, op_fmt, out_dtype=compute_container)
                    if not np.isfinite(q).all():
                        raise _CandidateFailure(
                            f"non-finite or overflow rounding operand into {names[node]} "
                            f"({node.op}) for {op_fmt}",
                            "validation",
                        )
                    rounded_ops.append(q)
                else:
                    rounded_ops.append(arr)

            proxy = _ProxyNode(node, compute_container, operand_fmt=op_fmt)
            proxy_cache[node] = proxy

            try:
                raw = np.asarray(
                    _evaluate(
                        typing.cast("Node", proxy),
                        rounded_ops,
                        feed,
                        accum_dtype,
                    )
                )
            except (FloatingPointError, OverflowError, ValueError) as exc:
                raise _CandidateFailure(
                    f"non-finite or arithmetic error at {names[node]} ({node.op}) in {tier}: {exc}",
                    "validation",
                ) from exc

            if not np.isfinite(raw).all():
                raise _CandidateFailure(
                    f"non-finite output at {names[node]} ({node.op}) in {tier}",
                    "validation",
                )

            # Non-accumulating elementwise ops in fp16/bf16 emit quantized outputs;
            # reductions and contractions preserve FP32 accumulation precision.
            if (
                comp_fmt in ("float16", "bfloat16")
                and node.op not in _ALL_REDUCTION_OPS
            ):
                val = _round_to_format(raw, comp_fmt, out_dtype=storage_dtype)
            else:
                val = raw.astype(np.dtype(storage_dtype), copy=False)

            if not np.isfinite(val).all():
                raise _CandidateFailure(
                    f"non-finite stored value at {names[node]} ({node.op}) in {tier}",
                    "validation",
                )
            values[node] = val

    observables: dict[str, np.ndarray] = {}
    for out_name, out_node in program.outputs.items():
        arr = values[out_node]
        if out_node.spec.dtype in ("float32", "float64"):
            cast_out = arr.astype(np.dtype(out_node.spec.dtype), copy=False)
            if not np.isfinite(cast_out).all():
                raise _CandidateFailure(f"non-finite output {out_name!r}", "validation")
            observables[out_name] = np.asarray(cast_out, dtype=np.float64)
        else:
            observables[out_name] = np.asarray(arr)

    input_nodes = _program_input_nodes(program)

    # Evaluate requested VJP and JVP endpoints with matching per-node quantization.
    for ep in budget.derivatives:
        if ep.kind == "vjp":
            grad = _simulate_vjp(
                program,
                values,
                proxy_cache,
                node_tiers,
                output_name=ep.output_name,
                input_name=ep.input_name,
                cotangent=ep.cotangent,
            )
            observables[ep.name] = ep.scale * grad.astype(np.float64)
        else:
            tan_out = _simulate_jvp(
                program,
                values,
                proxy_cache,
                node_tiers,
                output_name=ep.output_name,
                input_name=ep.input_name,
                tangent=ep.tangent,
                input_node=input_nodes[ep.input_name],
            )
            observables[ep.name] = ep.scale * tan_out.astype(np.float64)

    for derived in budget.derived_observables:
        try:
            val = np.asarray(derived.fn(observables, feed), dtype=np.float64)
        except Exception as exc:
            raise _CandidateFailure(
                f"derived observable {derived.name!r} failed: {exc}", "validation"
            ) from exc
        if not np.isfinite(val).all():
            raise _CandidateFailure(
                f"derived observable {derived.name!r} produced non-finite values",
                "validation",
            )
        observables[derived.name] = val

    return observables


def _simulate_vjp(
    program: Program,
    values: Mapping[Node, np.ndarray],
    proxy_cache: Mapping[Node, _ProxyNode],
    node_tiers: Mapping[Node, RegionPrecisionTier],
    *,
    output_name: str,
    input_name: str,
    cotangent: np.ndarray | None,
) -> np.ndarray:
    """Reverse-mode AD under per-node precision tiers."""
    live = program.live_nodes
    relevant: set[Node] = set()
    for node in live:
        if node.spec.dtype not in ("float32", "float64"):
            continue
        if (node.op == "input" and node.attrs["name"] == input_name) or any(
            child in relevant for child in node.inputs
        ):
            relevant.add(node)

    out_node = program.outputs[output_name]
    bars: dict[Node, np.ndarray] = {
        node: np.zeros(
            node.spec.shape,
            dtype=np.dtype(
                _TIER_SPECS[node_tiers[node]][3]
                if node in node_tiers
                else node.spec.dtype
            ),
        )
        for node in live
        if node.spec.dtype in ("float32", "float64")
    }
    if out_node not in bars:
        raise _CandidateFailure(
            f"unsupported non-real dtype {out_node.spec.dtype!r} for VJP output {output_name!r}",
            "validation",
        )
    seed = (
        np.ones(out_node.spec.shape, dtype=np.dtype(out_node.spec.dtype))
        if cotangent is None
        else np.asarray(cotangent, dtype=np.dtype(out_node.spec.dtype))
    )
    bars[out_node] = bars[out_node] + seed.astype(bars[out_node].dtype)

    with np.errstate(divide="raise", invalid="raise", over="raise"):
        for node in reversed(live):
            if node.op in ("input", "constant") or node not in relevant:
                continue
            if node not in bars:
                continue
            bar = bars[node]
            if not np.any(bar):
                continue
            if node.op == "cast":
                child = node.inputs[0]
                if child in relevant and child in bars:
                    contrib = bar.astype(bars[child].dtype, copy=False)
                    bars[child] = bars[child] + contrib
                continue

            tier = node_tiers.get(
                node, "fp64" if node.spec.dtype == "float64" else "fp32"
            )
            op_fmt, comp_fmt, accum_dtype, _ = _TIER_SPECS[tier]
            compute_container = (
                "float32"
                if (comp_fmt == "float32" and accum_dtype == "float64")
                else accum_dtype
            )
            rounded_ops = [
                _round_to_format(values[child], op_fmt, out_dtype=compute_container)
                if child.spec.dtype in ("float32", "float64")
                else values[child]
                for child in node.inputs
            ]
            rounded_bar = _round_to_format(bar, op_fmt, out_dtype=compute_container)
            if not np.isfinite(rounded_bar).all() or any(
                _is_floating_array(a) and not np.isfinite(a).all() for a in rounded_ops
            ):
                raise _CandidateFailure(
                    f"non-finite VJP operand at {node.op} in {tier}", "validation"
                )
            proxy = proxy_cache.get(node) or _ProxyNode(
                node, compute_container, operand_fmt=op_fmt
            )
            try:
                if node.op == "where":
                    zero = np.dtype(compute_container).type(0)
                    contributions: list[typing.Any] = [
                        None,
                        np.where(rounded_ops[0], rounded_bar, zero),
                        np.where(rounded_ops[0], zero, rounded_bar),
                    ]
                else:
                    contributions = list(
                        _vjp_node(
                            typing.cast("Node", proxy),
                            rounded_ops,
                            rounded_bar,
                            tuple(child in relevant for child in node.inputs),
                        )
                    )
            except (FloatingPointError, OverflowError, ValueError) as exc:
                raise _CandidateFailure(
                    f"non-finite VJP arithmetic at {node.op} in {tier}: {exc}",
                    "validation",
                ) from exc

            for child, contrib in zip(node.inputs, contributions, strict=True):
                if child not in relevant or child not in bars or contrib is None:
                    continue
                c_arr = np.asarray(contrib)
                if not np.isfinite(c_arr).all():
                    raise _CandidateFailure(
                        f"non-finite VJP contribution at {node.op} in {tier}",
                        "validation",
                    )
                if (
                    comp_fmt in ("float16", "bfloat16")
                    and node.op not in _ALL_REDUCTION_OPS
                ):
                    c_arr = _round_to_format(
                        c_arr, comp_fmt, out_dtype=str(bars[child].dtype)
                    )
                    if not np.isfinite(c_arr).all():
                        raise _CandidateFailure(
                            f"non-finite rounded VJP contribution at {node.op} in {tier}",
                            "validation",
                        )
                else:
                    c_arr = c_arr.astype(bars[child].dtype, copy=False)
                bars[child] = bars[child] + c_arr

    matching_inputs = [
        node for node in live if node.op == "input" and node.attrs["name"] == input_name
    ]
    if not matching_inputs:
        in_spec = _program_input_nodes(program)[input_name].spec
        return np.zeros(in_spec.shape, dtype=np.float64)
    total = np.zeros(matching_inputs[0].spec.shape, dtype=np.float64)
    for node in matching_inputs:
        total = total + bars[node].astype(np.float64)
    if not np.isfinite(total).all():
        raise _CandidateFailure(
            f"non-finite VJP result for input {input_name!r}", "validation"
        )
    return total


def _simulate_jvp(
    program: Program,
    values: Mapping[Node, np.ndarray],
    proxy_cache: Mapping[Node, _ProxyNode],
    node_tiers: Mapping[Node, RegionPrecisionTier],
    *,
    output_name: str,
    input_name: str,
    tangent: np.ndarray | None,
    input_node: Node,
) -> np.ndarray:
    """Forward-mode AD under per-node precision tiers."""
    live = program.live_nodes
    tangents: dict[Node, np.ndarray] = {}
    seed = (
        np.ones(input_node.spec.shape, dtype=np.dtype(input_node.spec.dtype))
        if tangent is None
        else np.asarray(tangent, dtype=np.dtype(input_node.spec.dtype))
    )

    with np.errstate(divide="raise", invalid="raise", over="raise"):
        for node in live:
            if node.spec.dtype not in ("float32", "float64"):
                continue
            if node.op == "input":
                if node.attrs["name"] == input_name:
                    tangents[node] = seed.astype(np.dtype(node.spec.dtype), copy=True)
                else:
                    tangents[node] = np.zeros(
                        node.spec.shape, dtype=np.dtype(node.spec.dtype)
                    )
                continue
            if node.op in ("constant", "stop_gradient", "floor", "round"):
                tangents[node] = np.zeros(
                    node.spec.shape, dtype=np.dtype(node.spec.dtype)
                )
                continue
            if node.op == "cast":
                tangents[node] = tangents[node.inputs[0]].astype(
                    np.dtype(node.spec.dtype), copy=True
                )
                continue

            tier = node_tiers.get(
                node, "fp64" if node.spec.dtype == "float64" else "fp32"
            )
            op_fmt, comp_fmt, accum_dtype, storage_dtype = _TIER_SPECS[tier]
            compute_container = (
                "float32"
                if (comp_fmt == "float32" and accum_dtype == "float64")
                else accum_dtype
            )
            rounded_ops = [
                _round_to_format(values[child], op_fmt, out_dtype=compute_container)
                if child.spec.dtype in ("float32", "float64")
                else values[child]
                for child in node.inputs
            ]
            rounded_tans = [
                _round_to_format(tangents[child], op_fmt, out_dtype=compute_container)
                for child in node.inputs
                if child.spec.dtype in ("float32", "float64")
            ]
            proxy = proxy_cache.get(node) or _ProxyNode(
                node, compute_container, operand_fmt=op_fmt
            )
            try:
                if node.op == "where":
                    raw = np.where(rounded_ops[0], *rounded_tans)
                else:
                    raw = np.asarray(
                        _jvp_node(typing.cast("Node", proxy), rounded_ops, rounded_tans)
                    )
            except (FloatingPointError, OverflowError, ValueError) as exc:
                raise _CandidateFailure(
                    f"non-finite JVP arithmetic at {node.op} in {tier}: {exc}",
                    "validation",
                ) from exc
            if not np.isfinite(raw).all():
                raise _CandidateFailure(
                    f"non-finite JVP output at {node.op} in {tier}", "validation"
                )
            if (
                comp_fmt in ("float16", "bfloat16")
                and node.op not in _ALL_REDUCTION_OPS
            ):
                tan_val = _round_to_format(raw, comp_fmt, out_dtype=storage_dtype)
                if not np.isfinite(tan_val).all():
                    raise _CandidateFailure(
                        f"non-finite rounded JVP output at {node.op} in {tier}",
                        "validation",
                    )
            else:
                tan_val = raw.astype(np.dtype(storage_dtype), copy=False)
            tangents[node] = tan_val

    out_node = program.outputs[output_name]
    result = tangents[out_node].astype(np.float64)
    if not np.isfinite(result).all():
        raise _CandidateFailure(
            f"non-finite JVP result for output {output_name!r}", "validation"
        )
    return result


# ---------------------------------------------------------------------------
# Observable error computation
# ---------------------------------------------------------------------------


def _safe_l2_norm(arr: np.ndarray) -> float:
    """Compute overflow/underflow-safe Euclidean norm of a float64 array."""
    flat = arr.ravel()
    if flat.size == 0:
        return 0.0
    scale = float(np.max(np.abs(flat)))
    if scale == 0.0 or not math.isfinite(scale):
        return scale
    scaled = flat / scale
    return scale * float(np.linalg.norm(scaled))


def _evaluate_observable_error(
    cand: np.ndarray,
    ref: np.ndarray,
    tol: ObservableTolerance,
    feed: Mapping[str, np.ndarray],
) -> tuple[bool, float, float, float]:
    """Compute ``(passed, reported_error, abs_error, threshold)`` for one sample."""
    c64 = np.asarray(cand, dtype=np.float64)
    r64 = np.asarray(ref, dtype=np.float64)
    if c64.shape != r64.shape:
        return False, math.inf, math.inf, tol.atol
    if not (np.isfinite(c64).all() and np.isfinite(r64).all()):
        return False, math.inf, math.inf, tol.atol

    diff = c64 - r64
    if tol.normalization == "total":
        divisor = 1.0
    elif tol.normalization == "per_element":
        divisor = float(max(diff.size, 1))
    else:  # "per_site"
        if tol.site_count is not None:
            divisor = float(tol.site_count)
        elif tol.site_count_input is not None:
            if tol.site_count_input not in feed:
                raise ValueError(
                    f"ObservableTolerance {tol.name!r} specifies "
                    f"site_count_input={tol.site_count_input!r}, which is missing from feeds"
                )
            arr = np.asarray(feed[tol.site_count_input])
            if arr.ndim < 1 or int(arr.shape[0]) < 1:
                raise ValueError(
                    f"ObservableTolerance {tol.name!r} site_count_input="
                    f"{tol.site_count_input!r} must have leading extent >= 1, "
                    f"got shape {arr.shape}"
                )
            divisor = float(int(arr.shape[0]))
        else:
            if diff.ndim < 1 or int(diff.shape[0]) < 1:
                raise ValueError(
                    f"ObservableTolerance {tol.name!r} with normalization='per_site' "
                    f"requires site_count, site_count_input, or non-empty >=1D observable"
                )
            divisor = float(int(diff.shape[0]))

    if tol.norm in ("max", "rel_max"):
        raw_err = float(np.max(np.abs(diff))) if diff.size else 0.0
        raw_ref = float(np.max(np.abs(r64))) if r64.size else 0.0
    elif tol.norm == "rmse":
        raw_err = _safe_l2_norm(diff) / math.sqrt(diff.size) if diff.size else 0.0
        raw_ref = _safe_l2_norm(r64) / math.sqrt(r64.size) if r64.size else 0.0
    else:  # "l2", "rel_l2"
        raw_err = _safe_l2_norm(diff)
        raw_ref = _safe_l2_norm(r64)

    norm_err = raw_err / divisor
    ref_scale = (
        tol.reference_scale if tol.reference_scale is not None else (raw_ref / divisor)
    )
    abs_threshold = tol.atol + tol.rtol * ref_scale
    passed = math.isfinite(norm_err) and norm_err <= abs_threshold

    if tol.norm in ("rel_max", "rel_l2"):
        if ref_scale > 0.0:
            reported = norm_err / ref_scale
            reported_threshold = tol.rtol + (tol.atol / ref_scale)
        elif norm_err == 0.0:
            reported = 0.0
            reported_threshold = 1.0 if tol.atol > 0.0 else tol.rtol
        elif tol.atol > 0.0:
            # Finite normalized ratio against atol when reference scale is zero.
            reported = norm_err / tol.atol
            reported_threshold = 1.0
        else:
            reported = math.inf
            reported_threshold = tol.rtol
        return passed, reported, norm_err, reported_threshold

    return passed, norm_err, norm_err, abs_threshold


# ---------------------------------------------------------------------------
# Lowering & backend capability checks
# ---------------------------------------------------------------------------


def _resolve_backend_and_target(
    backend: str,
    target: str | CudaTargetInfo | None,
) -> tuple[str, str, CudaTargetInfo | None]:
    if backend not in _VALID_BACKENDS:
        raise ValueError(
            f"unsupported backend {backend!r}; expected one of {sorted(_VALID_BACKENDS)}"
        )
    if backend in ("cuda", "cuda_dynamic"):
        if isinstance(target, CudaTargetInfo):
            return backend, target.architecture, target
        arch = normalize_cuda_architecture("sm_80" if target is None else target)
        return backend, arch, cuda_target_info(arch)
    if isinstance(target, CudaTargetInfo):
        return backend, target.architecture, target
    return backend, ("generic" if target is None else str(target)), None


def _backend_supports_tier(
    tier: RegionPrecisionTier,
    *,
    backend: str,
    cuda_info: CudaTargetInfo | None,
) -> tuple[bool, str]:
    if backend == "webgpu" and tier in ("fp16_accum32", "bf16_accum32"):
        return (
            False,
            f"baseline WebGPU 1.0 WGSL does not support {tier} without optional extensions",
        )
    if (
        backend in ("cuda", "cuda_dynamic")
        and tier == "bf16_accum32"
        and cuda_info is not None
        and cuda_info.compute_capability_major < 8
    ):
        return (
            False,
            (
                f"CUDA target {cuda_info.architecture} (sm_{cuda_info.compute_capability_major}x) "
                f"does not support BF16 Tensor Cores"
            ),
        )
    return True, ""


def _lower_candidate_program(
    program: Program,
    region_node_names: Mapping[str, tuple[str, ...]],
    region_tiers: Mapping[str, RegionPrecisionTier],
    *,
    qualification_label: str,
) -> tuple[Program, PrecisionSchedule]:
    """Lower per-region precision tiers into a real TensorIR Program with casts."""
    names = program.debug_names
    live_by_name = {names[node]: node for node in program.live_nodes}
    directives: dict[str, PrecisionDirective] = {}

    for region_id, node_names in region_node_names.items():
        tier = region_tiers[region_id]
        _, _, accum_dtype, storage_dtype = _TIER_SPECS[tier]
        for node_name in node_names:
            node = live_by_name[node_name]
            if node.spec.dtype not in ("float32", "float64"):
                continue
            if storage_dtype == "float64" and accum_dtype == "float64":
                if node.spec.dtype != "float64":
                    directives[node_name] = PrecisionDirective(
                        "float64", "float64", "float64"
                    )
                continue
            # Mixed accumulation (FP32 compute + FP64 accum) is valid only on
            # MIXED_ACCUMULATION_OPS (reduce, einsum); fail closed otherwise.
            if accum_dtype == "float64" and storage_dtype == "float32":
                if node.op not in MIXED_ACCUMULATION_OPS:
                    raise _CandidateFailure(
                        f"unsupported mixed accumulation cast on op {node.op!r} ({node_name})",
                        "lowering",
                    )
                directives[node_name] = PrecisionDirective(
                    "float32",
                    "float32",
                    "float64",
                    qualification=qualification_label,
                )
            else:
                directives[node_name] = PrecisionDirective(
                    "float32",
                    "float32",
                    "float32",
                    qualification=qualification_label,
                )

    sub_fp32_regions = {
        region_id: {
            "tier": region_tiers[region_id],
            "nodes": list(node_names),
            "operand_dtype": _TIER_SPECS[region_tiers[region_id]][0],
            "compute_dtype": _TIER_SPECS[region_tiers[region_id]][1],
            "accumulation_dtype": _TIER_SPECS[region_tiers[region_id]][2],
            "storage_dtype": _TIER_SPECS[region_tiers[region_id]][3],
        }
        for region_id, node_names in sorted(region_node_names.items())
        if region_tiers[region_id] in ("fp16_accum32", "bf16_accum32")
    }

    if not directives:
        lowered = program
    else:
        try:
            lowered = lower_precision(program, directives, strict_audit_dtype="float64")
        except (TypeError, ValueError) as exc:
            raise _CandidateFailure(f"unsupported_cast: {exc}", "lowering") from exc

    if sub_fp32_regions:
        provenance = {
            **lowered.provenance,
            "precision_search_region_tiers": sub_fp32_regions,
        }
        lowered = Program(lowered.outputs, lowered.definitions, provenance=provenance)

    try:
        schedule = describe_precision(lowered, strict_audit_dtype="float64")
    except (TypeError, ValueError) as exc:
        raise _CandidateFailure(f"unsupported_cast: {exc}", "lowering") from exc
    return lowered, schedule


# ---------------------------------------------------------------------------
# Calibration-stage range, cancellation, and sampled VJP/JVP sensitivity
# ---------------------------------------------------------------------------


def _analyze_regions_on_calibration(
    program: Program,
    ref_program: Program,
    orig_to_ref_map: Mapping[Node, Node],
    region_specs: tuple[tuple[str, tuple[str, ...]], ...],
    calibration_samples: tuple[dict[str, np.ndarray], ...],
    budget: PrecisionErrorBudget,
) -> tuple[PrecisionRegion, ...]:
    """Screen range, cancellation, and sampled VJP/JVP sensitivities on calibration feeds."""
    names = program.debug_names
    ref_names = ref_program.debug_names
    live_by_name = {names[n]: n for n in program.live_nodes}

    orig_nodes = list(program.live_nodes)
    ref_live = list(ref_program.live_nodes)
    ref_map_by_orig_name: dict[str, Node] = {
        names[orig_n]: orig_to_ref_map[orig_n]
        for orig_n in orig_nodes
        if orig_n in orig_to_ref_map
    }

    # Collect FP64 calibration intermediates and VJP adjoint norms.
    max_abs_by_node: dict[str, float] = {n: 0.0 for n in live_by_name}
    min_nz_by_node: dict[str, float] = {n: math.inf for n in live_by_name}
    cancel_by_node: dict[str, float] = {n: 1.0 for n in live_by_name}
    adj_by_node: dict[str, float] = {n: 0.0 for n in live_by_name}
    nonfinite_by_node: set[str] = set()

    # Determine which outputs have tolerances or derivative endpoints.
    tracked_outputs = list(
        dict.fromkeys(
            [t.name for t in budget.tolerances if t.name in ref_program.outputs]
            + [
                d.output_name
                for d in budget.derivatives
                if d.output_name in ref_program.outputs
            ]
            + [
                name
                for name, nd in ref_program.outputs.items()
                if nd.spec.dtype in ("float32", "float64")
            ][:1]
        )
    )

    for sample in calibration_samples:
        ref_feed = _promote_feeds_to_fp64(ref_program, sample)
        exec_res = execute(ref_program, ref_feed, debug=True)
        inter = exec_res.intermediates

        for orig_n in orig_nodes:
            n_name = names[orig_n]
            ref_n = ref_map_by_orig_name.get(n_name)
            if ref_n is None:
                continue
            arr = inter.get(ref_names[ref_n])
            if arr is None or not _is_floating_array(arr):
                continue
            a64 = np.asarray(arr, dtype=np.float64)
            if not np.isfinite(a64).all():
                nonfinite_by_node.add(n_name)
                continue
            if a64.size:
                abs_a = np.abs(a64)
                max_abs_by_node[n_name] = max(
                    max_abs_by_node[n_name], float(np.max(abs_a))
                )
                nz = abs_a[abs_a > 0.0]
                if nz.size:
                    min_nz_by_node[n_name] = min(
                        min_nz_by_node[n_name], float(np.min(nz))
                    )

            # Inspect operands as well for range and cancellation screening.
            op_arrs: list[np.ndarray] = []
            for child in ref_n.inputs:
                c_arr = inter.get(ref_names[child])
                if c_arr is not None and _is_floating_array(c_arr):
                    c64 = np.asarray(c_arr, dtype=np.float64)
                    if not np.isfinite(c64).all():
                        nonfinite_by_node.add(n_name)
                    elif c64.size:
                        abs_c = np.abs(c64)
                        max_abs_by_node[n_name] = max(
                            max_abs_by_node[n_name], float(np.max(abs_c))
                        )
                        nz_c = abs_c[abs_c > 0.0]
                        if nz_c.size:
                            min_nz_by_node[n_name] = min(
                                min_nz_by_node[n_name], float(np.min(nz_c))
                            )
                    op_arrs.append(c64)

            if orig_n.op == "reduce" and op_arrs:
                abs_sum = np.sum(np.abs(op_arrs[0]), axis=orig_n.attrs["axes"])
                denom = np.maximum(np.abs(a64), 1e-30)
                ratio = float(np.max(abs_sum / denom)) if a64.size else 1.0
                cancel_by_node[n_name] = max(cancel_by_node[n_name], ratio)
            elif orig_n.op == "einsum" and op_arrs:
                args: list[typing.Any] = []
                for val, labels in zip(op_arrs, orig_n.attrs["labels"], strict=True):
                    args.extend((np.abs(val), list(labels)))
                if all(v.size > 0 for v in op_arrs):
                    abs_c = np.einsum(
                        *args, list(orig_n.attrs["output"]), optimize=False
                    ) * abs(float(Fraction(*orig_n.attrs["coefficient"])))
                    denom = np.maximum(np.abs(a64), 1e-30)
                    ratio = float(np.max(abs_c / denom)) if a64.size else 1.0
                    cancel_by_node[n_name] = max(cancel_by_node[n_name], ratio)
            elif _is_cancellation_add(orig_n) and len(op_arrs) == len(
                orig_n.attrs["coefficients"]
            ):
                abs_terms = np.zeros_like(a64)
                for val, pair in zip(
                    op_arrs, orig_n.attrs["coefficients"], strict=True
                ):
                    abs_terms = abs_terms + abs(float(Fraction(*pair))) * np.abs(val)
                if np.any(abs_terms > 0.0):
                    denom = np.maximum(np.abs(a64), 1e-30)
                    ratio = float(np.max(abs_terms / denom))
                    cancel_by_node[n_name] = max(cancel_by_node[n_name], ratio)

        # Sampled VJP sensitivity per live node (using unit cotangents on tracked outputs).
        if tracked_outputs:
            from ..ad.autodiff import _vjp_arrays

            ref_vals = {
                n: np.asarray(inter[ref_names[n]])
                for n in ref_live
                if ref_names[n] in inter
            }
            for out_name in tracked_outputs:
                out_spec = ref_program.outputs[out_name].spec
                if out_spec.dtype not in ("float32", "float64"):
                    continue
                try:
                    bars = _vjp_arrays(
                        ref_program,
                        ref_vals,
                        {out_name: np.ones(out_spec.shape, dtype=np.float64)},
                        selected=None,
                    )
                except Exception as exc:  # noqa: BLE001 - best-effort VJP sensitivity probe
                    logging.getLogger(__name__).debug(
                        "Skipping VJP sensitivity estimate for output %r: %s",
                        out_name,
                        exc,
                    )
                    continue
                for orig_n in orig_nodes:
                    n_name = names[orig_n]
                    ref_n = ref_map_by_orig_name.get(n_name)
                    if ref_n is not None and ref_n in bars:
                        b = np.asarray(bars[ref_n], dtype=np.float64)
                        if b.size and np.isfinite(b).all():
                            adj_by_node[n_name] = max(
                                adj_by_node[n_name], float(np.max(np.abs(b)))
                            )

    regions: list[PrecisionRegion] = []
    for region_id, node_names in region_specs:
        nodes = [live_by_name[nm] for nm in node_names]
        ops = tuple(n.op for n in nodes)
        dtypes = {n.spec.dtype for n in nodes}
        source_dtype = "float64" if "float64" in dtypes else "float32"
        kinds = [_region_kind_for_op(op) for op in ops]
        if "linalg" in kinds:
            reg_kind: RegionKind = "linalg"
        elif "sensitive" in kinds:
            reg_kind = "sensitive"
        elif "contraction" in kinds:
            reg_kind = "contraction"
        elif "reduction" in kinds:
            reg_kind = "reduction"
        else:
            reg_kind = "ordinary"

        elem_count = sum(n.spec.size for n in nodes)
        has_mixed_accum = all(n.op in MIXED_ACCUMULATION_OPS for n in nodes)
        reg_max = max((max_abs_by_node[nm] for nm in node_names), default=0.0)
        reg_min = min((min_nz_by_node[nm] for nm in node_names), default=math.inf)
        reg_cancel = max((cancel_by_node[nm] for nm in node_names), default=1.0)
        reg_adj = max((adj_by_node[nm] for nm in node_names), default=1.0)

        protected: list[str] = []
        if any(nm in nonfinite_by_node for nm in node_names):
            protected.append("nonfinite_calibration_range")
        if any(op in _LOWP_UNSUPPORTED_OPS for op in ops):
            protected.append("lowp_unsupported_op")
        if reg_cancel > 1e4:
            protected.append(f"high_cancellation_ratio({reg_cancel:.2e})")

        regions.append(
            PrecisionRegion(
                region_id=region_id,
                node_names=node_names,
                ops=ops,
                source_dtype=source_dtype,
                kind=reg_kind,
                element_count=elem_count,
                has_mixed_accumulation_ops=has_mixed_accum,
                max_abs_operand=reg_max,
                min_nonzero_operand=0.0 if not math.isfinite(reg_min) else reg_min,
                cancellation_ratio=reg_cancel,
                adjoint_sensitivity=reg_adj,
                protected_reasons=tuple(protected),
            )
        )
    return tuple(regions)


def _screen_region_tier(
    region: PrecisionRegion,
    tier: RegionPrecisionTier,
    *,
    backend: str,
    cuda_info: CudaTargetInfo | None,
) -> tuple[bool, str]:
    """Quick calibration-stage screening before end-to-end validation."""
    supported, backend_msg = _backend_supports_tier(
        tier, backend=backend, cuda_info=cuda_info
    )
    if not supported:
        return False, backend_msg

    if tier == "fp32_accum64" and not region.has_mixed_accumulation_ops:
        return False, "fp32_accum64 requires reduce or einsum region"

    op_fmt, comp_fmt, _, _ = _TIER_SPECS[tier]
    if comp_fmt in ("float16", "bfloat16"):
        if any(op in _LOWP_UNSUPPORTED_OPS for op in region.ops):
            return False, f"unsupported_lowp_op in {region.region_id}: {region.ops}"
        if "nonfinite_calibration_range" in region.protected_reasons:
            return False, "nonfinite_calibration_range"
        fmt_max, fmt_min_normal, _ = _FORMAT_LIMITS[op_fmt]
        if region.max_abs_operand > fmt_max:
            return (
                False,
                f"overflow_risk: max_abs={region.max_abs_operand:.3e} > {op_fmt} max ({fmt_max:.3e})",
            )
        if 0.0 < region.max_abs_operand < fmt_min_normal * 1e-3:
            return (
                False,
                f"underflow_risk: max_abs={region.max_abs_operand:.3e} underflows {op_fmt}",
            )
    return True, ""


# ---------------------------------------------------------------------------
# Candidate validation, scoring, and backend enforcement
# ---------------------------------------------------------------------------


@dataclass
class _EvaluatedCandidate:
    candidate_id: str
    region_tiers: dict[str, RegionPrecisionTier]
    lowered_program: Program
    schedule: PrecisionSchedule
    qualified: bool
    worst_observed_errors: dict[str, float]
    per_observable_errors: tuple[ObservableErrorSummary, ...]
    failed_observables: tuple[str, ...]
    failure_reason: str
    cost_score: float


def _candidate_cost_score(
    regions: tuple[PrecisionRegion, ...],
    region_tiers: Mapping[str, RegionPrecisionTier],
    schedule: PrecisionSchedule,
) -> float:
    """Hardware-oriented precision cost (lower = more aggressive precision savings)."""
    compute_cost = sum(
        max(r.element_count, 1) * _TIER_COST_WEIGHT[region_tiers[r.region_id]]
        for r in regions
    )
    # Gentle tie-breaking cast overhead so gratuitous casts never beat zero-cast ties,
    # while small-tensor unit tests still reward genuine precision demotions.
    cast_bytes = schedule.cast_read_bytes + schedule.cast_write_bytes
    cast_penalty = 0.02 * (cast_bytes / 8.0)
    return compute_cost + cast_penalty


def _validate_candidate(
    program: Program,
    regions: tuple[PrecisionRegion, ...],
    region_node_names: Mapping[str, tuple[str, ...]],
    region_tiers: dict[str, RegionPrecisionTier],
    *,
    validation_samples: tuple[dict[str, np.ndarray], ...],
    ref_validation_obs: tuple[dict[str, np.ndarray], ...],
    budget: PrecisionErrorBudget,
    observable_kinds: Mapping[str, typing.Literal["output", "vjp", "jvp", "derived"]],
    candidate_id: str,
) -> _EvaluatedCandidate:
    """Lower and end-to-end validate one complete candidate on validation feeds."""
    qual_label = f"precision-search/{candidate_id}/{budget.policy_digest[:12]}"
    lowered, schedule = _lower_candidate_program(
        program,
        region_node_names,
        region_tiers,
        qualification_label=qual_label,
    )

    names = program.debug_names
    live_by_name = {names[n]: n for n in program.live_nodes}
    node_tiers: dict[Node, RegionPrecisionTier] = {}
    uses_sub_fp32 = False
    for region_id, n_names in region_node_names.items():
        tier = region_tiers[region_id]
        if tier in ("fp16_accum32", "bf16_accum32"):
            uses_sub_fp32 = True
        for nm in n_names:
            node_tiers[live_by_name[nm]] = tier

    worst_err: dict[str, float] = {t.name: 0.0 for t in budget.tolerances}
    worst_abs: dict[str, float] = {t.name: 0.0 for t in budget.tolerances}
    worst_thr: dict[str, float] = {t.name: t.atol for t in budget.tolerances}
    worst_rank: dict[str, tuple[int, float, float]] = {}
    obs_passed: dict[str, bool] = {t.name: True for t in budget.tolerances}

    for sample, ref_obs in zip(validation_samples, ref_validation_obs, strict=True):
        try:
            if uses_sub_fp32:
                cand_obs = _evaluate_program_endpoints_simulated(
                    program, sample, node_tiers, budget
                )
            else:
                cand_obs, _ = _evaluate_program_endpoints_native(
                    lowered, sample, budget, return_intermediates=False
                )
        except _CandidateFailure:
            raise
        except Exception as exc:
            raise _CandidateFailure(
                f"candidate evaluation failed: {exc}", "validation"
            ) from exc

        for tol in budget.tolerances:
            if tol.name not in cand_obs or tol.name not in ref_obs:
                raise _CandidateFailure(
                    f"missing evidence for observable {tol.name!r}", "validation"
                )
            passed, err, abs_err, thr = _evaluate_observable_error(
                cand_obs[tol.name], ref_obs[tol.name], tol, sample
            )
            if not passed:
                obs_passed[tol.name] = False
            if math.isnan(err):
                ratio = math.inf
                err_key = math.inf
            else:
                ratio = (err / thr) if thr > 0.0 else (math.inf if err > 0.0 else 0.0)
                err_key = err
            sample_rank = (0 if passed else 1, ratio, err_key)
            prev_rank = worst_rank.get(tol.name)
            if prev_rank is None or sample_rank > prev_rank:
                worst_rank[tol.name] = sample_rank
                worst_err[tol.name] = err
                worst_abs[tol.name] = abs_err
                worst_thr[tol.name] = thr

    summaries = tuple(
        ObservableErrorSummary(
            name=tol.name,
            source_kind=observable_kinds[tol.name],
            norm=tol.norm,
            units=tol.units,
            normalization=tol.normalization,
            atol=tol.atol,
            rtol=tol.rtol,
            worst_error=worst_err[tol.name],
            worst_abs_error=worst_abs[tol.name],
            worst_threshold=worst_thr[tol.name],
            passed=obs_passed[tol.name],
            sample_count=len(validation_samples),
        )
        for tol in budget.tolerances
    )
    failed = tuple(s.name for s in summaries if not s.passed)
    qualified = len(failed) == 0
    failure_reason = (
        ""
        if qualified
        else "tolerance_exceeded: "
        + ", ".join(
            f"{s.name}={s.worst_error:.3e}>{s.worst_threshold:.3e}"
            for s in summaries
            if not s.passed
        )
    )
    return _EvaluatedCandidate(
        candidate_id=candidate_id,
        region_tiers=dict(region_tiers),
        lowered_program=lowered,
        schedule=schedule,
        qualified=qualified,
        worst_observed_errors=worst_err,
        per_observable_errors=summaries,
        failed_observables=failed,
        failure_reason=failure_reason,
        cost_score=_candidate_cost_score(regions, region_tiers, schedule),
    )


def _measure_steady_state(
    program: Program,
    lowered: Program,
    region_node_names: Mapping[str, tuple[str, ...]],
    region_tiers: Mapping[str, RegionPrecisionTier],
    validation_samples: tuple[dict[str, np.ndarray], ...],
    budget: PrecisionErrorBudget,
    *,
    repeats: int = 1,
) -> float:
    """Measure average steady-state wall-clock time across validation samples."""
    names = program.debug_names
    live_by_name = {names[n]: n for n in program.live_nodes}
    node_tiers: dict[Node, RegionPrecisionTier] = {}
    uses_sub_fp32 = False
    for region_id, n_names in region_node_names.items():
        tier = region_tiers[region_id]
        if tier in ("fp16_accum32", "bf16_accum32"):
            uses_sub_fp32 = True
        for nm in n_names:
            node_tiers[live_by_name[nm]] = tier

    n_rep = max(int(repeats), 1)
    t0 = time.perf_counter()
    for _ in range(n_rep):
        for sample in validation_samples:
            if uses_sub_fp32:
                _evaluate_program_endpoints_simulated(
                    program, sample, node_tiers, budget
                )
            else:
                _evaluate_program_endpoints_native(
                    lowered, sample, budget, return_intermediates=False
                )
    elapsed = time.perf_counter() - t0
    return elapsed / float(n_rep * len(validation_samples))


def _build_backend_decisions(
    regions: tuple[PrecisionRegion, ...],
    requested_tiers: Mapping[str, RegionPrecisionTier],
    effective_tiers: Mapping[str, RegionPrecisionTier],
    *,
    backend: str,
    target: str,
    uniform_fallback_note: str | None = None,
) -> tuple[BackendPrecisionDecision, ...]:
    decisions: list[BackendPrecisionDecision] = []
    for reg in regions:
        req = requested_tiers[reg.region_id]
        eff = effective_tiers[reg.region_id]
        op_dt, comp_dt, acc_dt, stor_dt = _TIER_SPECS[eff]
        supported = req == eff
        notes: list[str] = []
        if uniform_fallback_note is not None and req != eff:
            notes.append(uniform_fallback_note)
        if backend == "webgpu" and stor_dt == "float64":
            notes.append(
                "WebGPU 1.0 lowers float64 via Dekker double-single vec2<f32> (~48-bit significand)"
            )
        if backend == "cpu" and comp_dt in ("float16", "bfloat16"):
            notes.append(
                f"CPU backend records {comp_dt} compute/operand narrowing with float32 TensorIR storage"
            )
        decisions.append(
            BackendPrecisionDecision(
                region_id=reg.region_id,
                node_names=reg.node_names,
                requested_tier=req,
                effective_tier=eff,
                operand_dtype=op_dt,
                compute_dtype=comp_dt,
                accumulation_dtype=acc_dt,
                storage_dtype=stor_dt,
                backend=backend,
                target=target,
                supported=supported,
                note="; ".join(notes),
            )
        )
    return tuple(decisions)


# ---------------------------------------------------------------------------
# Main entry point: search_per_region_precision
# ---------------------------------------------------------------------------


def search_per_region_precision(
    program: Program,
    *,
    budget: PrecisionErrorBudget,
    calibration_feeds: Sequence[Mapping[str, np.ndarray]] | Mapping[str, np.ndarray],
    validation_feeds: Sequence[Mapping[str, np.ndarray]] | Mapping[str, np.ndarray],
    backend: str = "cpu",
    target: str | CudaTargetInfo | None = None,
    allowed_tiers: Sequence[RegionPrecisionTier] | None = None,
    max_candidates: int = 32,
    region_map: Mapping[str, str] | None = None,
    weight_inputs: Sequence[str] | None = None,
    cache: PrecisionQualificationCache | None = None,
    input_regime: str | None = None,
    benchmark_repeats: int = 1,
    allow_identical_validation_feeds: bool = False,
) -> PrecisionSearchResult:
    """Search and empirically qualify an explicit per-region precision schedule.

    1. Partitions ``program`` into candidate precision regions (or uses
       ``region_map``).
    2. Screens range, cancellation, and sampled VJP sensitivity on
       ``calibration_feeds`` to prioritize bounded per-region demotions.
    3. Validates every complete candidate (baseline, single-region demotions,
       joint multi-region combinations, and backtracked combinations) end-to-end
       against an FP64 reference on **independent** ``validation_feeds`` across
       ALL requested values, derivatives, and derived observables before any
       timing or ranking.
    4. Enforces backend invariants (including
       :func:`validate_dynamic_precision_schedule` for dynamic uniform-storage
       backends) without bypassing them, recording explicit fallback reasons.
    5. Caches qualified plans in ``cache`` keyed by program logical hash, weight
       content digest, backend, target, input regime, and tolerance policy.
    """
    t_start = time.perf_counter()

    if not isinstance(program, Program):
        raise TypeError("search_per_region_precision requires a TensorIR Program")
    if not isinstance(budget, PrecisionErrorBudget):
        raise TypeError("budget must be a PrecisionErrorBudget")
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    if type(benchmark_repeats) is not int or benchmark_repeats < 1:
        raise ValueError("benchmark_repeats must be a positive integer")

    norm_backend, norm_target, cuda_info = _resolve_backend_and_target(backend, target)
    cal_samples = _normalize_feeds_sequence(calibration_feeds, "calibration_feeds")
    val_samples = _normalize_feeds_sequence(validation_feeds, "validation_feeds")

    cal_sample_digests = {_sample_digest(sample) for sample in cal_samples}
    val_sample_digests = {_sample_digest(sample) for sample in val_samples}
    independent_validation = cal_sample_digests.isdisjoint(val_sample_digests)
    if not independent_validation and not allow_identical_validation_feeds:
        raise ValueError(
            "validation_feeds must be independent from calibration_feeds (zero sample "
            "overlap); pass distinct validation inputs (or set "
            "allow_identical_validation_feeds=True explicitly for fixed-point diagnostics)"
        )

    # Validate that every budget endpoint references valid outputs/inputs.
    input_nodes = _program_input_nodes(program)
    deriv_by_name = {d.name: d for d in budget.derivatives}
    derived_by_name = {o.name: o for o in budget.derived_observables}
    observable_kinds: dict[str, typing.Literal["output", "vjp", "jvp", "derived"]] = {}

    for ep in budget.derivatives:
        if ep.output_name not in program.outputs:
            raise ValueError(
                f"derivative endpoint {ep.name!r} references unknown output {ep.output_name!r}"
            )
        if ep.input_name not in input_nodes:
            raise ValueError(
                f"derivative endpoint {ep.name!r} references unknown input {ep.input_name!r}"
            )
        if not input_nodes[ep.input_name].spec.differentiable:
            raise ValueError(
                f"derivative endpoint {ep.name!r} references non-differentiable input {ep.input_name!r}"
            )
        observable_kinds[ep.name] = ep.kind

    for der in budget.derived_observables:
        observable_kinds[der.name] = "derived"

    for tol in budget.tolerances:
        if tol.name in deriv_by_name or tol.name in derived_by_name:
            continue
        if tol.name not in program.outputs:
            raise ValueError(
                f"ObservableTolerance {tol.name!r} does not match any program output, "
                f"derivative endpoint, or derived observable"
            )
        observable_kinds[tol.name] = "output"

    if budget.require_all_floating_outputs:
        tol_names = set(budget.tolerance_map)
        missing_outs = [
            name
            for name, nd in program.outputs.items()
            if nd.spec.dtype in ("float32", "float64") and name not in tol_names
        ]
        if missing_outs:
            raise ValueError(
                f"require_all_floating_outputs=True but missing tolerances for: {missing_outs}"
            )

    for tol in budget.tolerances:
        if tol.normalization == "per_site" and tol.site_count_input is not None:
            for idx, sample in enumerate(val_samples):
                if tol.site_count_input not in sample:
                    raise ValueError(
                        f"ObservableTolerance {tol.name!r} specifies "
                        f"site_count_input={tol.site_count_input!r}, which is "
                        f"missing from validation_feeds[{idx}]"
                    )
                arr = np.asarray(sample[tol.site_count_input])
                if arr.ndim < 1 or int(arr.shape[0]) < 1:
                    raise ValueError(
                        f"ObservableTolerance {tol.name!r} site_count_input="
                        f"{tol.site_count_input!r} in validation_feeds[{idx}] "
                        f"must have leading extent >= 1, got shape {arr.shape}"
                    )

    eff_allowed: tuple[RegionPrecisionTier, ...] = (
        _VALID_TIERS if allowed_tiers is None else tuple(allowed_tiers)
    )
    if not eff_allowed or any(t not in _VALID_TIERS for t in eff_allowed):
        raise ValueError(f"allowed_tiers must be a non-empty subset of {_VALID_TIERS}")
    eff_allowed = tuple(sorted(set(eff_allowed), key=lambda t: _TIER_PRECISION_RANK[t]))

    # Weight digest and qualification cache lookup.
    budget_cacheable = all(d.is_cacheable for d in budget.derived_observables)
    all_samples = cal_samples + val_samples
    weight_digest = compute_weight_digest(
        program, all_samples, weight_inputs=weight_inputs
    )
    regime_sig = _compute_input_regime_signature(program, all_samples, input_regime)
    cache_key = compute_qualification_cache_key(
        program=program,
        weight_digest=weight_digest,
        backend=norm_backend,
        target=norm_target,
        allowed_tiers=eff_allowed,
        input_regime=regime_sig,
        budget=budget,
        region_map=region_map,
    )
    if cache is not None and independent_validation and budget_cacheable:
        cached = cache.get(cache_key)
        if cached is not None:
            return replace(
                cached,
                cache_hit=True,
                search_time_s=time.perf_counter() - t_start,
            )

    # Build exact FP64 reference and evaluate on all validation samples first.
    ref_program, orig_to_ref_map = _promote_program_to_fp64(program)
    ref_validation_obs_list: list[dict[str, np.ndarray]] = []
    for idx, sample in enumerate(val_samples):
        ref_feed = _promote_feeds_to_fp64(ref_program, sample)
        try:
            obs, _ = _evaluate_program_endpoints_native(
                ref_program, ref_feed, budget, return_intermediates=False
            )
        except Exception as exc:
            raise ValueError(
                f"FP64 reference failed on validation sample {idx}: {exc}"
            ) from exc
        for tol in budget.tolerances:
            val = obs.get(tol.name)
            if val is None or not np.isfinite(np.asarray(val, dtype=np.float64)).all():
                raise ValueError(
                    f"FP64 reference produced non-finite or missing observable "
                    f"{tol.name!r} on validation sample {idx}"
                )
        ref_validation_obs_list.append(obs)
    ref_validation_obs = tuple(ref_validation_obs_list)

    # Partition regions and run calibration screening.
    region_specs = partition_precision_regions(program, region_map=region_map)
    region_node_names = dict(region_specs)
    regions = _analyze_regions_on_calibration(
        program, ref_program, orig_to_ref_map, region_specs, cal_samples, budget
    )

    baseline_tiers: dict[str, RegionPrecisionTier] = {
        reg.region_id: ("fp64" if reg.source_dtype == "float64" else "fp32")
        for reg in regions
    }

    rejected: list[RejectedCandidate] = []
    fallback_reasons: list[str] = []
    evaluated_cache: dict[tuple[tuple[str, str], ...], _EvaluatedCandidate | None] = {}
    eval_counter = 0

    def _key_of(
        tiers: Mapping[str, RegionPrecisionTier],
    ) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(tiers.items()))

    def _try_candidate(
        tiers: Mapping[str, RegionPrecisionTier], tag: str
    ) -> _EvaluatedCandidate | None:
        nonlocal eval_counter
        key = _key_of(tiers)
        if key in evaluated_cache:
            return evaluated_cache[key]
        if eval_counter >= max_candidates and key != _key_of(baseline_tiers):
            return None
        eval_counter += 1
        cand_id = f"{tag}_{eval_counter}"
        tiers_copy = dict(tiers)
        try:
            ev = _validate_candidate(
                program,
                regions,
                region_node_names,
                tiers_copy,
                validation_samples=val_samples,
                ref_validation_obs=ref_validation_obs,
                budget=budget,
                observable_kinds=observable_kinds,
                candidate_id=cand_id,
            )
        except _CandidateFailure as exc:
            rejected.append(
                RejectedCandidate(
                    candidate_id=cand_id,
                    region_tiers=tiers_copy,
                    reason=exc.reason,
                    failed_observables=tuple(t.name for t in budget.tolerances),
                    worst_observed_errors={t.name: math.inf for t in budget.tolerances},
                    stage=exc.stage,
                )
            )
            evaluated_cache[key] = None
            return None
        evaluated_cache[key] = ev
        if not ev.qualified:
            rejected.append(
                RejectedCandidate(
                    candidate_id=cand_id,
                    region_tiers=tiers_copy,
                    reason=ev.failure_reason,
                    failed_observables=ev.failed_observables,
                    worst_observed_errors=dict(ev.worst_observed_errors),
                    stage="validation",
                )
            )
        return ev

    # Always evaluate the original un-demoted baseline program first.
    baseline_eval = _try_candidate(baseline_tiers, "baseline")
    qualified_pool: list[_EvaluatedCandidate] = []
    if baseline_eval is not None and baseline_eval.qualified:
        qualified_pool.append(baseline_eval)

    # Determine screened demotion tiers per region (most aggressive first).
    screened_tiers_by_region: dict[str, list[RegionPrecisionTier]] = {}
    for reg in regions:
        base_rank = _TIER_PRECISION_RANK[baseline_tiers[reg.region_id]]
        candidates_for_reg: list[RegionPrecisionTier] = []
        # Include demotions strictly below baseline (plus fp32_accum64 for float32 reductions).
        ordered_candidates = sorted(eff_allowed, key=lambda t: _TIER_PRECISION_RANK[t])
        for tier in ordered_candidates:
            rank = _TIER_PRECISION_RANK[tier]
            if rank >= base_rank and not (
                reg.source_dtype == "float32"
                and tier == "fp32_accum64"
                and reg.has_mixed_accumulation_ops
            ):
                continue
            ok, reason = _screen_region_tier(
                reg, tier, backend=norm_backend, cuda_info=cuda_info
            )
            if ok:
                candidates_for_reg.append(tier)
            else:
                rejected.append(
                    RejectedCandidate(
                        candidate_id=f"screen_{reg.region_id}_{tier}",
                        region_tiers={**baseline_tiers, reg.region_id: tier},
                        reason=reason,
                        failed_observables=(),
                        worst_observed_errors={},
                        stage="screening",
                    )
                )
        screened_tiers_by_region[reg.region_id] = candidates_for_reg

    # Prioritize regions by lowest estimated sensitivity/cancellation risk and
    # highest potential precision savings.
    def _region_priority(reg: PrecisionRegion) -> tuple[float, float, int]:
        risk = (
            max(reg.adjoint_sensitivity, 1e-12)
            * max(reg.cancellation_ratio, 1.0)
            * max(reg.max_abs_operand, 1.0)
        )
        return (
            1.0 if reg.protected_reasons else 0.0,
            risk / float(max(reg.element_count, 1)),
            -reg.element_count,
        )

    prioritized_regions = sorted(regions, key=_region_priority)

    # Phase 1: Single-region probing to find each region's individually qualified tier.
    # If the un-demoted baseline failed (e.g. a float32 reduction with severe
    # cancellation), rescue eligible float32 reductions with fp32_accum64 first
    # so subsequent single-region probes evaluate on a qualified working base.
    working_base: dict[str, RegionPrecisionTier] = dict(baseline_tiers)
    best_single_tier: dict[str, RegionPrecisionTier] = dict(baseline_tiers)
    single_error_margin: dict[str, float] = {r.region_id: 0.0 for r in regions}

    if not qualified_pool:
        for reg in prioritized_regions:
            if eval_counter >= max_candidates:
                break
            if "fp32_accum64" in screened_tiers_by_region[reg.region_id] and (
                _TIER_PRECISION_RANK["fp32_accum64"]
                > _TIER_PRECISION_RANK[working_base[reg.region_id]]
            ):
                trial = dict(working_base)
                trial[reg.region_id] = "fp32_accum64"
                ev = _try_candidate(trial, f"rescue_{reg.region_id}_fp32_accum64")
                if ev is not None and ev.qualified:
                    qualified_pool.append(ev)
                    working_base[reg.region_id] = "fp32_accum64"
                    best_single_tier[reg.region_id] = "fp32_accum64"

    for reg in prioritized_regions:
        if eval_counter >= max_candidates:
            break
        if best_single_tier[reg.region_id] != baseline_tiers[reg.region_id]:
            continue
        for tier in screened_tiers_by_region[reg.region_id]:
            if eval_counter >= max_candidates:
                break
            trial = dict(working_base)
            trial[reg.region_id] = tier
            ev = _try_candidate(trial, f"single_{reg.region_id}_{tier}")
            if ev is not None and ev.qualified:
                qualified_pool.append(ev)
                best_single_tier[reg.region_id] = tier
                # Normalized worst error margin for greedy ordering.
                margin = max(
                    (
                        s.worst_error / max(s.worst_threshold, 1e-30)
                        for s in ev.per_observable_errors
                    ),
                    default=0.0,
                )
                single_error_margin[reg.region_id] = margin
                break

    # Phase 2: Joint multi-region combination & combination-failure backtracking.
    demotable_regions = [
        reg
        for reg in prioritized_regions
        if best_single_tier[reg.region_id] != baseline_tiers[reg.region_id]
    ]
    if len(demotable_regions) >= 2 and eval_counter < max_candidates:
        joint_ev = _try_candidate(best_single_tier, "joint_all")
        if joint_ev is not None and joint_ev.qualified:
            qualified_pool.append(joint_ev)
        else:
            # Combination failure: apply any required promotions first, then
            # greedily combine demotable regions one-by-one, backing off
            # individual regions to safer tiers when a joint step fails.
            ordered_demotable = sorted(
                demotable_regions,
                key=lambda r: (
                    0
                    if _TIER_PRECISION_RANK[best_single_tier[r.region_id]]
                    > _TIER_PRECISION_RANK[baseline_tiers[r.region_id]]
                    else 1,
                    -(
                        max(r.element_count, 1)
                        * (
                            _TIER_COST_WEIGHT[baseline_tiers[r.region_id]]
                            - _TIER_COST_WEIGHT[best_single_tier[r.region_id]]
                        )
                    ),
                    single_error_margin[r.region_id],
                    r.region_id,
                ),
            )
            current = dict(baseline_tiers)
            for reg in ordered_demotable:
                if eval_counter >= max_candidates:
                    break
                # Try from best_single_tier up toward baseline_tier (preserving
                # fp32_accum64 promotion on float32 reductions).
                start_rank = _TIER_PRECISION_RANK[best_single_tier[reg.region_id]]
                base_rank = _TIER_PRECISION_RANK[baseline_tiers[reg.region_id]]
                step_tiers: list[RegionPrecisionTier] = [
                    t
                    for t in screened_tiers_by_region[reg.region_id]
                    if (start_rank <= _TIER_PRECISION_RANK[t] < base_rank)
                    or (
                        reg.source_dtype == "float32"
                        and t == "fp32_accum64"
                        and reg.has_mixed_accumulation_ops
                        and _TIER_PRECISION_RANK[t] >= start_rank
                    )
                ]
                for step_tier in step_tiers:
                    if eval_counter >= max_candidates:
                        break
                    trial = dict(current)
                    trial[reg.region_id] = step_tier
                    ev = _try_candidate(trial, f"greedy_{reg.region_id}_{step_tier}")
                    if ev is not None and ev.qualified:
                        qualified_pool.append(ev)
                        current[reg.region_id] = step_tier
                        break

    # Select best qualified candidate (strictly AFTER validation gate).
    if qualified_pool:
        best_eval = min(
            qualified_pool,
            key=lambda ev: (
                ev.cost_score,
                len(ev.schedule.casts),
                max(ev.worst_observed_errors.values(), default=0.0),
                tuple(sorted(ev.region_tiers.items())),
            ),
        )
    elif baseline_eval is not None:
        best_eval = baseline_eval
        fallback_reasons.append(
            "no_candidate_met_tolerance_budget: returning un-demoted baseline with qualified=False"
        )
    else:
        raise RuntimeError(
            "baseline program could not be evaluated on validation_feeds"
        )

    requested_tiers = dict(best_eval.region_tiers)
    effective_tiers = dict(best_eval.region_tiers)
    selected_eval = best_eval
    uniform_fallback_note: str | None = None

    # Enforce backend invariants explicitly (never bypass uniform-storage checks!).
    if norm_backend in _DYNAMIC_UNIFORM_BACKENDS:
        try:
            validate_dynamic_precision_schedule(selected_eval.lowered_program)
        except ValueError as exc:
            reason_msg = (
                f"backend {norm_backend!r} uniform-storage constraint rejected "
                f"mixed schedule ({exc}); falling back to uniform-storage baseline"
            )
            fallback_reasons.append(reason_msg)
            uniform_fallback_note = reason_msg
            rejected.append(
                RejectedCandidate(
                    candidate_id=f"backend_reject_{selected_eval.candidate_id}",
                    region_tiers=dict(selected_eval.region_tiers),
                    reason=str(exc),
                    failed_observables=(),
                    worst_observed_errors=dict(selected_eval.worst_observed_errors),
                    stage="backend",
                )
            )
            # Fall back to the uniform-storage baseline program and verify it
            # satisfies validate_dynamic_precision_schedule as well.
            if baseline_eval is None:
                raise RuntimeError(
                    "uniform-storage baseline evaluation unavailable"
                ) from exc
            try:
                validate_dynamic_precision_schedule(baseline_eval.lowered_program)
                selected_eval = baseline_eval
                effective_tiers = dict(baseline_tiers)
            except ValueError as base_exc:
                fallback_reasons.append(
                    f"baseline program also violates {norm_backend!r} uniform-storage "
                    f"contract ({base_exc}); marking result unqualified"
                )
                selected_eval = _EvaluatedCandidate(
                    candidate_id=baseline_eval.candidate_id,
                    region_tiers=dict(baseline_tiers),
                    lowered_program=baseline_eval.lowered_program,
                    schedule=baseline_eval.schedule,
                    qualified=False,
                    worst_observed_errors=dict(baseline_eval.worst_observed_errors),
                    per_observable_errors=baseline_eval.per_observable_errors,
                    failed_observables=baseline_eval.failed_observables,
                    failure_reason=str(base_exc),
                    cost_score=baseline_eval.cost_score,
                )
                effective_tiers = dict(baseline_tiers)
    elif norm_backend == "webgpu" and any(
        _TIER_SPECS[t][3] == "float64" for t in effective_tiers.values()
    ):
        fallback_reasons.append(
            "backend 'webgpu' lacks native f64 buffers; float64 regions lower "
            "via Dekker double-single vec2<f32> (~48-bit significand)"
        )

    # Measure steady-state execution time for selected candidate and baseline.
    steady_state_time_s = _measure_steady_state(
        program,
        selected_eval.lowered_program,
        region_node_names,
        effective_tiers,
        val_samples,
        budget,
        repeats=benchmark_repeats,
    )
    baseline_time_s = (
        steady_state_time_s
        if selected_eval is baseline_eval or baseline_eval is None
        else _measure_steady_state(
            program,
            baseline_eval.lowered_program,
            region_node_names,
            baseline_tiers,
            val_samples,
            budget,
            repeats=benchmark_repeats,
        )
    )

    backend_decisions = _build_backend_decisions(
        regions,
        requested_tiers,
        effective_tiers,
        backend=norm_backend,
        target=norm_target,
        uniform_fallback_note=uniform_fallback_note,
    )

    schedule = selected_eval.schedule
    result = PrecisionSearchResult(
        selected_schedule=schedule,
        lowered_program=selected_eval.lowered_program,
        worst_observed_errors=dict(selected_eval.worst_observed_errors),
        per_observable_errors=selected_eval.per_observable_errors,
        cast_traffic_bytes=schedule.cast_read_bytes + schedule.cast_write_bytes,
        cast_count=len(schedule.casts),
        search_time_s=time.perf_counter() - t_start,
        steady_state_time_s=steady_state_time_s,
        backend_decisions=backend_decisions,
        fallback_reasons=tuple(fallback_reasons),
        rejected_candidates=tuple(rejected),
        cache_hit=False,
        validation_kind=EMPIRICAL_VALIDATION_KIND,
        qualified=selected_eval.qualified,
        regions=regions,
        region_tiers=effective_tiers,
        cache_key=cache_key,
        weight_digest=weight_digest,
        validation_sample_count=len(val_samples),
        calibration_sample_count=len(cal_samples),
        independent_validation=independent_validation,
        validation_disclaimer=EMPIRICAL_VALIDATION_DISCLAIMER,
        baseline_steady_state_time_s=baseline_time_s,
    )

    if (
        cache is not None
        and result.qualified
        and independent_validation
        and budget_cacheable
    ):
        cache.put(cache_key, result)

    return result


__all__ = [
    "EMPIRICAL_VALIDATION_DISCLAIMER",
    "EMPIRICAL_VALIDATION_KIND",
    "PRECISION_CACHE_SCHEMA",
    "PRECISION_SEARCH_SCHEMA",
    "BackendPrecisionDecision",
    "DerivativeEndpoint",
    "DerivativeKind",
    "DerivedObservable",
    "ObservableErrorSummary",
    "ObservableNorm",
    "ObservableNormalization",
    "ObservableTolerance",
    "PrecisionErrorBudget",
    "PrecisionQualificationCache",
    "PrecisionRegion",
    "PrecisionSearchResult",
    "RegionFormat",
    "RegionKind",
    "RegionPrecisionTier",
    "RejectedCandidate",
    "compute_qualification_cache_key",
    "compute_weight_digest",
    "partition_precision_regions",
    "search_per_region_precision",
]
