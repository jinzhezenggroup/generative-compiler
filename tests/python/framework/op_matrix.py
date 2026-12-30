"""Declarative differential op-matrix harness for Array API, PyTorch FX, and JAX Jaxpr."""

from __future__ import annotations

import typing
import zlib
from dataclasses import dataclass

import numpy as np
from generative_compiler.array_api import namespace as xp
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.tensor import Program, execute, optimize

from .oracles import assert_allclose_typed, make_generic_input


@dataclass(frozen=True)
class InputSpec:
    """Specification for generating one deterministic test input tensor."""

    name: str
    shape: tuple[int, ...]
    kind: typing.Literal[
        "float", "positive", "nonzero", "unit", "int", "bool", "complex"
    ] = "float"
    low: float = -2.0
    high: float = 2.0
    differentiable: bool = True


@dataclass(frozen=True)
class OpCase:
    """Declarative cross-frontend differential test case."""

    name: str
    inputs: tuple[InputSpec, ...]
    np_ref: typing.Callable[..., typing.Any]
    array_api_fn: typing.Callable[..., typing.Any] | None = None
    tracer_fn: typing.Callable[..., typing.Any] | None = None
    torch_fn: typing.Callable[..., typing.Any] | None = None
    jax_fn: typing.Callable[..., typing.Any] | None = None
    dtypes: tuple[str, ...] = ("float64",)
    check_grad: bool = False
    rtol: float | None = None
    atol: float | None = None
    seed: int = 0


def make_case_inputs(
    case: OpCase, float_dtype: str = "float64"
) -> dict[str, np.ndarray]:
    """Generate deterministic NumPy arrays satisfying every ``InputSpec`` of ``case``."""
    name_hash = zlib.crc32(case.name.encode("utf-8")) % 10000
    rng = np.random.default_rng(case.seed + name_hash)
    f_dt = np.float32 if float_dtype == "float32" else np.float64
    c_dt = np.complex64 if float_dtype == "float32" else np.complex128
    out: dict[str, np.ndarray] = {}
    for spec in case.inputs:
        if spec.kind == "float":
            arr = rng.uniform(spec.low, spec.high, size=spec.shape).astype(f_dt)
        elif spec.kind == "positive":
            lo = max(0.15, spec.low)
            hi = max(lo + 0.5, spec.high)
            arr = rng.uniform(lo, hi, size=spec.shape).astype(f_dt)
        elif spec.kind == "nonzero":
            lo = max(0.35, abs(spec.low)) if spec.low > 0 else 0.35
            hi = max(lo + 0.5, abs(spec.high))
            mag = rng.uniform(lo, hi, size=spec.shape)
            sgn = rng.choice(np.array([-1.0, 1.0]), size=spec.shape)
            arr = (mag * sgn).astype(f_dt)
        elif spec.kind == "unit":
            arr = rng.uniform(-0.85, 0.85, size=spec.shape).astype(f_dt)
        elif spec.kind == "int":
            arr = rng.integers(
                int(spec.low), int(spec.high), size=spec.shape, dtype=np.int64
            )
        elif spec.kind == "bool":
            arr = rng.integers(0, 2, size=spec.shape).astype(np.bool_)
        elif spec.kind == "complex":
            re = rng.uniform(spec.low, spec.high, size=spec.shape)
            im = rng.uniform(spec.low, spec.high, size=spec.shape)
            arr = (re + 1j * im).astype(c_dt)
        else:
            raise ValueError(f"Unsupported InputSpec.kind: {spec.kind!r}")
        out[spec.name] = arr
    return out


def _spec_dtype_str(spec: InputSpec, float_dtype: str) -> str:
    if spec.kind == "int":
        return "int64"
    if spec.kind == "bool":
        return "bool"
    if spec.kind == "complex":
        return "complex64" if float_dtype == "float32" else "complex128"
    return float_dtype


def run_array_api_case(
    case: OpCase,
    *,
    float_dtype: str = "float64",
    use_tracer: bool = False,
) -> None:
    """Execute ``case`` via ``generative_compiler.array_api`` or ``ArrayApiTracer`` and compare with NumPy."""
    fn = (
        case.tracer_fn
        if (use_tracer and case.tracer_fn is not None)
        else case.array_api_fn
    )
    if fn is None:
        return
    np_inputs = make_case_inputs(case, float_dtype=float_dtype)
    expected = case.np_ref(*(np_inputs[s.name] for s in case.inputs))

    if use_tracer:
        tr = ArrayApiTracer()
        syms = [
            tr.register_input(
                s.name,
                s.shape,
                dtype=_spec_dtype_str(s, float_dtype),
                differentiable=(
                    s.differentiable
                    and s.kind in ("float", "positive", "nonzero", "unit", "complex")
                ),
            )
            for s in case.inputs
        ]
        with tr.activate():
            out = fn(tr, *syms)
        feeds = {**tr.weights, **np_inputs}
    else:
        syms = [
            make_generic_input(
                s.name,
                s.shape,
                dtype=_spec_dtype_str(s, float_dtype),
                differentiable=(
                    s.differentiable
                    and s.kind in ("float", "positive", "nonzero", "unit", "complex")
                ),
            )
            for s in case.inputs
        ]
        out = fn(xp, *syms)
        feeds = dict(np_inputs)

    if isinstance(out, tuple):
        outs_dict = {f"out_{i}": o.node for i, o in enumerate(out)}
        exp_tuple = expected
    else:
        outs_dict = {"out": out.node}
        exp_tuple = (expected,)

    prog = Program(outs_dict)
    opt_prog = optimize(prog)
    live_in = {nd.attrs["name"] for nd in prog.live_nodes if nd.op == "input"}
    opt_in = {nd.attrs["name"] for nd in opt_prog.live_nodes if nd.op == "input"}
    res_raw = execute(prog, {k: v for k, v in feeds.items() if k in live_in})
    res_opt = execute(opt_prog, {k: v for k, v in feeds.items() if k in opt_in})

    for (k, _), exp_val in zip(outs_dict.items(), exp_tuple, strict=True):
        assert_allclose_typed(
            res_raw.outputs[k],
            exp_val,
            rtol=case.rtol,
            atol=case.atol,
            err_msg=f"{case.name} ({'tracer' if use_tracer else 'array_api'}, {float_dtype}) raw mismatch",
        )
        assert_allclose_typed(
            res_opt.outputs[k],
            exp_val,
            rtol=case.rtol,
            atol=case.atol,
            err_msg=f"{case.name} ({'tracer' if use_tracer else 'array_api'}, {float_dtype}) opt mismatch",
        )


def run_torch_fx_case(
    case: OpCase,
    *,
    float_dtype: str = "float64",
    mode: typing.Literal["lower_fx", "torch_compile"] = "lower_fx",
) -> None:
    """Execute ``case`` via ``lower_fx_to_tensor_ir`` or ``torch.compile`` and compare with eager PyTorch."""
    if case.torch_fn is None:
        return
    import generative_compiler.torch_fx  # noqa: F401
    import torch
    from generative_compiler.torch_fx import lower_fx_to_tensor_ir

    np_inputs = make_case_inputs(case, float_dtype=float_dtype)
    t_inputs = tuple(torch.as_tensor(np_inputs[s.name]) for s in case.inputs)

    ref_in = tuple(
        t.detach()
        .clone()
        .requires_grad_(case.check_grad and s.differentiable and t.is_floating_point())
        for s, t in zip(case.inputs, t_inputs, strict=True)
    )
    ref_out = case.torch_fn(*ref_in)

    if mode == "lower_fx":
        diff_names = {
            s.name
            for s, t in zip(case.inputs, t_inputs, strict=True)
            if case.check_grad and s.differentiable and t.is_floating_point()
        }
        prog, tr = lower_fx_to_tensor_ir(
            case.torch_fn,
            t_inputs,
            input_names=tuple(s.name for s in case.inputs),
            differentiable_inputs=diff_names,
            default_float_dtype=float_dtype,
        )
        feeds = {**tr.weights, **np_inputs}
        live_in = {nd.attrs["name"] for nd in prog.live_nodes if nd.op == "input"}
        got = execute(prog, {k: v for k, v in feeds.items() if k in live_in}).outputs
        if isinstance(ref_out, tuple):
            for i, ro in enumerate(ref_out):
                assert_allclose_typed(
                    got[f"out_{i}"],
                    ro.detach().numpy(),
                    rtol=case.rtol,
                    atol=case.atol,
                    err_msg=f"{case.name} (lower_fx, {float_dtype}) out_{i}",
                )
        else:
            assert_allclose_typed(
                got["out"],
                ref_out.detach().numpy(),
                rtol=case.rtol,
                atol=case.atol,
                err_msg=f"{case.name} (lower_fx, {float_dtype})",
            )
    else:
        cmp_in = tuple(
            t.detach()
            .clone()
            .requires_grad_(
                case.check_grad and s.differentiable and t.is_floating_point()
            )
            for s, t in zip(case.inputs, t_inputs, strict=True)
        )
        compiled = torch.compile(
            case.torch_fn,
            backend="generative_compiler",
            options={"default_float_dtype": float_dtype},
        )
        cmp_out = compiled(*cmp_in)
        if isinstance(ref_out, tuple):
            if case.check_grad:
                raise ValueError(
                    f"OpCase {case.name!r} sets check_grad=True with tuple output in torch_compile mode"
                )
            for i, (co, ro) in enumerate(zip(cmp_out, ref_out, strict=True)):
                assert_allclose_typed(
                    co.detach().numpy(),
                    ro.detach().numpy(),
                    rtol=case.rtol,
                    atol=case.atol,
                    err_msg=f"{case.name} (torch_compile, {float_dtype}) out_{i}",
                )
        else:
            assert_allclose_typed(
                cmp_out.detach().numpy(),
                ref_out.detach().numpy(),
                rtol=case.rtol,
                atol=case.atol,
                err_msg=f"{case.name} (torch_compile, {float_dtype})",
            )
            if case.check_grad and ref_out.requires_grad:
                ref_out.sum().backward()
                cmp_out.sum().backward()
                for s, ri, ci in zip(case.inputs, ref_in, cmp_in, strict=True):
                    if ri.grad is None:
                        assert ci.grad is None, (
                            f"Unexpected gradient for unused input {s.name!r}"
                        )
                    else:
                        assert ci.grad is not None
                        assert_allclose_typed(
                            ci.grad.numpy(),
                            ri.grad.numpy(),
                            rtol=case.rtol,
                            atol=case.atol,
                            err_msg=f"{case.name} (torch_compile grad {s.name}, {float_dtype})",
                        )


def run_jax_jaxpr_case(
    case: OpCase,
    *,
    float_dtype: str = "float64",
    compile_native: bool = False,
) -> None:
    """Execute ``case`` via ``lower_jaxpr_to_tensor_ir`` or ``compile_jax_function`` and compare with JAX."""
    if case.jax_fn is None:
        return
    import jax
    import jax.numpy as jnp
    from generative_compiler.jax_jaxpr import (
        compile_jax_function,
        lower_jaxpr_to_tensor_ir,
    )

    prev_x64 = bool(getattr(jax.config, "x64_enabled", False))
    jax.config.update("jax_enable_x64", float_dtype == "float64")
    try:
        np_inputs = make_case_inputs(case, float_dtype=float_dtype)
        j_inputs = tuple(jnp.asarray(np_inputs[s.name]) for s in case.inputs)
        ref_out = case.jax_fn(*j_inputs)

        if compile_native:
            compiled = compile_jax_function(
                case.jax_fn,
                j_inputs,
                backend="cpu",
                default_float_dtype=float_dtype,
            )
            got = compiled(*j_inputs)
            if isinstance(ref_out, tuple):
                for i, (g, r) in enumerate(zip(got, ref_out, strict=True)):
                    assert_allclose_typed(
                        g,
                        np.asarray(r),
                        rtol=case.rtol,
                        atol=case.atol,
                        err_msg=f"{case.name} (jax native, {float_dtype}) out_{i}",
                    )
            else:
                assert_allclose_typed(
                    got,
                    np.asarray(ref_out),
                    rtol=case.rtol,
                    atol=case.atol,
                    err_msg=f"{case.name} (jax native, {float_dtype})",
                )
        else:
            tr, out = lower_jaxpr_to_tensor_ir(
                case.jax_fn,
                j_inputs,
                default_float_dtype=float_dtype,
            )
            is_tup = isinstance(out, tuple)
            outs_dict = (
                {f"out_{i}": o.node for i, o in enumerate(out)}
                if is_tup
                else {"out": out.node}
            )
            prog = optimize(Program(outs_dict))
            feeds = {
                **tr.weights,
                **{f"arg_{i}": np_inputs[s.name] for i, s in enumerate(case.inputs)},
            }
            live_in = {nd.attrs["name"] for nd in prog.live_nodes if nd.op == "input"}
            res = execute(prog, {k: v for k, v in feeds.items() if k in live_in})
            if is_tup:
                for i, r in enumerate(ref_out):
                    assert_allclose_typed(
                        res.outputs[f"out_{i}"],
                        np.asarray(r),
                        rtol=case.rtol,
                        atol=case.atol,
                        err_msg=f"{case.name} (jax lower, {float_dtype}) out_{i}",
                    )
            else:
                assert_allclose_typed(
                    res.outputs["out"],
                    np.asarray(ref_out),
                    rtol=case.rtol,
                    atol=case.atol,
                    err_msg=f"{case.name} (jax lower, {float_dtype})",
                )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
