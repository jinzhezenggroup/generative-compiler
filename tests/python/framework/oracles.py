"""Cross-backend, dynamic-shape, and AD parity oracles for TensorIR programs."""

from __future__ import annotations

import typing
from pathlib import Path

import numpy as np
from generative_compiler import array_api as xp
from generative_compiler.common.cpp_adapter import CppCompilerAdapter
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.tensor import (
    Program,
    TensorSpec,
    execute,
    linearize,
    optimize,
    transpose_program,
)
from generative_compiler.tensor.cpu import NativeTensorProgram
from generative_compiler.tensor.cuda_emit import emit_cuda
from generative_compiler.tensor.cuda_plan import plan_cuda
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
from generative_compiler.tensor.dynamic_symbolic import propagate_symbolic_shapes
from generative_compiler.tensor.native_jit import compile_and_load
from generative_compiler.tensor.webgpu_emit import emit_webgpu_dynamic_bundle


def make_generic_input(
    name: str,
    shape: tuple[int, ...],
    *,
    dtype: str = "float64",
    differentiable: bool = True,
) -> xp.SymbolicArray:
    """Create a generic positional ``SymbolicArray`` input with anonymous extents."""
    from generative_compiler.array_api import namespace as _ns

    spec = TensorSpec(
        _ns._generic_indices(shape),
        dtype=dtype,
        role="input",
        differentiable=differentiable and dtype not in ("int64", "bool"),
    )
    return xp.input_array(name, spec)


_SUPPORTED_BACKENDS = frozenset(
    {
        "interpreter",
        "optimize",
        "native_cpu",
        "cpu_resident",
        "cuda_emit",
        "webgpu_emit",
    }
)


def assert_allclose_typed(
    got: typing.Any,
    expected: typing.Any,
    *,
    rtol: float | None = None,
    atol: float | None = None,
    err_msg: str = "",
) -> None:
    """Compare two array-like outputs enforcing dtype-kind and precision parity."""
    g = np.asarray(got)
    e = np.asarray(expected)
    assert g.shape == e.shape, (
        f"shape mismatch: got {g.shape}, expected {e.shape}. {err_msg}"
    )
    if e.dtype == np.bool_ or g.dtype == np.bool_:
        assert g.dtype == np.bool_ and e.dtype == np.bool_, (
            f"bool dtype mismatch: got {g.dtype}, expected {e.dtype}. {err_msg}"
        )
        np.testing.assert_array_equal(g, e, err_msg=err_msg)
        return
    if np.issubdtype(e.dtype, np.integer) or np.issubdtype(g.dtype, np.integer):
        assert np.issubdtype(g.dtype, np.integer) and np.issubdtype(
            e.dtype, np.integer
        ), f"integer dtype mismatch: got {g.dtype}, expected {e.dtype}. {err_msg}"
        np.testing.assert_array_equal(
            g.astype(np.int64), e.astype(np.int64), err_msg=err_msg
        )
        return
    assert np.iscomplexobj(g) == np.iscomplexobj(e), (
        f"real/complex dtype mismatch: got {g.dtype}, expected {e.dtype}. {err_msg}"
    )
    assert g.dtype == e.dtype, (
        f"floating precision mismatch: got {g.dtype}, expected {e.dtype}. {err_msg}"
    )
    is_f32 = e.dtype in (np.float32, np.complex64)
    eff_rtol = (1e-4 if is_f32 else 1e-11) if rtol is None else rtol
    eff_atol = (1e-4 if is_f32 else 1e-11) if atol is None else atol
    np.testing.assert_allclose(g, e, rtol=eff_rtol, atol=eff_atol, err_msg=err_msg)


def _program_feed_subset(
    prog: Program, feeds: typing.Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Keep only live input names required by ``prog``."""
    live_inputs = {nd.attrs["name"] for nd in prog.live_nodes if nd.op == "input"}
    return {k: np.asarray(v) for k, v in feeds.items() if k in live_inputs}


def assert_program_parity(
    prog: Program,
    feeds: typing.Mapping[str, np.ndarray],
    *,
    backends: typing.Sequence[str] = (
        "interpreter",
        "optimize",
        "native_cpu",
        "cpu_resident",
        "cuda_emit",
    ),
    weights: typing.Mapping[str, np.ndarray] | None = None,
    tmp_path: Path | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    target: str = "sm_80",
) -> dict[str, np.ndarray]:
    """Verify numerical parity and codegen soundness of ``prog`` across selected backends.

    Supported entries in ``backends``:
    - ``"interpreter"``: reference NumPy TensorIR interpreter on ``prog``
    - ``"optimize"``: reference interpreter on ``optimize(prog)``
    - ``"native_cpu"``: compiled C++17 ``NativeTensorProgram`` (``tensor/cpu.py``)
    - ``"cpu_resident"``: compiled CPU-resident native JIT (``compile_and_load(backend="cpu")``)
    - ``"cuda_emit"``: CUDA plan + source generation via ``emit_cuda(plan_cuda(...))``
    - ``"webgpu_emit"``: WebGPU WGSL source generation via ``emit_webgpu_dynamic_bundle(...)``
    """
    unknown = set(backends) - _SUPPORTED_BACKENDS
    if unknown:
        raise ValueError(
            f"Unsupported backend(s) in assert_program_parity: {sorted(unknown)}"
        )
    full_feeds: dict[str, np.ndarray] = {}
    if weights:
        full_feeds.update({k: np.asarray(v) for k, v in weights.items()})
    full_feeds.update({k: np.asarray(v) for k, v in feeds.items()})

    ref_res = execute(prog, _program_feed_subset(prog, full_feeds))
    ref_outputs = {k: np.asarray(v) for k, v in ref_res.outputs.items()}

    opt_prog = optimize(prog)
    if "optimize" in backends:
        opt_res = execute(opt_prog, _program_feed_subset(opt_prog, full_feeds))
        for name, ref_val in ref_outputs.items():
            assert_allclose_typed(
                opt_res.outputs[name],
                ref_val,
                rtol=rtol,
                atol=atol,
                err_msg=f"optimize parity mismatch for output {name!r}",
            )

    if "native_cpu" in backends:
        if tmp_path is None:
            raise ValueError("tmp_path is required when testing 'native_cpu'")
        native = NativeTensorProgram(
            opt_prog,
            compiler=CppCompilerAdapter(Path("c++")),
            cache=tmp_path / "native_cpu_cache",
        )
        nat_res = native.execute(_program_feed_subset(opt_prog, full_feeds))
        for name, ref_val in ref_outputs.items():
            assert_allclose_typed(
                nat_res[name],
                ref_val,
                rtol=rtol,
                atol=atol,
                err_msg=f"NativeTensorProgram parity mismatch for output {name!r}",
            )

    if "cpu_resident" in backends:
        weight_dict = dict(weights or {})
        runner = compile_and_load(
            opt_prog,
            backend="cpu",
            weight_feeds=weight_dict,
            cache_dir=str(tmp_path / "cpu_jit_cache") if tmp_path is not None else None,
        )
        dyn_feeds = {
            k: full_feeds[k]
            for k in runner.manifest["dynamic_inputs"]
            if k in full_feeds
        }
        res_jit = runner.run(dyn_feeds)
        for name, ref_val in ref_outputs.items():
            assert_allclose_typed(
                res_jit[name],
                ref_val,
                rtol=rtol,
                atol=atol,
                err_msg=f"cpu_resident JIT parity mismatch for output {name!r}",
            )

    if "cuda_emit" in backends:
        plan = plan_cuda(opt_prog, cuda_target_info(target))
        cuda_src = emit_cuda(plan)
        assert len(cuda_src) > 100 and 'extern "C"' in cuda_src

    if "webgpu_emit" in backends:
        plan = plan_cuda(opt_prog, cuda_target_info(target))
        wgsl = emit_webgpu_dynamic_bundle(plan, dynamic_axes={}, symbol_order=())
        assert len(wgsl.wgsl_source) > 50

    return ref_outputs


def assert_dynamic_parity(
    prog: Program,
    *,
    dynamic_axes: dict[str, dict[int, str | tuple[str, int]]],
    symbol_order: tuple[str, ...],
    runtime_cases: typing.Sequence[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
    index_target_symbols: dict[str, str] | None = None,
    weights: dict[str, np.ndarray] | None = None,
    emit_cuda_source: bool = True,
    run_cpu: bool = True,
    tmp_path: Path | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    target: str = "sm_80",
) -> None:
    """Verify dynamic symbolic propagation, CUDA dynamic codegen, and dynamic CPU execution.

    Each element in ``runtime_cases`` is a ``(feeds, expected_outputs)`` pair at a
    concrete runtime shape (which may differ from the trace shape).
    """
    opt_prog = optimize(prog)
    plan = plan_cuda(opt_prog, cuda_target_info(target))
    sym_shapes, _ = propagate_symbolic_shapes(
        plan,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        index_target_symbols=index_target_symbols,
    )
    assert len(sym_shapes) == len(plan.steps)

    if emit_cuda_source:
        cuda_bundle: typing.Any = compile_dynamic_program(
            opt_prog,
            backend="cuda",
            dynamic_axes=dynamic_axes,
            symbol_order=symbol_order,
            weight_feeds=dict(weights or {}),
            index_target_symbols=index_target_symbols,
            target=target,
        )
        assert cuda_bundle.manifest["symbol_order"] == list(symbol_order)
        assert len(cuda_bundle.cuda_source) > 200

    if run_cpu:
        assert len(runtime_cases) > 0, (
            "assert_dynamic_parity(run_cpu=True) requires runtime_cases"
        )
        runner = compile_and_load(
            opt_prog,
            backend="cpu",
            dynamic_axes=dynamic_axes,
            symbol_order=symbol_order,
            weight_feeds=dict(weights or {}),
            index_target_symbols=index_target_symbols,
            cache_dir=str(tmp_path / "dyn_cpu_cache") if tmp_path is not None else None,
        )
        for case_idx, (feeds, expected) in enumerate(runtime_cases):
            dyn_feeds = {
                k: np.asarray(feeds[k])
                for k in runner.manifest["dynamic_inputs"]
                if k in feeds
            }
            got = runner.run(dyn_feeds)
            for out_name, exp_val in expected.items():
                assert_allclose_typed(
                    got[out_name],
                    exp_val,
                    rtol=rtol,
                    atol=atol,
                    err_msg=f"dynamic CPU parity mismatch at case {case_idx}, output {out_name!r}",
                )


def assert_ad_parity(
    prog: Program,
    feeds: typing.Mapping[str, np.ndarray],
    *,
    output_name: str,
    diff_inputs: typing.Sequence[str],
    eps: float = 1e-6,
    check_vjp: bool = True,
    check_jvp: bool = True,
    check_hvp: bool = False,
    seed: int = 0,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> None:
    """Verify symbolic VJP, JVP, and optional 2nd-order HVP against central finite differences."""
    rng = np.random.default_rng(seed)
    base_feeds = {k: np.asarray(v) for k, v in feeds.items()}
    out_node = prog.outputs[output_name]
    out_shape = out_node.spec.shape
    out_dtype = np.dtype(out_node.spec.dtype)

    if check_vjp:
        vjp = transpose_program(
            prog,
            (output_name,),
            inputs=tuple(diff_inputs),
            allow_external_mask_where=True,
            allow_comparison_where=True,
        )
        cotangent = rng.normal(size=out_shape).astype(out_dtype)
        vjp_feeds = {**base_feeds, f"bar_{output_name}": cotangent}
        vjp_res = execute(vjp.program, _program_feed_subset(vjp.program, vjp_feeds))

        def _scalar_obj(fmap: dict[str, np.ndarray]) -> float:
            val = np.asarray(
                execute(prog, _program_feed_subset(prog, fmap)).outputs[output_name]
            )
            return float(np.sum(val.astype(np.float64) * cotangent.astype(np.float64)))

        for inp in diff_inputs:
            got_grad = np.asarray(vjp_res.outputs[f"bar_{inp}"], dtype=np.float64)
            arr = base_feeds[inp].astype(np.float64, copy=True)
            fd_grad = np.zeros_like(arr, dtype=np.float64)
            for idx in np.ndindex(arr.shape):
                f_plus = dict(base_feeds)
                f_minus = dict(base_feeds)
                a_p = arr.copy()
                a_m = arr.copy()
                a_p[idx] += eps
                a_m[idx] -= eps
                f_plus[inp] = a_p.astype(base_feeds[inp].dtype)
                f_minus[inp] = a_m.astype(base_feeds[inp].dtype)
                fd_grad[idx] = (_scalar_obj(f_plus) - _scalar_obj(f_minus)) / (
                    2.0 * eps
                )
            np.testing.assert_allclose(
                got_grad,
                fd_grad,
                rtol=rtol,
                atol=atol,
                err_msg=f"VJP finite-diff mismatch for input {inp!r}",
            )

    if check_jvp:
        jvp = linearize(
            prog,
            tuple(diff_inputs),
            outputs=(output_name,),
            allow_external_mask_where=True,
            allow_comparison_where=True,
        )
        tangents = {
            inp: rng.normal(size=base_feeds[inp].shape).astype(base_feeds[inp].dtype)
            for inp in diff_inputs
        }
        jvp_feeds = {**base_feeds, **{f"d_{k}": v for k, v in tangents.items()}}
        jvp_res = execute(jvp.program, _program_feed_subset(jvp.program, jvp_feeds))
        got_dout = np.asarray(jvp_res.outputs[f"d_{output_name}"], dtype=np.float64)

        f_plus = dict(base_feeds)
        f_minus = dict(base_feeds)
        for inp, tan in tangents.items():
            f_plus[inp] = (
                base_feeds[inp].astype(np.float64) + eps * tan.astype(np.float64)
            ).astype(base_feeds[inp].dtype)
            f_minus[inp] = (
                base_feeds[inp].astype(np.float64) - eps * tan.astype(np.float64)
            ).astype(base_feeds[inp].dtype)
        y_p = np.asarray(
            execute(prog, _program_feed_subset(prog, f_plus)).outputs[output_name],
            dtype=np.float64,
        )
        y_m = np.asarray(
            execute(prog, _program_feed_subset(prog, f_minus)).outputs[output_name],
            dtype=np.float64,
        )
        fd_dout = (y_p - y_m) / (2.0 * eps)
        np.testing.assert_allclose(
            got_dout,
            fd_dout,
            rtol=rtol,
            atol=atol,
            err_msg=f"JVP finite-diff mismatch for output {output_name!r}",
        )

    if check_hvp:
        if not check_vjp:
            raise ValueError(
                "check_hvp=True requires check_vjp=True so VJP is independently validated"
            )
        if out_shape != ():
            raise ValueError("check_hvp requires a scalar output")
        vjp = transpose_program(
            prog,
            (output_name,),
            inputs=tuple(diff_inputs),
            allow_external_mask_where=True,
            allow_comparison_where=True,
            allow_higher_order_where=True,
        )
        grad_outs = tuple(f"bar_{inp}" for inp in diff_inputs)
        hvp = linearize(
            vjp.program,
            tuple(diff_inputs),
            outputs=grad_outs,
            allow_external_mask_where=True,
            allow_comparison_where=True,
            allow_higher_order_where=True,
        )
        tangents = {
            inp: rng.normal(size=base_feeds[inp].shape).astype(base_feeds[inp].dtype)
            for inp in diff_inputs
        }
        one = np.array(1.0, dtype=out_dtype)
        hvp_feeds = {
            **base_feeds,
            f"bar_{output_name}": one,
            **{f"d_{k}": v for k, v in tangents.items()},
        }
        hvp_res = execute(hvp.program, _program_feed_subset(hvp.program, hvp_feeds))
        f_plus = {**base_feeds, f"bar_{output_name}": one}
        f_minus = {**base_feeds, f"bar_{output_name}": one}
        for inp, tan in tangents.items():
            f_plus[inp] = (
                base_feeds[inp].astype(np.float64) + eps * tan.astype(np.float64)
            ).astype(base_feeds[inp].dtype)
            f_minus[inp] = (
                base_feeds[inp].astype(np.float64) - eps * tan.astype(np.float64)
            ).astype(base_feeds[inp].dtype)
        g_p = execute(vjp.program, _program_feed_subset(vjp.program, f_plus)).outputs
        g_m = execute(vjp.program, _program_feed_subset(vjp.program, f_minus)).outputs
        for inp in diff_inputs:
            got_h = np.asarray(hvp_res.outputs[f"d_bar_{inp}"], dtype=np.float64)
            fd_h = (
                np.asarray(g_p[f"bar_{inp}"], dtype=np.float64)
                - np.asarray(g_m[f"bar_{inp}"], dtype=np.float64)
            ) / (2.0 * eps)
            np.testing.assert_allclose(
                got_h,
                fd_h,
                rtol=rtol,
                atol=atol,
                err_msg=f"HVP finite-diff mismatch for input {inp!r}",
            )
