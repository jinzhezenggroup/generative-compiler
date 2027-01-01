"""Structured control-flow combinators (``ScanProgram``, ``WhileLoopProgram``) with √T checkpointed AD.

Composes immutable flat-SSA TensorIR :class:`~generative_compiler.tensor.program.Program`
bodies into:

1. **Structured Scan** (:class:`ScanProgram`):
   ``(carry_{t+1}, ys[t]) = body(carry_t, xs[t], params)`` for ``t = 0 .. T - 1``
   with:
   - Reference or native compiled CPU/CUDA execution (:func:`execute_scan`,
     :func:`compile_scan`);
   - Forward-mode tangent propagation (:func:`jvp_scan`);
   - Reverse-mode AD with **O(sqrt(T)) activation checkpointing**
     (:func:`vjp_scan`), storing only periodic carry checkpoints and
     rematerializing intra-chunk steps during the backward sweep so long
     ODE / MD / FDTD / financial-path trajectories do not exhaust memory.
2. **Bounded While-Loop** (:class:`WhileLoopProgram`):
   ``while cond(carry, params) and step < max_steps: carry = body(carry, params)``
   with reference or native compiled execution (:func:`execute_while`) and
   checkpointed reverse-mode AD through the executed trajectory (:func:`vjp_while`).
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass, replace

import numpy as np

from .ad_program import TANGENT_PREFIX, _rebuild, linearize, transpose_program
from .interpreter import execute
from .ir import input_tensor
from .native_jit import CompiledDynamicProgram, compile_and_load
from .optimize import optimize

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from .program import Program


def _enable_diff(program: Program, names: typing.AbstractSet[str]) -> Program:
    repl = {}
    for nd in program.nodes:
        if nd.op == "input":
            want = nd.attrs["name"] in names
            if nd.spec.differentiable != want:
                repl[nd] = input_tensor(
                    nd.attrs["name"], replace(nd.spec, differentiable=want)
                )
    return _rebuild(program, repl) if repl else program


@dataclass(frozen=True)
class ScanProgram:
    """Structured scan over a pure TensorIR ``body`` program.

    Attributes:
        body: Step program mapping ``carry_inputs + xs_inputs + param_inputs``
            to ``carry_outputs + ys_outputs``.
        carry_inputs: Ordered input names representing the loop carry state.
        carry_outputs: Ordered output names matching ``carry_inputs`` one-to-one.
        xs_inputs: Ordered input names sliced along axis 0 at each step ``t``.
        ys_outputs: Ordered output names stacked along axis 0 across all steps.
        param_inputs: Invariant parameter/input names shared across all steps.
    """

    body: Program
    carry_inputs: tuple[str, ...]
    carry_outputs: tuple[str, ...]
    xs_inputs: tuple[str, ...] = ()
    ys_outputs: tuple[str, ...] = ()
    param_inputs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.carry_inputs) != len(self.carry_outputs) or not self.carry_inputs:
            raise ValueError(
                "ScanProgram requires non-empty 1-to-1 carry_inputs/carry_outputs"
            )
        live_in = {
            nd.attrs["name"]: nd.spec for nd in self.body.live_nodes if nd.op == "input"
        }
        for ci, co in zip(self.carry_inputs, self.carry_outputs, strict=True):
            if co not in self.body.outputs:
                raise ValueError(f"missing carry output {co!r} in scan body")
            if ci in live_in and live_in[ci].shape != self.body.outputs[co].spec.shape:
                raise ValueError(
                    f"scan carry shape mismatch between {ci!r} {live_in[ci].shape} "
                    f"and {co!r} {self.body.outputs[co].spec.shape}"
                )
        for yo in self.ys_outputs:
            if yo not in self.body.outputs:
                raise ValueError(f"missing scan output {yo!r} in scan body")


@dataclass(frozen=True)
class ScanExecutionResult:
    """Result of executing a :class:`ScanProgram`."""

    final_carry: dict[str, np.ndarray]
    ys: dict[str, np.ndarray]
    steps: int


@dataclass(frozen=True)
class ScanVJPResult:
    """Result of checkpointed reverse-mode AD through a :class:`ScanProgram`."""

    final_carry: dict[str, np.ndarray]
    ys: dict[str, np.ndarray]
    grad_init_carry: dict[str, np.ndarray]
    grad_xs: dict[str, np.ndarray]
    grad_params: dict[str, np.ndarray]
    checkpoints_stored: int
    recomputed_steps: int


class CompiledScan:
    """Native compiled CPU/CUDA runner for a :class:`ScanProgram`."""

    def __init__(
        self,
        scan: ScanProgram,
        runner: CompiledDynamicProgram,
    ) -> None:
        self.scan = scan
        self.runner = runner

    def __call__(
        self,
        init_carry: Mapping[str, typing.Any],
        xs: Mapping[str, typing.Any] | None = None,
        params: Mapping[str, typing.Any] | None = None,
        *,
        length: int | None = None,
    ) -> ScanExecutionResult:
        return _run_scan_impl(
            self.scan,
            init_carry,
            xs or {},
            params or {},
            length=length,
            eval_fn=lambda feeds: self.runner.run(feeds),
        )

    def close(self) -> None:
        self.runner.close()


def _infer_scan_length(
    scan: ScanProgram, xs: Mapping[str, np.ndarray], length: int | None
) -> int:
    inferred = length
    for nm in scan.xs_inputs:
        if nm not in xs:
            raise KeyError(f"Missing scan sequence input {nm!r}")
        n_t = int(xs[nm].shape[0])
        if inferred is None:
            inferred = n_t
        elif inferred != n_t:
            raise ValueError(
                f"Scan sequence input {nm!r} has length {n_t}, expected {inferred}"
            )
    if inferred is None or inferred < 0:
        raise ValueError(
            "Scan length must be provided explicitly when xs_inputs is empty"
        )
    return inferred


def _run_scan_impl(
    scan: ScanProgram,
    init_carry: Mapping[str, typing.Any],
    xs: Mapping[str, typing.Any],
    params: Mapping[str, typing.Any],
    *,
    length: int | None,
    eval_fn: typing.Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]],
) -> ScanExecutionResult:
    xs_arr = {nm: np.asarray(xs[nm]) for nm in scan.xs_inputs}
    T = _infer_scan_length(scan, xs_arr, length)
    carry = {nm: np.asarray(init_carry[nm]).copy() for nm in scan.carry_inputs}
    param_arr = {nm: np.asarray(params[nm]) for nm in scan.param_inputs if nm in params}
    live_in = {nd.attrs["name"] for nd in scan.body.live_nodes if nd.op == "input"}

    ys_lists: dict[str, list[np.ndarray]] = {nm: [] for nm in scan.ys_outputs}
    for t in range(T):
        feeds: dict[str, np.ndarray] = {}
        for nm in scan.carry_inputs:
            if nm in live_in:
                feeds[nm] = carry[nm]
        for nm in scan.xs_inputs:
            if nm in live_in:
                feeds[nm] = xs_arr[nm][t]
        for nm, val in param_arr.items():
            if nm in live_in:
                feeds[nm] = val
        step_out = eval_fn(feeds)
        carry = {
            ci: np.asarray(step_out[co])
            for ci, co in zip(scan.carry_inputs, scan.carry_outputs, strict=True)
        }
        for yo in scan.ys_outputs:
            ys_lists[yo].append(np.asarray(step_out[yo]))

    ys_stacked: dict[str, np.ndarray] = {}
    for yo in scan.ys_outputs:
        if T == 0:
            spec = scan.body.outputs[yo].spec
            ys_stacked[yo] = np.empty((0, *spec.shape), dtype=np.dtype(spec.dtype))
        else:
            ys_stacked[yo] = np.stack(ys_lists[yo], axis=0)
    return ScanExecutionResult(final_carry=carry, ys=ys_stacked, steps=T)


def execute_scan(
    scan: ScanProgram,
    init_carry: Mapping[str, typing.Any],
    xs: Mapping[str, typing.Any] | None = None,
    params: Mapping[str, typing.Any] | None = None,
    *,
    length: int | None = None,
) -> ScanExecutionResult:
    """Execute ``scan`` using the reference TensorIR interpreter."""
    return _run_scan_impl(
        scan,
        init_carry,
        xs or {},
        params or {},
        length=length,
        eval_fn=lambda feeds: execute(scan.body, feeds).outputs,
    )


def compile_scan(
    scan: ScanProgram,
    *,
    backend: typing.Literal["cpu", "cuda"] = "cpu",
    target: str = "sm_80",
    cache_dir: str | None = None,
) -> CompiledScan:
    """Compile ``scan.body`` once to native CPU/CUDA and return a :class:`CompiledScan`."""
    runner = compile_and_load(
        optimize(scan.body),
        backend=backend,
        target=target,
        cache_dir=cache_dir,
    )
    return CompiledScan(scan, runner)


def jvp_scan(
    scan: ScanProgram,
    init_carry: Mapping[str, typing.Any],
    tangents_init_carry: Mapping[str, typing.Any],
    xs: Mapping[str, typing.Any] | None = None,
    tangents_xs: Mapping[str, typing.Any] | None = None,
    params: Mapping[str, typing.Any] | None = None,
    tangents_params: Mapping[str, typing.Any] | None = None,
    *,
    length: int | None = None,
) -> tuple[ScanExecutionResult, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Forward-mode JVP through ``scan`` via pure IR ``linearize(scan.body)``."""
    xs_d = {nm: np.asarray((xs or {})[nm]) for nm in scan.xs_inputs}
    T = _infer_scan_length(scan, xs_d, length)
    live_in = {
        nd.attrs["name"]: nd.spec for nd in scan.body.live_nodes if nd.op == "input"
    }
    diff_names = tuple(
        nm
        for nm in (*scan.carry_inputs, *scan.xs_inputs, *scan.param_inputs)
        if nm in live_in
        and live_in[nm].dtype in ("float32", "float64", "complex64", "complex128")
    )
    diff_body = _enable_diff(scan.body, set(diff_names))
    diff_outs = tuple(
        o
        for o in dict.fromkeys((*scan.carry_outputs, *scan.ys_outputs))
        if scan.body.outputs[o].spec.dtype
        in ("float32", "float64", "complex64", "complex128")
    )
    lin = linearize(
        diff_body,
        diff_names,
        outputs=diff_outs,
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    jvp_prog = optimize(lin.program)

    carry = {nm: np.asarray(init_carry[nm]).copy() for nm in scan.carry_inputs}
    d_carry = {
        nm: (
            np.asarray(tangents_init_carry[nm]).copy()
            if nm in tangents_init_carry
            else np.zeros_like(carry[nm])
        )
        for nm in scan.carry_inputs
    }
    param_arr = {
        nm: np.asarray((params or {})[nm])
        for nm in scan.param_inputs
        if nm in (params or {})
    }
    d_param = {
        nm: (
            np.asarray((tangents_params or {})[nm])
            if nm in (tangents_params or {})
            else np.zeros_like(param_arr[nm])
        )
        for nm in param_arr
    }
    d_xs = {
        nm: (
            np.asarray((tangents_xs or {})[nm])
            if nm in (tangents_xs or {})
            else np.zeros_like(xs_d[nm])
        )
        for nm in scan.xs_inputs
    }

    jvp_live_in = {nd.attrs["name"] for nd in jvp_prog.live_nodes if nd.op == "input"}
    ys_list: dict[str, list[np.ndarray]] = {nm: [] for nm in scan.ys_outputs}
    dys_list: dict[str, list[np.ndarray]] = {nm: [] for nm in scan.ys_outputs}

    for t in range(T):
        step_feeds: dict[str, np.ndarray] = {}
        for nm in scan.carry_inputs:
            if nm in live_in:
                step_feeds[nm] = carry[nm]
        for nm in scan.xs_inputs:
            if nm in live_in:
                step_feeds[nm] = xs_d[nm][t]
        for nm, val in param_arr.items():
            if nm in live_in:
                step_feeds[nm] = val
        primal = execute(scan.body, step_feeds).outputs

        tan_feeds = {k: v for k, v in step_feeds.items() if k in jvp_live_in}
        for nm in scan.carry_inputs:
            tn = f"{TANGENT_PREFIX}{nm}"
            if tn in jvp_live_in:
                tan_feeds[tn] = d_carry[nm]
        for nm in scan.xs_inputs:
            tn = f"{TANGENT_PREFIX}{nm}"
            if tn in jvp_live_in:
                tan_feeds[tn] = d_xs[nm][t]
        for nm, val in d_param.items():
            tn = f"{TANGENT_PREFIX}{nm}"
            if tn in jvp_live_in:
                tan_feeds[tn] = val
        tang = execute(jvp_prog, tan_feeds).outputs

        carry = {
            ci: np.asarray(primal[co])
            for ci, co in zip(scan.carry_inputs, scan.carry_outputs, strict=True)
        }
        d_carry = {
            ci: (
                np.asarray(tang[f"{TANGENT_PREFIX}{co}"])
                if f"{TANGENT_PREFIX}{co}" in tang
                else np.zeros_like(carry[ci])
            )
            for ci, co in zip(scan.carry_inputs, scan.carry_outputs, strict=True)
        }
        for yo in scan.ys_outputs:
            ys_list[yo].append(np.asarray(primal[yo]))
            dys_list[yo].append(
                np.asarray(tang[f"{TANGENT_PREFIX}{yo}"])
                if f"{TANGENT_PREFIX}{yo}" in tang
                else np.zeros_like(primal[yo])
            )

    ys_out = {
        yo: (
            np.stack(ys_list[yo], axis=0)
            if T > 0
            else np.empty(
                (0, *scan.body.outputs[yo].spec.shape),
                dtype=np.dtype(scan.body.outputs[yo].spec.dtype),
            )
        )
        for yo in scan.ys_outputs
    }
    dys_out = {
        yo: (
            np.stack(dys_list[yo], axis=0)
            if T > 0
            else np.empty(
                (0, *scan.body.outputs[yo].spec.shape),
                dtype=np.dtype(scan.body.outputs[yo].spec.dtype),
            )
        )
        for yo in scan.ys_outputs
    }
    return ScanExecutionResult(final_carry=carry, ys=ys_out, steps=T), d_carry, dys_out


def vjp_scan(
    scan: ScanProgram,
    init_carry: Mapping[str, typing.Any],
    cotangents_final_carry: Mapping[str, typing.Any] | None = None,
    xs: Mapping[str, typing.Any] | None = None,
    cotangents_ys: Mapping[str, typing.Any] | None = None,
    params: Mapping[str, typing.Any] | None = None,
    *,
    length: int | None = None,
    checkpoint_every: int | None = None,
    backend: typing.Literal["interpreter", "cpu", "cuda"] = "interpreter",
    target: str = "sm_80",
    cache_dir: str | None = None,
) -> ScanVJPResult:
    """Reverse-mode AD through ``scan`` with O(sqrt(T)) activation checkpointing.

    During the forward pass, only carry states at ``t % checkpoint_every == 0``
    are retained in memory. During the reverse pass, each chunk
    ``[c, min(c + checkpoint_every, T))`` is recomputed forward from its stored
    checkpoint carry before stepping the compiled TensorIR VJP backward.
    """
    xs_d = {nm: np.asarray((xs or {})[nm]) for nm in scan.xs_inputs}
    T = _infer_scan_length(scan, xs_d, length)
    stride = (
        max(1, int(math.isqrt(T)))
        if checkpoint_every is None
        else max(1, int(checkpoint_every))
    )

    live_in = {
        nd.attrs["name"]: nd.spec for nd in scan.body.live_nodes if nd.op == "input"
    }
    diff_names = tuple(
        nm
        for nm in (*scan.carry_inputs, *scan.xs_inputs, *scan.param_inputs)
        if nm in live_in
        and live_in[nm].dtype in ("float32", "float64", "complex64", "complex128")
    )
    diff_body = _enable_diff(scan.body, set(diff_names))
    diff_outs = tuple(
        o
        for o in dict.fromkeys((*scan.carry_outputs, *scan.ys_outputs))
        if scan.body.outputs[o].spec.dtype
        in ("float32", "float64", "complex64", "complex128")
    )
    vjp_res = transpose_program(
        diff_body,
        diff_outs,
        inputs=diff_names,
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    bwd_prog = optimize(vjp_res.program)
    seed_for_out = {orig: seed for seed, orig in vjp_res.input_map.items()}
    grad_for_in = {orig: gname for gname, orig in vjp_res.output_map.items()}
    bwd_live_in = {nd.attrs["name"] for nd in bwd_prog.live_nodes if nd.op == "input"}

    fwd_runner: CompiledDynamicProgram | None = None
    bwd_runner: CompiledDynamicProgram | None = None
    if backend in ("cpu", "cuda"):
        fwd_runner = compile_and_load(
            optimize(scan.body), backend=backend, target=target, cache_dir=cache_dir
        )
        bwd_runner = compile_and_load(
            bwd_prog, backend=backend, target=target, cache_dir=cache_dir
        )

    def _eval_fwd(feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if fwd_runner is not None:
            return fwd_runner.run(feeds)
        return execute(scan.body, feeds).outputs

    def _eval_bwd(feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if bwd_runner is not None:
            return bwd_runner.run(feeds)
        return execute(bwd_prog, feeds).outputs

    try:
        param_arr = {
            nm: np.asarray((params or {})[nm])
            for nm in scan.param_inputs
            if nm in (params or {})
        }
        carry = {nm: np.asarray(init_carry[nm]).copy() for nm in scan.carry_inputs}
        checkpoints: dict[int, dict[str, np.ndarray]] = {}
        ys_list: dict[str, list[np.ndarray]] = {nm: [] for nm in scan.ys_outputs}

        # Forward pass storing only periodic carry checkpoints (O(T / stride)).
        for t in range(T):
            if t % stride == 0:
                checkpoints[t] = {k: v.copy() for k, v in carry.items()}
            feeds = {
                **{nm: carry[nm] for nm in scan.carry_inputs if nm in live_in},
                **{nm: xs_d[nm][t] for nm in scan.xs_inputs if nm in live_in},
                **{nm: val for nm, val in param_arr.items() if nm in live_in},
            }
            step_out = _eval_fwd(feeds)
            carry = {
                ci: np.asarray(step_out[co])
                for ci, co in zip(scan.carry_inputs, scan.carry_outputs, strict=True)
            }
            for yo in scan.ys_outputs:
                ys_list[yo].append(np.asarray(step_out[yo]))

        ys_out = {
            yo: (
                np.stack(ys_list[yo], axis=0)
                if T > 0
                else np.empty(
                    (0, *scan.body.outputs[yo].spec.shape),
                    dtype=np.dtype(scan.body.outputs[yo].spec.dtype),
                )
            )
            for yo in scan.ys_outputs
        }

        # Initialize reverse cotangents
        bar_carry = {
            ci: (
                np.asarray((cotangents_final_carry or {})[ci]).copy()
                if ci in (cotangents_final_carry or {})
                else np.zeros_like(carry[ci])
            )
            for ci in scan.carry_inputs
        }
        bar_ys = {
            yo: (
                np.asarray((cotangents_ys or {})[yo])
                if yo in (cotangents_ys or {})
                else np.zeros_like(ys_out[yo])
            )
            for yo in scan.ys_outputs
        }
        grad_xs = {nm: np.zeros_like(xs_d[nm]) for nm in scan.xs_inputs}
        grad_params = {nm: np.zeros_like(val) for nm, val in param_arr.items()}
        recomputed_steps = 0

        # Backward sweep chunk-by-chunk from stored checkpoints.
        chunk_starts = sorted(checkpoints.keys(), reverse=True)
        for c_start in chunk_starts:
            c_end = min(c_start + stride, T)
            # Recompute local carry states inside this chunk [c_start, c_end).
            local_carries: list[dict[str, np.ndarray]] = []
            cur = {k: v.copy() for k, v in checkpoints[c_start].items()}
            for t in range(c_start, c_end):
                local_carries.append(cur)
                if t + 1 < c_end:
                    feeds = {
                        **{nm: cur[nm] for nm in scan.carry_inputs if nm in live_in},
                        **{nm: xs_d[nm][t] for nm in scan.xs_inputs if nm in live_in},
                        **{nm: val for nm, val in param_arr.items() if nm in live_in},
                    }
                    step_out = _eval_fwd(feeds)
                    recomputed_steps += 1
                    cur = {
                        ci: np.asarray(step_out[co])
                        for ci, co in zip(
                            scan.carry_inputs, scan.carry_outputs, strict=True
                        )
                    }

            for offset in range(c_end - c_start - 1, -1, -1):
                t = c_start + offset
                step_carry = local_carries[offset]
                bwd_feeds: dict[str, np.ndarray] = {}
                for nm in scan.carry_inputs:
                    if nm in bwd_live_in:
                        bwd_feeds[nm] = step_carry[nm]
                for nm in scan.xs_inputs:
                    if nm in bwd_live_in:
                        bwd_feeds[nm] = xs_d[nm][t]
                for nm, val in param_arr.items():
                    if nm in bwd_live_in:
                        bwd_feeds[nm] = val
                for ci, co in zip(scan.carry_inputs, scan.carry_outputs, strict=True):
                    sn = seed_for_out.get(co)
                    if sn is not None and sn in bwd_live_in:
                        val = bar_carry[ci]
                        bwd_feeds[sn] = bwd_feeds[sn] + val if sn in bwd_feeds else val
                for yo in scan.ys_outputs:
                    sn = seed_for_out.get(yo)
                    if sn is not None and sn in bwd_live_in:
                        val = bar_ys[yo][t]
                        bwd_feeds[sn] = bwd_feeds[sn] + val if sn in bwd_feeds else val
                grads = _eval_bwd(bwd_feeds)

                next_bar_carry: dict[str, np.ndarray] = {}
                for ci in scan.carry_inputs:
                    if ci in grad_for_in:
                        next_bar_carry[ci] = np.asarray(grads[grad_for_in[ci]])
                    else:
                        next_bar_carry[ci] = np.zeros_like(bar_carry[ci])
                bar_carry = next_bar_carry
                for nm in scan.xs_inputs:
                    if nm in grad_for_in:
                        grad_xs[nm][t] = np.asarray(grads[grad_for_in[nm]])
                for nm in grad_params:
                    if nm in grad_for_in:
                        grad_params[nm] = grad_params[nm] + np.asarray(
                            grads[grad_for_in[nm]]
                        )

        return ScanVJPResult(
            final_carry=carry,
            ys=ys_out,
            grad_init_carry=bar_carry,
            grad_xs=grad_xs,
            grad_params=grad_params,
            checkpoints_stored=len(checkpoints),
            recomputed_steps=recomputed_steps,
        )
    finally:
        if fwd_runner is not None:
            fwd_runner.close()
        if bwd_runner is not None:
            bwd_runner.close()


@dataclass(frozen=True)
class WhileLoopProgram:
    """Bounded structured while-loop over TensorIR ``cond`` and ``body`` programs."""

    cond: Program
    body: Program
    carry_inputs: tuple[str, ...]
    carry_outputs: tuple[str, ...]
    param_inputs: tuple[str, ...] = ()
    cond_output: str = "cond"
    max_steps: int = 1024

    def __post_init__(self) -> None:
        if self.max_steps < 0:
            raise ValueError("WhileLoopProgram max_steps must be non-negative")
        if self.cond_output not in self.cond.outputs:
            raise ValueError(
                f"missing cond_output {self.cond_output!r} in cond program"
            )
        if len(self.carry_inputs) != len(self.carry_outputs) or not self.carry_inputs:
            raise ValueError(
                "WhileLoopProgram requires non-empty 1-to-1 carry_inputs/carry_outputs"
            )


@dataclass(frozen=True)
class WhileExecutionResult:
    """Result of executing a :class:`WhileLoopProgram`."""

    final_carry: dict[str, np.ndarray]
    steps: int
    converged: bool


def execute_while(
    loop: WhileLoopProgram,
    init_carry: Mapping[str, typing.Any],
    params: Mapping[str, typing.Any] | None = None,
    *,
    backend: typing.Literal["interpreter", "cpu", "cuda"] = "interpreter",
    target: str = "sm_80",
    cache_dir: str | None = None,
) -> WhileExecutionResult:
    """Execute a bounded :class:`WhileLoopProgram` via interpreter or native CPU/CUDA."""
    cond_in = {nd.attrs["name"] for nd in loop.cond.live_nodes if nd.op == "input"}
    body_in = {nd.attrs["name"] for nd in loop.body.live_nodes if nd.op == "input"}
    param_arr = {
        nm: np.asarray((params or {})[nm])
        for nm in loop.param_inputs
        if nm in (params or {})
    }
    carry = {nm: np.asarray(init_carry[nm]).copy() for nm in loop.carry_inputs}

    cond_runner: CompiledDynamicProgram | None = None
    body_runner: CompiledDynamicProgram | None = None
    if backend in ("cpu", "cuda"):
        cond_runner = compile_and_load(
            optimize(loop.cond), backend=backend, target=target, cache_dir=cache_dir
        )
        body_runner = compile_and_load(
            optimize(loop.body), backend=backend, target=target, cache_dir=cache_dir
        )
    try:
        steps = 0
        converged = False
        while steps < loop.max_steps:
            c_feeds = {
                **{nm: carry[nm] for nm in loop.carry_inputs if nm in cond_in},
                **{nm: val for nm, val in param_arr.items() if nm in cond_in},
            }
            c_val = (
                cond_runner.run(c_feeds)[loop.cond_output]
                if cond_runner is not None
                else execute(loop.cond, c_feeds).outputs[loop.cond_output]
            )
            if not bool(np.asarray(c_val).item()):
                converged = True
                break
            b_feeds = {
                **{nm: carry[nm] for nm in loop.carry_inputs if nm in body_in},
                **{nm: val for nm, val in param_arr.items() if nm in body_in},
            }
            b_out = (
                body_runner.run(b_feeds)
                if body_runner is not None
                else execute(loop.body, b_feeds).outputs
            )
            carry = {
                ci: np.asarray(b_out[co])
                for ci, co in zip(loop.carry_inputs, loop.carry_outputs, strict=True)
            }
            steps += 1
        return WhileExecutionResult(final_carry=carry, steps=steps, converged=converged)
    finally:
        if cond_runner is not None:
            cond_runner.close()
        if body_runner is not None:
            body_runner.close()


def vjp_while(
    loop: WhileLoopProgram,
    init_carry: Mapping[str, typing.Any],
    cotangents_final_carry: Mapping[str, typing.Any],
    params: Mapping[str, typing.Any] | None = None,
    *,
    checkpoint_every: int | None = None,
    backend: typing.Literal["interpreter", "cpu", "cuda"] = "interpreter",
    target: str = "sm_80",
    cache_dir: str | None = None,
) -> tuple[WhileExecutionResult, ScanVJPResult]:
    """Checkpointed reverse-mode AD through the executed steps of a :class:`WhileLoopProgram`."""
    fwd = execute_while(
        loop, init_carry, params, backend=backend, target=target, cache_dir=cache_dir
    )
    scan_view = ScanProgram(
        body=loop.body,
        carry_inputs=loop.carry_inputs,
        carry_outputs=loop.carry_outputs,
        param_inputs=loop.param_inputs,
    )
    vjp_res = vjp_scan(
        scan_view,
        init_carry,
        cotangents_final_carry=cotangents_final_carry,
        params=params,
        length=fwd.steps,
        checkpoint_every=checkpoint_every,
        backend=backend,
        target=target,
        cache_dir=cache_dir,
    )
    return fwd, vjp_res


__all__ = [
    "CompiledScan",
    "ScanExecutionResult",
    "ScanProgram",
    "ScanVJPResult",
    "WhileExecutionResult",
    "WhileLoopProgram",
    "compile_scan",
    "execute_scan",
    "execute_while",
    "jvp_scan",
    "vjp_scan",
    "vjp_while",
]
