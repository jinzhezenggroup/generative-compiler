"""Pass 6: Zero-Code-Change Automatic Acceleration for PyTorch (Torch-MD) & JAX / JAX-MD.

Intercepts unmodified user energy functions written in standard PyTorch or
JAX / JAX-MD—including naive ``O(N^2)`` all-pairs broadcast-difference formulas—
lowers them via :mod:`torch_fx` or :mod:`jax_jaxpr` into TensorIR, automatically
applies Pass 4 (``O(N^2) -> O(N)`` spatial cutoff lowering) + Pass 3 (zero-HBM
``edge_demat_fused`` CUDA/CPU AOT compilation), and returns a drop-in autograd /
``jax.grad``-compatible accelerated callable with ZERO changes to user physics code!
"""

from __future__ import annotations

import ctypes
import tempfile
import typing
import weakref
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .spatial_cutoff_lowering import (
    AllPairsCutoffMatch,
    build_spatial_cell_list_csr,
    lower_all_pairs_o_n2_to_o_n,
)


@dataclass
class _CompiledEdgeKernel:
    """Loaded native CUDA/CPU compiled edge-graph evaluator for Pass 6 wrappers."""

    rcut: float
    box: np.ndarray | None
    backend: str
    temp_dir: tempfile.TemporaryDirectory[str] | None
    manifest: dict[str, typing.Any]
    eval_np_fn: typing.Callable[[np.ndarray, np.ndarray | None], tuple[float, np.ndarray]]
    close_fn: typing.Callable[[], None] | None = None

    def close(self) -> None:
        if self.close_fn is not None:
            self.close_fn()
            self.close_fn = None


def _compile_traced_for_runtime(
    traced: typing.Any,
    spec: typing.Any,
    *,
    box: np.ndarray | float | None,
    backend: typing.Literal["auto", "cuda", "cpu"] = "auto",
    cuda_arch: str = "120",
) -> _CompiledEdgeKernel:
    """Compile a lowered ``(N, E)`` TracedMlipProgram to native CUDA ``.so`` or CPU C++."""
    box_arr = (
        None
        if box is None
        else (
            np.full(3, float(box), dtype=np.float64)
            if np.ndim(box) == 0
            else np.asarray(box, dtype=np.float64).reshape(3)
        )
    )
    edge_dt = np.dtype(
        next(
            nd.spec.dtype
            for nd in traced.program.live_nodes
            if nd.op == "input" and nd.attrs.get("name") == "edge_vec"
        )
    )

    use_cuda = backend == "cuda"
    if backend == "auto":
        import shutil

        use_cuda = shutil.which("nvcc") is not None

    if use_cuda:
        from .cuda_export import compile_mlip_cuda_bundle

        td = tempfile.TemporaryDirectory(prefix="gc_accel_")
        td_path = Path(td.name)
        prec_mode = "fp64" if edge_dt == np.float64 else "fp32"
        wt_dt = "float64" if edge_dt == np.float64 else "float32"
        art = compile_mlip_cuda_bundle(
            traced,
            spec,
            td_path / "cuda_bundle",
            model_id="gc_accel_o_n",
            precision_mode=prec_mode,
            weight_storage_dtype=wt_dt,
            cuda_archs=(cuda_arch,),
            enable_csr_edge_fusion=True,
        )
        lib = ctypes.CDLL(str(art.so_path))

        # Bind gqc_mlip_cuda_create / eval_host / destroy via ctypes for zero-dependency host calls.
        class _HostView(ctypes.Structure):
            _fields_ = [
                ("nlocal", ctypes.c_int32),
                ("nall", ctypes.c_int32),
                ("inum", ctypes.c_int32),
                ("ilist", ctypes.POINTER(ctypes.c_int32)),
                ("numneigh", ctypes.POINTER(ctypes.c_int32)),
                ("firstneigh", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
                ("neigh_mask", ctypes.c_int32),
                ("x", ctypes.POINTER(ctypes.c_double)),
                ("type", ctypes.POINTER(ctypes.c_int32)),
                ("ghost_owner", ctypes.POINTER(ctypes.c_int32)),
                ("coord_to_angstrom", ctypes.c_double),
                ("energy_from_ev", ctypes.c_double),
                ("force_from_ev_ang", ctypes.c_double),
                ("virial_from_ev", ctypes.c_double),
                ("compute_energy", ctypes.c_int32),
                ("compute_virial", ctypes.c_int32),
                ("newton_pair", ctypes.c_int32),
                ("total_charge", ctypes.c_double),
                ("spin_multiplicity", ctypes.c_double),
            ]

        lib.gqc_mlip_cuda_create.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.gqc_mlip_cuda_create.restype = ctypes.c_int32
        lib.gqc_mlip_cuda_destroy.argtypes = [ctypes.c_void_p]
        lib.gqc_mlip_cuda_eval_host.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_HostView),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.gqc_mlip_cuda_eval_host.restype = ctypes.c_int32

        handle = ctypes.c_void_p()
        rc = lib.gqc_mlip_cuda_create(str(art.weights_path).encode(), ctypes.byref(handle))
        if rc != 0:
            raise RuntimeError(f"gqc_mlip_cuda_create failed with rc={rc}")

        def _eval_cuda(pos_np: np.ndarray, box_override: np.ndarray | None) -> tuple[float, np.ndarray]:
            use_box = box_override if box_override is not None else box_arr
            pos_ext, row_ptr, col_idx, owner = build_spatial_cell_list_csr(
                pos_np, spec.rcut, box=use_box
            )
            n_loc = int(pos_np.shape[0])
            n_all = int(pos_ext.shape[0])
            numneigh = np.ascontiguousarray(np.diff(row_ptr), dtype=np.int32)
            ilist = np.arange(n_loc, dtype=np.int32)
            atypes = np.zeros(n_all, dtype=np.int32)
            # Build array of row pointers into col_idx
            base_ptr = col_idx.ctypes.data
            ptrs = (ctypes.POINTER(ctypes.c_int32) * n_loc)()
            for i in range(n_loc):
                ptrs[i] = ctypes.cast(
                    base_ptr + int(row_ptr[i]) * 4, ctypes.POINTER(ctypes.c_int32)
                )
            h_f = np.zeros((n_all, 3), dtype=np.float64)
            h_etot = ctypes.c_double(0.0)
            vw = _HostView()
            vw.nlocal = n_loc
            vw.nall = n_all
            vw.inum = n_loc
            vw.ilist = ilist.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            vw.numneigh = numneigh.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            vw.firstneigh = ptrs
            vw.neigh_mask = 0
            vw.x = pos_ext.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            vw.type = atypes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            vw.ghost_owner = owner.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            vw.compute_energy = 1
            vw.compute_virial = 0
            vw.newton_pair = 1
            rc_ev = lib.gqc_mlip_cuda_eval_host(
                handle,
                ctypes.byref(vw),
                h_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                None,
                ctypes.byref(h_etot),
                None,
            )
            if rc_ev != 0:
                raise RuntimeError(f"gqc_mlip_cuda_eval_host failed with rc={rc_ev}")
            # gqc_mlip_cuda_eval_host already folds ghost forces back onto local atoms via ghost_owner;
            # dE/dpos = -F.
            return float(h_etot.value), -h_f[:n_loc].copy()

        destroyed = [False]

        def _cleanup_cuda() -> None:
            if not destroyed[0] and handle.value:
                destroyed[0] = True
                lib.gqc_mlip_cuda_destroy(handle)
            td.cleanup()

        kern = _CompiledEdgeKernel(
            rcut=float(spec.rcut),
            box=box_arr,
            backend="cuda",
            temp_dir=td,
            manifest=dict(art.manifest),
            eval_np_fn=_eval_cuda,
            close_fn=_cleanup_cuda,
        )
        weakref.finalize(kern, _cleanup_cuda)
        return kern

    # Portable native CPU C++ compiled dynamic runner (zero GPU needed, still strict O(N)!).
    from generative_compiler.tensor.native_jit import compile_and_load

    runner = compile_and_load(
        traced.program,
        backend="cpu",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
    )

    def _eval_cpu(pos_np: np.ndarray, box_override: np.ndarray | None) -> tuple[float, np.ndarray]:
        use_box = box_override if box_override is not None else box_arr
        pos_ext, row_ptr, col_idx, owner = build_spatial_cell_list_csr(
            pos_np, spec.rcut, box=use_box
        )
        n_loc = int(pos_np.shape[0])
        n_edges = int(col_idx.size)
        if n_edges == 0:
            return 0.0, np.zeros_like(pos_np, dtype=np.float64)
        dst_idx = np.repeat(np.arange(n_loc, dtype=np.int64), np.diff(row_ptr))
        edge_vec = (pos_ext[col_idx] - pos_ext[dst_idx]).astype(edge_dt)
        res = runner.run(
            {
                "edge_vec": edge_vec,
                "dst_idx": dst_idx,
                "bar_energy": np.ones((), dtype=edge_dt),
            },
            sym_extents={"N": n_loc},
        )
        e_val = float(np.asarray(res["energy"]).reshape(-1)[0])
        eg = np.asarray(res["edge_grad"], dtype=np.float64)
        # edge_vec = pos_j - pos_i => dE/dpos_i -= eg, dE/dpos_j += eg
        grad_pos = np.zeros((n_loc, 3), dtype=np.float64)
        np.add.at(grad_pos, dst_idx, -eg)
        np.add.at(grad_pos, owner[col_idx], eg)
        return e_val, grad_pos

    return _CompiledEdgeKernel(
        rcut=float(spec.rcut),
        box=box_arr,
        backend="cpu",
        temp_dir=None,
        manifest=dict(runner.manifest),
        eval_np_fn=_eval_cpu,
    )


def accelerate_torch_md(
    energy_fn: typing.Callable[..., typing.Any],
    *,
    example_pos: typing.Any,
    box: typing.Any = None,
    rcut_hint: float | None = None,
    backend: typing.Literal["auto", "cuda", "cpu"] = "cpu",
    cuda_arch: str = "120",
) -> tuple[typing.Callable[..., typing.Any], AllPairsCutoffMatch, dict[str, typing.Any]]:
    """Zero-code-change accelerator for PyTorch ``O(N^2)`` all-pairs MD energy functions.

    Traces ``energy_fn(pos)`` via ``torch.fx`` -> TensorIR, automatically lowers
    ``O(N^2) -> O(N)`` via Pass 4 (:func:`lower_all_pairs_o_n2_to_o_n`), compiles
    to native CPU/CUDA (activating Pass 3 ``edge_demat_fused`` on CUDA), and
    returns a drop-in ``torch.autograd.Function``-backed callable supporting
    both forward energy and ``torch.autograd.grad(E, pos)`` forces!
    """
    import torch

    from generative_compiler.torch_fx.backend import lower_fx_to_tensor_ir

    ex_t = torch.as_tensor(example_pos).detach()
    if box is not None and isinstance(box, torch.Tensor):
        box_np = box.detach().cpu().numpy()
        prog, tr = lower_fx_to_tensor_ir(
            energy_fn, (ex_t, box.detach()), input_names=("pos", "box")
        )
    else:
        box_np = None if box is None else np.asarray(box, dtype=np.float64)
        prog, tr = lower_fx_to_tensor_ir(energy_fn, (ex_t,), input_names=("pos",))

    traced, spec, match = lower_all_pairs_o_n2_to_o_n(
        prog,
        weight_feeds=tr.weights,
        rcut_hint=rcut_hint,
        architecture="torch-md-auto-o-n",
    )
    if match.is_periodic != (box_np is not None):
        raise ValueError(
            f"Boundary-condition mismatch: traced function is "
            f"{'periodic' if match.is_periodic else 'open-BC'} but box={'provided' if box_np is not None else 'None'}"
        )
    kernel = _compile_traced_for_runtime(
        traced, spec, box=box_np, backend=backend, cuda_arch=cuda_arch
    )

    class _AccelEnergyFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: typing.Any, pos_t: torch.Tensor, box_t: torch.Tensor | None = None):
            if box_t is not None and box_t.requires_grad:
                raise NotImplementedError(
                    "Differentiating accelerate_torch_md energy w.r.t. box_t is not yet supported"
                )
            pos_np = pos_t.detach().cpu().numpy()
            b_ovr = None if box_t is None else box_t.detach().cpu().numpy()
            e_val, g_pos = kernel.eval_np_fn(pos_np, b_ovr)
            ctx.save_for_backward(
                torch.as_tensor(g_pos, dtype=pos_t.dtype, device=pos_t.device)
            )
            return torch.tensor(e_val, dtype=pos_t.dtype, device=pos_t.device)

        @staticmethod
        def backward(ctx: typing.Any, grad_out: torch.Tensor):
            (g_pos,) = ctx.saved_tensors
            return g_pos * grad_out, None

    def _wrapped(pos_t: torch.Tensor, box_t: torch.Tensor | None = None) -> torch.Tensor:
        return _AccelEnergyFn.apply(pos_t, box_t)

    _wrapped._gc_kernel = kernel  # keep TemporaryDirectory alive while callable lives
    return _wrapped, match, kernel.manifest


def accelerate_jax_md(
    energy_fn: typing.Callable[..., typing.Any],
    *,
    example_pos: typing.Any,
    box: typing.Any = None,
    rcut_hint: float | None = None,
    backend: typing.Literal["auto", "cuda", "cpu"] = "cpu",
    cuda_arch: str = "120",
) -> tuple[typing.Callable[..., typing.Any], AllPairsCutoffMatch, dict[str, typing.Any]]:
    """Zero-code-change accelerator for JAX / JAX-MD ``O(N^2)`` all-pairs energy functions.

    Traces ``energy_fn(pos)`` via ``jax.make_jaxpr`` -> TensorIR, automatically
    lowers ``O(N^2) -> O(N)`` via Pass 4, compiles to native CPU/CUDA (activating
    Pass 3 ``edge_demat_fused`` on CUDA), and wraps in ``@jax.custom_vjp`` so
    ``fast_fn(pos)`` and ``jax.value_and_grad(fast_fn)(pos)`` work seamlessly!
    """
    import jax
    import jax.numpy as jnp

    from generative_compiler.jax_jaxpr.lower import lower_jaxpr_to_tensor_ir
    from generative_compiler.tensor import Program, optimize

    ex_j = jnp.asarray(example_pos)
    box_np = None if box is None else np.asarray(box, dtype=np.float64)
    tr, out = lower_jaxpr_to_tensor_ir(energy_fn, (ex_j,))
    prog = optimize(Program({"out": out.node}))

    traced, spec, match = lower_all_pairs_o_n2_to_o_n(
        prog,
        weight_feeds=tr.weights,
        rcut_hint=rcut_hint,
        architecture="jax-md-auto-o-n",
    )
    if match.is_periodic != (box_np is not None):
        raise ValueError(
            f"Boundary-condition mismatch: traced function is "
            f"{'periodic' if match.is_periodic else 'open-BC'} but box={'provided' if box_np is not None else 'None'}"
        )
    kernel = _compile_traced_for_runtime(
        traced, spec, box=box_np, backend=backend, cuda_arch=cuda_arch
    )

    @jax.custom_vjp
    def _fast_energy(pos_j: typing.Any) -> typing.Any:
        def _cb(p_np: np.ndarray) -> np.ndarray:
            e_val, _ = kernel.eval_np_fn(np.asarray(p_np, dtype=np.float64), None)
            return np.asarray(e_val, dtype=pos_j.dtype)

        return jax.pure_callback(
            _cb, jax.ShapeDtypeStruct((), pos_j.dtype), pos_j
        )

    def _fwd(pos_j: typing.Any):
        def _cb_both(p_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            e_val, g_pos = kernel.eval_np_fn(np.asarray(p_np, dtype=np.float64), None)
            return np.asarray(e_val, dtype=pos_j.dtype), g_pos.astype(pos_j.dtype)

        e_out, g_out = jax.pure_callback(
            _cb_both,
            (
                jax.ShapeDtypeStruct((), pos_j.dtype),
                jax.ShapeDtypeStruct(pos_j.shape, pos_j.dtype),
            ),
            pos_j,
        )
        return e_out, g_out

    def _bwd(g_out: typing.Any, bar_e: typing.Any):
        return (g_out * bar_e,)

    _fast_energy.defvjp(_fwd, _bwd)
    _fast_energy._gc_kernel = kernel
    return _fast_energy, match, kernel.manifest


__all__ = [
    "accelerate_jax_md",
    "accelerate_torch_md",
]
