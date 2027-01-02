"""Generic FX hybrid partitioner for graphs mixing Core ATen ops and external ops.

Partitions any PyTorch FX ``GraphModule`` (including graphs containing arbitrary
custom ``torch.ops.*`` CUDA/Triton kernels, opaque extensions, or unsupported ATen
ops) into:

1. **External ops**: executed natively in PyTorch on the active device/stream.
2. **Maximal dependency-closed pure Core ATen clusters**: extracted into clean
   sub-``GraphModule``s preserving symbolic dynamic shapes (``SymInt``) and
   ``get_attr`` weights, lowered directly into TensorIR, and compiled into native
   CPU/CUDA ``CompiledDynamicProgram`` bundles running zero-copy on the same
   CUDA stream.

Because every compiled cluster launches asynchronously on
``torch.cuda.current_stream()`` with zero host synchronization, the entire
hybrid schedule (native compiled clusters + external CUDA/Triton ops) captures
cleanly into a single ``torch.cuda.CUDAGraph``.
"""

from __future__ import annotations

import operator
import typing
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from ..tensor import Program, optimize

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

    from ..array_api.array import SymbolicArray


# Functional Core ATen ops supported by ``CoreAtenFxLowerer`` that are safe to
# place inside a pure functional TensorIR cluster (excludes in-place mutating
# ops ending in ``_`` so runtime buffer aliasing across boundaries is never
# violated, and handles dynamic-axis restrictions explicitly in
# ``_is_gc_lowerable_node``).
_PURE_LOWERABLE_ATEN_OPS: frozenset[str] = frozenset(
    {
        "aten._conj.default",
        "aten._fft_c2c.default",
        "aten._fft_c2r.default",
        "aten._fft_r2c.default",
        "aten._to_copy.default",
        "aten._unsafe_view.default",
        "aten.abs.default",
        "aten.add.Scalar",
        "aten.add.Tensor",
        "aten.addmm.default",
        "aten.alias.default",
        "aten.arange.default",
        "aten.arange.start",
        "aten.arange.start_step",
        "aten.asinh.default",
        "aten.atan2.default",
        "aten.bitwise_and.Tensor",
        "aten.bitwise_not.default",
        "aten.bitwise_or.Tensor",
        "aten.bmm.default",
        "aten.cat.default",
        "aten.clamp.Tensor",
        "aten.clamp.default",
        "aten.clone.default",
        "aten.complex.default",
        "aten.conj_physical.default",
        "aten.constant_pad_nd.default",
        "aten.convolution.default",
        "aten.copy.default",
        "aten.cos.default",
        "aten.cosh.default",
        "aten.cumsum.default",
        "aten.detach.default",
        "aten.div.Scalar",
        "aten.div.Tensor",
        "aten.embedding.default",
        "aten.empty.memory_format",
        "aten.eq.Scalar",
        "aten.eq.Tensor",
        "aten.erf.default",
        "aten.erfc.default",
        "aten.exp.default",
        "aten.expand.default",
        "aten.expand_copy.default",
        "aten.expm1.default",
        "aten.floor.default",
        "aten.full.default",
        "aten.full_like.default",
        "aten.gather.default",
        "aten.ge.Scalar",
        "aten.ge.Tensor",
        "aten.gt.Scalar",
        "aten.gt.Tensor",
        "aten.imag.default",
        "aten.index.Tensor",
        "aten.index_add.default",
        "aten.index_put.default",
        "aten.index_select.default",
        "aten.le.Scalar",
        "aten.le.Tensor",
        "aten.lift_fresh_copy.default",
        "aten.linalg_vector_norm.default",
        "aten.log.default",
        "aten.log1p.default",
        "aten.logaddexp.default",
        "aten.logical_and.default",
        "aten.logical_not.default",
        "aten.logical_or.default",
        "aten.lt.Scalar",
        "aten.lt.Tensor",
        "aten.maximum.default",
        "aten.masked_fill.Scalar",
        "aten.mean.dim",
        "aten.minimum.default",
        "aten.mm.default",
        "aten.mul.Scalar",
        "aten.mul.Tensor",
        "aten.ne.Scalar",
        "aten.ne.Tensor",
        "aten.neg.default",
        "aten.new_empty.default",
        "aten.new_full.default",
        "aten.new_ones.default",
        "aten.new_zeros.default",
        "aten.ones.default",
        "aten.ones_like.default",
        "aten.permute.default",
        "aten.pow.Tensor_Scalar",
        "aten.pow.Tensor_Tensor",
        "aten.real.default",
        "aten.reciprocal.default",
        "aten.relu.default",
        "aten.remainder.Scalar",
        "aten.remainder.Tensor",
        "aten.repeat.default",
        "aten.reshape.default",
        "aten.round.default",
        "aten.rsqrt.default",
        "aten.rsub.Scalar",
        "aten.scalar_tensor.default",
        "aten.scatter_add.default",
        "aten.scatter_reduce.two",
        "aten.select.int",
        "aten.select_backward.default",
        "aten.sigmoid.default",
        "aten.sigmoid_backward.default",
        "aten.silu.default",
        "aten.silu_backward.default",
        "aten.sin.default",
        "aten.sinh.default",
        "aten.slice.Tensor",
        "aten.slice_backward.default",
        "aten.slice_scatter.default",
        "aten.softplus.default",
        "aten.split.Tensor",
        "aten.split_with_sizes.default",
        "aten.sqrt.default",
        "aten.squeeze.default",
        "aten.squeeze.dim",
        "aten.squeeze.dims",
        "aten.stack.default",
        "aten.sub.Scalar",
        "aten.sub.Tensor",
        "aten.sum.default",
        "aten.sum.dim_IntList",
        "aten.sym_numel.default",
        "aten.sym_size.int",
        "aten.t.default",
        "aten.tan.default",
        "aten.tanh.default",
        "aten.tanh_backward.default",
        "aten.transpose.int",
        "aten.unbind.int",
        "aten.unsqueeze.default",
        "aten.view.default",
        "aten.view_as_complex.default",
        "aten.view_as_real.default",
        "aten.where.self",
        "aten.zeros.default",
        "aten.zeros_like.default",
    }
)

# In-place ATen ops that can be safely lowered functionally inside a GC cluster
# when their mutated receiver is a freshly allocated single-owner intermediate
# (never a placeholder, get_attr, view, or multi-reader tensor).
_SINGLE_OWNER_INPLACE_OPS: frozenset[str] = frozenset(
    {
        "aten.add_.Tensor",
        "aten.index_add_.default",
        "aten.logical_and_.default",
        "aten.masked_fill_.Scalar",
    }
)

# Compute-heavy ops that justify compiling even a small cluster (< min_cluster_ops).
_HEAVY_COMPUTE_OPS: frozenset[str] = frozenset(
    {
        "aten.addmm.default",
        "aten.bmm.default",
        "aten.convolution.default",
        "aten.index_add.default",
        "aten.index_add_.default",
        "aten.mm.default",
        "aten.scatter_add.default",
        "aten.scatter_reduce.two",
    }
)

# Cheap view/metadata-only ops that should not trigger compiling a cluster on their own.
_TRIVIAL_VIEW_OPS: frozenset[str] = frozenset(
    {
        "aten._to_copy.default",
        "aten._unsafe_view.default",
        "aten.alias.default",
        "aten.clone.default",
        "aten.detach.default",
        "aten.expand.default",
        "aten.expand_copy.default",
        "aten.lift_fresh_copy.default",
        "aten.permute.default",
        "aten.reshape.default",
        "aten.select.int",
        "aten.slice.Tensor",
        "aten.squeeze.default",
        "aten.squeeze.dim",
        "aten.squeeze.dims",
        "aten.sym_numel.default",
        "aten.sym_size.int",
        "aten.t.default",
        "aten.transpose.int",
        "aten.unsqueeze.default",
        "aten.view.default",
    }
)


@dataclass(frozen=True)
class ClusterReport:
    """Compilation summary for one partitioned Core ATen cluster."""

    cluster_id: int
    wave: int
    n_ops: int
    n_inputs: int
    n_outputs: int
    symbols: tuple[str, ...]
    compiled_native: bool
    fallback_reason: str | None = None


@dataclass
class HybridCompileSummary:
    """Execution and partitioning summary attached to a ``HybridCompiledGraph``."""

    n_total_ops: int
    n_gc_ops: int
    n_external_ops: int
    n_fallback_ops: int
    clusters: list[ClusterReport] = field(default_factory=list)
    external_op_counts: dict[str, int] = field(default_factory=dict)

    @property
    def gc_op_fraction(self) -> float:
        return (self.n_gc_ops / self.n_total_ops) if self.n_total_ops > 0 else 0.0


def _supported_torch_dtypes(torch: typing.Any) -> frozenset[typing.Any]:
    return frozenset(
        {
            torch.float32,
            torch.float64,
            torch.int64,
            torch.bool,
            torch.complex64,
            torch.complex128,
        }
    )


def _safe_parse_symint(
    dim: typing.Any, torch: typing.Any
) -> tuple[bool, tuple[str, int] | None]:
    """Return ``(ok, parsed)`` where ``parsed`` is ``None`` (static) or ``(sym, factor)``.

    Returns ``(False, None)`` for unsupported nonlinear/affine expressions such as
    ``s0 + 1`` or ``s0 * s1`` instead of raising.
    """
    from .backend import _parse_symint_dim

    try:
        return True, _parse_symint_dim(dim, torch)
    except NotImplementedError:
        return False, None


def _is_gc_compatible_tensor_meta(val: typing.Any, torch: typing.Any) -> bool:
    """Return True if a FakeTensor/Tensor metadata value is representable in TensorIR."""
    if not isinstance(val, torch.Tensor):
        return False
    if val.dtype not in _supported_torch_dtypes(torch):
        return False
    syms_seen: set[str] = set()
    for d in val.shape:
        ok, parsed = _safe_parse_symint(d, torch)
        if not ok:
            return False
        if parsed is None:
            if int(d) == 0:
                return False
        else:
            syms_seen.add(parsed[0])
    # Single-bundle dynamic lowering requires at most one dynamic symbol per tensor.
    return len(syms_seen) <= 1


def _node_meta_val(node: typing.Any) -> typing.Any:
    meta = getattr(node, "meta", None)
    if not isinstance(meta, dict):
        return None
    if "val" in meta:
        return meta["val"]
    return meta.get("example_value")


# Tuple-returning pure ATen ops whose outputs can be consumed via operator.getitem inside a cluster.
_PURE_TUPLE_ATEN_OPS: frozenset[str] = frozenset(
    {
        "aten.split.Tensor",
        "aten.split_with_sizes.default",
        "aten.unbind.int",
    }
)

# Floating arithmetic ops that TensorIR cannot execute on runtime int64 tensors.
_FLOAT_ONLY_ARITH_OPS: frozenset[str] = frozenset(
    {
        "aten.add.Scalar",
        "aten.add.Tensor",
        "aten.clamp.Tensor",
        "aten.clamp.default",
        "aten.div.Scalar",
        "aten.div.Tensor",
        "aten.maximum.default",
        "aten.mean.dim",
        "aten.minimum.default",
        "aten.mul.Scalar",
        "aten.mul.Tensor",
        "aten.neg.default",
        "aten.pow.Tensor_Scalar",
        "aten.pow.Tensor_Tensor",
        "aten.remainder.Scalar",
        "aten.remainder.Tensor",
        "aten.rsub.Scalar",
        "aten.sub.Scalar",
        "aten.sub.Tensor",
        "aten.sum.default",
        "aten.sum.dim_IntList",
    }
)

# Floating comparison ops: inputs must be float/complex (never runtime int64),
# while the output is legitimately torch.bool.
_FLOAT_ONLY_COMPARISON_OPS: frozenset[str] = frozenset(
    {
        "aten.eq.Scalar",
        "aten.eq.Tensor",
        "aten.ge.Scalar",
        "aten.ge.Tensor",
        "aten.gt.Scalar",
        "aten.gt.Tensor",
        "aten.le.Scalar",
        "aten.le.Tensor",
        "aten.lt.Scalar",
        "aten.lt.Tensor",
        "aten.ne.Scalar",
        "aten.ne.Tensor",
    }
)


def _is_pure_last_use_inplace(
    node: typing.Any,
    orig_pos: dict[typing.Any, int] | None = None,
) -> bool:
    """Return True if an in-place op mutates a private tensor that is never read afterward.

    Because TensorIR executes the operation functionally on a fresh output buffer
    without mutating the receiver, any earlier reader still observes the exact
    pre-mutation value as long as:

    1. The receiver is a freshly allocated non-view ``call_function`` tensor
       (never a placeholder, ``get_attr`` weight/buffer, or view alias).
    2. The receiver is not directly returned as a graph output.
    3. No user after ``node`` in FX topological order reads the receiver, and no
       other user mutates the receiver in place.
    """
    if not node.args:
        return False
    recv = node.args[0]
    if not hasattr(recv, "op") or recv.op != "call_function":
        return False
    if str(recv.target) in _TRIVIAL_VIEW_OPS:
        return False
    users = list(recv.users)
    if any(u.op == "output" for u in users):
        return False
    if len(users) == 1:
        return True
    if orig_pos is None or node not in orig_pos:
        return False
    my_pos = orig_pos[node]
    for u in users:
        if u is node:
            continue
        if orig_pos.get(u, my_pos + 1) > my_pos:
            return False
        # Reject if another earlier user also mutates `recv` in place.
        if (
            u.op == "call_function"
            and u.args
            and u.args[0] is recv
            and (
                str(u.target).endswith("_")
                or "_.default" in str(u.target)
                or "_.Tensor" in str(u.target)
                or "_.Scalar" in str(u.target)
            )
        ):
            return False
    return True


def _is_gc_lowerable_node(
    node: typing.Any,
    torch: typing.Any,
    orig_pos: dict[typing.Any, int] | None = None,
) -> bool:
    """Classify whether an FX node can safely execute inside a compiled TensorIR cluster."""
    if node.op != "call_function":
        return False
    target = node.target
    if target is operator.getitem:
        src = node.args[0] if node.args else None
        if (
            hasattr(src, "op")
            and src.op == "call_function"
            and str(src.target) in _PURE_TUPLE_ATEN_OPS
            and _is_gc_lowerable_node(src, torch, orig_pos)
        ):
            out_val = _node_meta_val(node)
            return out_val is None or _is_gc_compatible_tensor_meta(out_val, torch)
        return False

    tname = str(target)
    if tname in _SINGLE_OWNER_INPLACE_OPS:
        if not _is_pure_last_use_inplace(node, orig_pos):
            return False
    elif tname not in _PURE_LOWERABLE_ATEN_OPS:
        return False

    # Keep SymInt metadata queries external so live runtime extents are never
    # baked into trace-time primes across cluster boundaries.
    if tname in ("aten.sym_size.int", "aten.sym_numel.default"):
        return False

    out_val = _node_meta_val(node)

    # Validate output metadata: single tensor or tuple/list of compatible tensors for split/unbind.
    # TensorIR clusters compute floating/complex/bool values; all ops producing runtime
    # int64 index tensors stay native in PyTorch so index arithmetic/masking (e.g.
    # `where(mask, idx, 0)`, `clamp`, `cumsum`, `sort`) keeps exact integer semantics
    # while supplying clean read-only int64 index inputs to downstream GC clusters.
    if out_val is not None:
        if tname in _PURE_TUPLE_ATEN_OPS:
            if not isinstance(out_val, (tuple, list)) or not all(
                _is_gc_compatible_tensor_meta(x, torch) and x.dtype != torch.int64
                for x in out_val
            ):
                return False
        elif (
            not _is_gc_compatible_tensor_meta(out_val, torch)
            or out_val.dtype == torch.int64
        ):
            return False

    # Validate tensor inputs and SymInt arguments.
    for inp in node.all_input_nodes:
        inp_val = _node_meta_val(inp)
        if inp_val is None:
            continue
        if isinstance(inp_val, torch.Tensor):
            if not _is_gc_compatible_tensor_meta(inp_val, torch):
                return False
        elif isinstance(inp_val, torch.SymInt):
            ok, _ = _safe_parse_symint(inp_val, torch)
            if not ok:
                return False
        elif isinstance(inp_val, (int, float, bool, np.integer, np.floating)):
            continue
        else:
            # Tuple/list/ScriptObject inputs cannot cross into a TensorIR cluster.
            return False

    # TensorIR arithmetic requires floating/complex outputs (runtime int64/bool arithmetic
    # stays external; bool * float is allowed because CoreAtenFxLowerer promotes bool->float).
    if tname in _FLOAT_ONLY_ARITH_OPS or tname == "aten.add_.Tensor":
        if isinstance(out_val, torch.Tensor) and out_val.dtype in (
            torch.int64,
            torch.bool,
        ):
            return False
        for inp in node.all_input_nodes:
            iv = _node_meta_val(inp)
            if isinstance(iv, torch.Tensor) and iv.dtype == torch.int64:
                return False
            if (
                isinstance(iv, torch.Tensor)
                and iv.dtype == torch.bool
                and tname not in ("aten.mul.Tensor", "aten.add.Tensor")
            ):
                return False

    # TensorIR comparisons support float/complex operands (runtime int64 comparisons stay external).
    if tname in _FLOAT_ONLY_COMPARISON_OPS:
        for inp in node.all_input_nodes:
            iv = _node_meta_val(inp)
            if isinstance(iv, torch.Tensor) and iv.dtype in (torch.int64, torch.bool):
                return False

    # TensorIR _cast_sym supports float<->float, complex, and bool->float; keep
    # runtime int64<->float, float->bool, int64->bool, and bool->int64 external.
    if tname == "aten._to_copy.default" and node.args:
        src_val = (
            _node_meta_val(node.args[0]) if hasattr(node.args[0], "meta") else None
        )
        if (
            isinstance(src_val, torch.Tensor)
            and isinstance(out_val, torch.Tensor)
            and src_val.dtype != out_val.dtype
        ):
            sdt, odt = src_val.dtype, out_val.dtype
            allowed_cast = (
                (
                    sdt in (torch.float32, torch.float64)
                    and odt in (torch.float32, torch.float64)
                )
                or (sdt is torch.bool and odt in (torch.float32, torch.float64))
                or (
                    sdt in (torch.complex64, torch.complex128)
                    and odt in (torch.complex64, torch.complex128)
                )
            )
            if not allowed_cast:
                return False

    # TensorIR cannot lower int64 zero/ones/full factories on dynamic shapes into arithmetic.
    if (
        tname
        in (
            "aten.zeros.default",
            "aten.zeros_like.default",
            "aten.ones.default",
            "aten.ones_like.default",
            "aten.new_empty.default",
            "aten.new_zeros.default",
            "aten.new_ones.default",
            "aten.new_full.default",
            "aten.full.default",
            "aten.full_like.default",
        )
        and isinstance(out_val, torch.Tensor)
        and out_val.dtype == torch.int64
    ):
        return False

    # Guard multi-index aten.index.Tensor with None or non-1D indices that CoreAtenFxLowerer cannot unpack.
    if tname == "aten.index.Tensor" and len(node.args) >= 2:
        idx_list = node.args[1]
        if not isinstance(idx_list, (list, tuple)) or any(x is None for x in idx_list):
            return False
        if len(idx_list) > 1:
            return False

    # Dynamic-axis cumsum expands into an O(N^2) triangular contraction in TensorIR;
    # keep dynamic cumsum native (e.g. CSR row_ptr construction) while allowing static cumsum.
    if tname == "aten.cumsum.default" and node.args:
        src_val = (
            _node_meta_val(node.args[0]) if hasattr(node.args[0], "meta") else None
        )
        if isinstance(src_val, torch.Tensor) and len(node.args) >= 2:
            ax = int(node.args[1])
            if ax < 0:
                ax += len(src_val.shape)
            if 0 <= ax < len(src_val.shape):
                ok, parsed = _safe_parse_symint(src_val.shape[ax], torch)
                if not ok or parsed is not None:
                    return False

    # Dynamic-length arange cannot be materialized as a static int64 constant array.
    if (
        tname in ("aten.arange.default", "aten.arange.start", "aten.arange.start_step")
        and isinstance(out_val, torch.Tensor)
        and len(out_val.shape) == 1
    ):
        ok, parsed = _safe_parse_symint(out_val.shape[0], torch)
        if not ok or parsed is not None:
            return False

    # Keep slice_backward on dynamic slice axes external only when start/end
    # slice a strict sub-interval of the dynamic axis or step != 1.
    if tname == "aten.slice_backward.default" and len(node.args) >= 5:
        step = node.args[5] if len(node.args) > 5 else 1
        if step is not None and (not isinstance(step, int) or step != 1):
            return False
        dim_idx = int(node.args[2])
        sizes_arg = node.args[1]
        if isinstance(sizes_arg, (list, tuple)):
            if dim_idx < 0:
                dim_idx += len(sizes_arg)
            if 0 <= dim_idx < len(sizes_arg):
                raw_dim_sz = sizes_arg[dim_idx]
                dim_sz = (
                    _node_meta_val(raw_dim_sz)
                    if hasattr(raw_dim_sz, "meta")
                    else raw_dim_sz
                )
                ok, parsed = _safe_parse_symint(dim_sz, torch)
                if not ok:
                    return False
                if parsed is not None:
                    st_raw, en_raw = node.args[3], node.args[4]
                    st_val = (
                        _node_meta_val(st_raw) if hasattr(st_raw, "meta") else st_raw
                    )
                    en_val = (
                        _node_meta_val(en_raw) if hasattr(en_raw, "meta") else en_raw
                    )
                    if st_val not in (0, None):
                        return False
                    if en_val is not None:
                        is_max_int = isinstance(en_val, int) and en_val >= 2**60
                        en_ok, en_parsed = _safe_parse_symint(en_val, torch)
                        is_full_sym = en_ok and en_parsed == parsed
                        if not (is_max_int or is_full_sym):
                            return False

    # Keep scalar_tensor external when fed a SymInt or producing int64
    # (otherwise trace-time prime substitution would bake a constant prime into IR).
    if tname == "aten.scalar_tensor.default":
        if isinstance(out_val, torch.Tensor) and out_val.dtype == torch.int64:
            return False
        if node.args and hasattr(node.args[0], "meta"):
            av = _node_meta_val(node.args[0])
            if isinstance(av, torch.SymInt):
                return False

    # Keep int64 indexing/slicing/concatenation external (CoreAtenFxLowerer wraps
    # int64 gathers/slices/stacks in deferred helpers that cannot be exported as
    # standalone cluster outputs).
    if (
        tname
        in (
            "aten.index_select.default",
            "aten.index.Tensor",
            "aten.slice.Tensor",
            "aten.select.int",
            "aten.cat.default",
            "aten.stack.default",
        )
        and isinstance(out_val, torch.Tensor)
        and out_val.dtype == torch.int64
    ):
        return False

    # Guard against literal int32/int8/bf16 dtype kwargs on factory/cast ops.
    dt_kw = node.kwargs.get("dtype")
    return dt_kw is None or dt_kw in _supported_torch_dtypes(torch)


def has_external_ops(gm: typing.Any) -> bool:
    """Return True if ``gm`` contains any custom op or non-GC-lowerable node."""
    from .backend import _require_torch

    torch = _require_torch()
    if not hasattr(gm, "graph"):
        return False
    all_nds = list(gm.graph.nodes)
    pos_map = {nd: i for i, nd in enumerate(all_nds)}
    for nd in all_nds:
        if nd.op in ("placeholder", "get_attr", "output"):
            continue
        if nd.op != "call_function":
            return True
        target = nd.target
        if target is operator.getitem:
            # Check if indexing into a multi-output external op.
            src = nd.args[0] if nd.args else None
            if (
                hasattr(src, "op")
                and src.op == "call_function"
                and not _is_gc_lowerable_node(src, torch, pos_map)
            ):
                return True
            continue
        tname = str(target)
        if tname == "aten.sym_size.int":
            continue
        if not _is_gc_lowerable_node(nd, torch, pos_map):
            return True
    return False


def has_custom_op_nodes(gm: typing.Any) -> bool:
    """Return True if ``gm`` contains any custom ``torch.ops.<ns>.*`` op outside aten/prims."""
    if not hasattr(gm, "graph"):
        return False
    for nd in gm.graph.nodes:
        if nd.op != "call_function":
            continue
        t_mod = getattr(nd.target, "__module__", "") or ""
        t_str = str(nd.target)
        if (
            "torch._ops" in t_mod
            and "." in t_str
            and not t_str.startswith(("aten.", "prims.", "profiler."))
        ):
            return True
    return False


def is_core_aten_graph(gm: typing.Any) -> bool:
    """Return True if ``gm`` is already lowered to Core ATen / custom OpOverload nodes."""
    if not hasattr(gm, "graph"):
        return False
    saw_aten = False
    for nd in gm.graph.nodes:
        if nd.op in ("placeholder", "get_attr", "output"):
            continue
        if nd.op != "call_function":
            return False
        t_str = str(nd.target)
        if t_str.startswith("aten."):
            saw_aten = True
    return saw_aten


def _collect_all_static_dims(
    nodes: Sequence[typing.Any], torch: typing.Any
) -> set[int]:
    """Collect every concrete static dimension across a set of FX nodes to prevent prime collisions."""
    dims: set[int] = set()
    for nd in nodes:
        mv = _node_meta_val(nd)
        if isinstance(mv, torch.Tensor):
            for d in mv.shape:
                ok, parsed = _safe_parse_symint(d, torch)
                if ok and parsed is None:
                    dims.add(int(d))
    return dims


def _resolve_fx_tree(
    obj: typing.Any,
    lookup: typing.Callable[[typing.Any], typing.Any],
    fx_node_cls: type,
) -> typing.Any:
    """Recursively replace ``torch.fx.Node`` references inside args/kwargs/output structures."""
    if isinstance(obj, fx_node_cls):
        return lookup(obj)
    if isinstance(obj, tuple):
        if hasattr(obj, "_fields"):
            return type(obj)(*(_resolve_fx_tree(x, lookup, fx_node_cls) for x in obj))
        return tuple(_resolve_fx_tree(x, lookup, fx_node_cls) for x in obj)
    if isinstance(obj, list):
        return [_resolve_fx_tree(x, lookup, fx_node_cls) for x in obj]
    if isinstance(obj, dict):
        return {k: _resolve_fx_tree(v, lookup, fx_node_cls) for k, v in obj.items()}
    return obj


def _extract_cluster_graph_module(
    orig_gm: typing.Any,
    cluster_nodes: Sequence[typing.Any],
    ext_inputs: Sequence[typing.Any],
    cluster_outputs: Sequence[typing.Any],
    torch: typing.Any,
    const_vals: dict[typing.Any, typing.Any] | None = None,
) -> tuple[typing.Any, dict[str, typing.Any]]:
    """Build a standalone Core ATen ``GraphModule`` for one maximal GC cluster.

    Returns ``(sub_gm, attr_map)`` where ``get_attr`` buffers/parameters and
    compile-time constant-folded tensors used by the cluster are attached
    directly on a lightweight root module so ``CoreAtenFxLowerer`` reads them
    as static weights without copying GPU memory or passing runtime inputs.
    """
    fx = torch.fx
    new_graph = fx.Graph()
    node_map: dict[typing.Any, typing.Any] = {}
    const_map = const_vals or {}

    class _SubRoot(torch.nn.Module):
        pass

    sub_root = _SubRoot()
    attr_map: dict[str, typing.Any] = {}
    attr_counter = 0

    def _copy_get_attr(orig_attr_node: typing.Any) -> typing.Any:
        nonlocal attr_counter
        if orig_attr_node in node_map:
            return node_map[orig_attr_node]
        if orig_attr_node in const_map:
            cur = const_map[orig_attr_node]
        else:
            # Traverse dotted attribute path on orig_gm.
            cur = orig_gm
            for part in str(orig_attr_node.target).split("."):
                cur = getattr(cur, part)
        local_name = f"_w_{attr_counter}"
        attr_counter += 1
        if isinstance(cur, (torch.nn.Parameter, torch.Tensor)):
            sub_root.register_buffer(local_name, cur.detach())
        else:
            setattr(sub_root, local_name, cur)
        attr_map[local_name] = cur
        new_nd = new_graph.get_attr(local_name)
        new_nd.meta = dict(orig_attr_node.meta)
        node_map[orig_attr_node] = new_nd
        return new_nd

    # Create placeholders for all non-get_attr / non-constant external inputs.
    for idx, orig_in in enumerate(ext_inputs):
        ph = new_graph.placeholder(f"c_in_{idx}")
        ph.meta = dict(orig_in.meta)
        node_map[orig_in] = ph

    # Re-create every node in topological order.
    for orig_nd in cluster_nodes:
        # Materialize any referenced get_attr or folded constant nodes before this op.
        for inp in orig_nd.all_input_nodes:
            if (inp.op == "get_attr" or inp in const_map) and inp not in node_map:
                _copy_get_attr(inp)
        new_args = _resolve_fx_tree(orig_nd.args, lambda n: node_map[n], fx.Node)
        new_kwargs = _resolve_fx_tree(orig_nd.kwargs, lambda n: node_map[n], fx.Node)
        new_nd = new_graph.call_function(
            orig_nd.target, args=new_args, kwargs=new_kwargs
        )
        new_nd.meta = dict(orig_nd.meta)
        node_map[orig_nd] = new_nd

    out_nodes = tuple(node_map[o] for o in cluster_outputs)
    if len(out_nodes) == 1:
        new_graph.output(out_nodes[0])
    else:
        new_graph.output(out_nodes)
    new_graph.lint()
    sub_gm = fx.GraphModule(sub_root, new_graph)
    return sub_gm, attr_map


class _SharedCudaWorkspace:
    """Single reusable PyTorch CUDA workspace buffer shared sequentially across clusters.

    Because hybrid clusters execute sequentially on the same CUDA stream, sharing
    one device byte buffer eliminates O(num_clusters) persistent arena duplication
    while staying 100% compatible with whole-graph ``torch.cuda.CUDAGraph`` capture.
    """

    def __init__(self, torch_mod: typing.Any) -> None:
        self._torch = torch_mod
        self._buf: typing.Any = None
        self._device: typing.Any = "cuda"

    def set_device(self, device: typing.Any) -> None:
        if self._buf is not None and self._buf.device != device:
            self._buf = None
        self._device = device

    def current(self) -> tuple[int, int]:
        if self._buf is None:
            # Allocate a tiny non-null initial buffer so the first cluster can bind
            # and query exact required workspace bytes cleanly via rc=-7.
            self._buf = self._torch.empty(
                65536, dtype=self._torch.uint8, device=self._device
            )
        return int(self._buf.data_ptr()), int(self._buf.numel())

    def ensure(self, min_bytes: int) -> tuple[int, int]:
        cur_cap = int(self._buf.numel()) if self._buf is not None else 0
        if self._buf is None or min_bytes > cur_cap:
            alloc = ((int(min_bytes) + (int(min_bytes) >> 3) + 4095) // 4096) * 4096
            self._buf = None
            self._buf = self._torch.empty(
                alloc, dtype=self._torch.uint8, device=self._device
            )
        return int(self._buf.data_ptr()), int(self._buf.numel())

    def close(self) -> None:
        self._buf = None


def _compile_cluster_direct(
    sub_gm: typing.Any,
    ext_inputs: Sequence[typing.Any],
    cluster_nodes: Sequence[typing.Any],
    cluster_outputs: Sequence[typing.Any],
    *,
    default_float_dtype: str,
    execution: str,
    enable_autograd: bool,
    target: str,
    gemm_precision: str,
    cache_dir: str | None,
    shared_workspace: _SharedCudaWorkspace | None,
    torch: typing.Any,
) -> tuple[typing.Callable[..., typing.Any], tuple[str, ...]]:
    """Lower ``sub_gm`` directly via ``CoreAtenFxLowerer`` and compile into native code.

    Direct lowering avoids a redundant ``make_fx`` pass (which would fail on CUDA
    ``get_attr`` weights paired with CPU trace tensors) and preserves exact
    ``SymInt`` dynamic shapes from FX metadata.
    """
    from ..mlip.array_api_trace import ArrayApiTracer
    from .backend import (
        CoreAtenFxLowerer,
        _build_native_torch_callable,
        _ensure_sym,
        _infer_index_target_symbols,
        _is_scalar_shape_arg,
        _pick_distinct_primes,
        _torch_dtype_to_str,
    )

    sym_arg_positions: dict[int, tuple[str, int]] = {}
    tensor_positions: list[int] = []
    seen_symbols: list[str] = []
    tensor_sym_dims: list[dict[int, tuple[str, int]]] = []
    tensor_dtypes: list[str] = []
    tensor_orig_shapes: list[tuple[typing.Any, ...]] = []

    static_dims = _collect_all_static_dims((*ext_inputs, *cluster_nodes), torch)
    # Also forbid static dims of any get_attr weights attached to sub_gm.
    for buf in sub_gm.buffers():
        for d in buf.shape:
            static_dims.add(int(d))

    for pos, orig_in in enumerate(ext_inputs):
        mv = _node_meta_val(orig_in)
        if mv is None:
            raise ValueError(
                f"Missing FakeTensor/value metadata on cluster input {orig_in.name!r}"
            )
        if _is_scalar_shape_arg(mv, torch):
            ok, parsed = _safe_parse_symint(mv, torch)
            if not ok:
                raise NotImplementedError(
                    f"Unsupported symbolic scalar input {mv!r} in hybrid cluster"
                )
            if parsed is not None:
                sname, fac = parsed
                sym_arg_positions[pos] = (sname, fac)
                if sname not in seen_symbols:
                    seen_symbols.append(sname)
            else:
                sym_arg_positions[pos] = (f"__const_{pos}", int(mv))
        elif isinstance(mv, torch.Tensor):
            tensor_positions.append(pos)
            tensor_dtypes.append(_torch_dtype_to_str(mv.dtype, default_float_dtype))
            tensor_orig_shapes.append(tuple(mv.shape))
            ax_map: dict[int, tuple[str, int]] = {}
            for ax, d in enumerate(mv.shape):
                ok, parsed = _safe_parse_symint(d, torch)
                if not ok:
                    raise NotImplementedError(
                        f"Unsupported dynamic dim {d!r} on cluster input {orig_in.name!r}"
                    )
                if parsed is None:
                    static_dims.add(int(d))
                else:
                    sname, fac = parsed
                    ax_map[ax] = (sname, fac)
                    if sname not in seen_symbols:
                        seen_symbols.append(sname)
            if len({s for s, _ in ax_map.values()}) > 1:
                raise NotImplementedError(
                    f"Multi-symbol tensor input {orig_in.name!r} in hybrid cluster"
                )
            tensor_sym_dims.append(ax_map)
        else:
            raise NotImplementedError(
                f"Unsupported cluster input type {type(mv).__name__} for {orig_in.name!r}"
            )

    used_tensor_syms = {
        sname for ax_map in tensor_sym_dims for (sname, _fac) in ax_map.values()
    }
    symbol_order = tuple(s for s in seen_symbols if s in used_tensor_syms)
    # Also handle scalar-only SymInts not present on any tensor input.
    all_sym_names = tuple(s for s in seen_symbols if not s.startswith("__const_"))
    # Prefer primes >= 37 to stay cleanly clear of common small channel/harmonic dims.
    forbidden = set(static_dims) | set(range(1, 37))
    primes = _pick_distinct_primes(len(all_sym_names), forbidden)
    sym_to_prime = dict(zip(all_sym_names, primes, strict=True))
    prime_to_sym = {p: s for s, p in sym_to_prime.items()}

    input_names = tuple(f"in_{i}" for i in range(len(tensor_positions)))
    dynamic_axes: dict[str, dict[int, str | tuple[str, int]]] = {}

    tr = ArrayApiTracer()
    sym_inputs_full: list[typing.Any] = [None] * len(ext_inputs)
    # Create one 1D zero anchor per dynamic symbol so `aten.full` / `aten.empty`
    # with dynamic shapes can anchor cleanly in CoreAtenFxLowerer._anchor_shape.
    anchor_by_sym: dict[str, SymbolicArray] = {}

    for t_idx, (pos, orig_shape, dt, ax_map) in enumerate(
        zip(
            tensor_positions,
            tensor_orig_shapes,
            tensor_dtypes,
            tensor_sym_dims,
            strict=True,
        )
    ):
        t_name = input_names[t_idx]
        concrete_shape: list[int] = []
        for ax, dim in enumerate(orig_shape):
            if ax in ax_map:
                sname, fac = ax_map[ax]
                concrete_shape.append(sym_to_prime[sname] * fac)
            else:
                concrete_shape.append(int(dim))
        if ax_map:
            dynamic_axes[t_name] = {
                ax: (sname if fac == 1 else (sname, fac))
                for ax, (sname, fac) in ax_map.items()
            }
        sym_arr = tr.register_input(
            t_name,
            tuple(concrete_shape),
            dtype=dt,
            differentiable=(dt in ("float32", "float64", "complex64", "complex128")),
        )
        sym_inputs_full[pos] = sym_arr
        # Derive a zero anchor from floating/bool inputs on any newly seen symbol
        # of factor 1 (never cast int64 index tensors into floating arithmetic).
        for ax, (sname, fac) in ax_map.items():
            if (
                fac == 1
                and sname not in anchor_by_sym
                and dt in ("float32", "float64", "bool")
            ):
                slc = tuple(
                    slice(None) if a == ax else 0 for a in range(len(concrete_shape))
                )
                with tr.activate():
                    line = sym_arr[slc]
                    if dt == "bool":
                        anchor_by_sym[sname] = tr.where(
                            line,
                            tr.asarray(0.0, dtype="float32"),
                            tr.asarray(0.0, dtype="float32"),
                        )
                    elif dt != "float32":
                        anchor_by_sym[sname] = tr.astype(line, "float32") * 0.0
                    else:
                        anchor_by_sym[sname] = line * 0.0

    for pos, (sname, fac) in sym_arg_positions.items():
        if sname.startswith("__const_"):
            sym_inputs_full[pos] = int(fac)
        else:
            sym_inputs_full[pos] = int(sym_to_prime[sname] * fac)

    anchors = tuple(anchor_by_sym[s] for s in symbol_order if s in anchor_by_sym)
    lowerer = CoreAtenFxLowerer(
        sub_gm,
        tr,
        default_float_dtype=default_float_dtype,
        sym_zero_anchors=anchors,
    )
    with tr.activate():
        raw_out = lowerer.run(*sym_inputs_full)

    if isinstance(raw_out, tuple):
        outputs = {f"out_{i}": _ensure_sym(tr, x).node for i, x in enumerate(raw_out)}
        returns_tuple = True
        out_names = tuple(f"out_{i}" for i in range(len(raw_out)))
    else:
        outputs = {"out": _ensure_sym(tr, raw_out).node}
        returns_tuple = False
        out_names = ("out",)

    prog = optimize(Program(outputs))
    # Prune dynamic_axes / symbol_order to only inputs that survived optimization.
    live_input_names = {nd.attrs["name"] for nd in prog.live_nodes if nd.op == "input"}
    live_dynamic_axes = {k: v for k, v in dynamic_axes.items() if k in live_input_names}
    live_syms = {
        (spec if isinstance(spec, str) else spec[0])
        for ax_m in live_dynamic_axes.values()
        for spec in ax_m.values()
    }
    index_target_symbols = _infer_index_target_symbols(
        prog, live_dynamic_axes, prime_to_sym
    )
    # Include symbols that appear only as scatter/select target dimensions (e.g.
    # an output-only node axis `N` supplied via a scalar SymInt shape argument).
    all_needed_syms = live_syms | set(index_target_symbols.values())
    live_symbol_order = tuple(s for s in all_sym_names if s in all_needed_syms)

    # Verify every cluster output preserved its expected symbolic dimensions
    # (prevents any unanchored trace prime from leaking as a static dimension).
    if live_dynamic_axes:
        from ..tensor.static_support import _program_sym_shapes

        chk_sym_shapes = _program_sym_shapes(
            prog, live_dynamic_axes, index_target_symbols=index_target_symbols or None
        )
        node_to_idx = {nd: i for i, nd in enumerate(prog.nodes)}
        for out_key, orig_out_nd in zip(out_names, cluster_outputs, strict=True):
            orig_mv = _node_meta_val(orig_out_nd)
            if not isinstance(orig_mv, torch.Tensor):
                continue
            out_nd = prog.outputs[out_key]
            prop_sh = chk_sym_shapes[node_to_idx[out_nd]]
            if len(prop_sh) != len(orig_mv.shape):
                raise ValueError(
                    f"Output {out_key!r} rank mismatch ({len(prop_sh)} vs {len(orig_mv.shape)})"
                )
            for ax_i, (p_dim, o_dim) in enumerate(
                zip(prop_sh, orig_mv.shape, strict=True)
            ):
                ok_d, parsed_d = _safe_parse_symint(o_dim, torch)
                if ok_d and parsed_d is not None:
                    exp_s, exp_f = parsed_d
                    if (
                        p_dim.is_static
                        or p_dim.sym != exp_s
                        or int(p_dim.factor) != exp_f
                    ):
                        raise ValueError(
                            f"Output {out_key!r} axis {ax_i} lost dynamic symbol {exp_s}*{exp_f} (got {p_dim})"
                        )
                elif (
                    ok_d
                    and parsed_d is None
                    and (not p_dim.is_static or int(p_dim.factor) != int(o_dim))
                ):
                    raise ValueError(
                        f"Output {out_key!r} axis {ax_i} static dim mismatch (got {p_dim}, expected {int(o_dim)})"
                    )
    else:
        for out_key, orig_out_nd in zip(out_names, cluster_outputs, strict=True):
            orig_mv = _node_meta_val(orig_out_nd)
            if isinstance(orig_mv, torch.Tensor):
                for o_dim in orig_mv.shape:
                    ok_d, parsed_d = _safe_parse_symint(o_dim, torch)
                    if ok_d and parsed_d is not None:
                        raise ValueError(
                            f"Output {out_key!r} requires dynamic symbol {parsed_d[0]} with no live dynamic inputs"
                        )

    # Scalar SymInt args only need explicit runtime overrides if a symbol is not
    # already carried by a live tensor input in live_dynamic_axes.
    runtime_sym_arg_positions = {
        pos: sname
        for pos, (sname, fac) in sym_arg_positions.items()
        if fac == 1 and sname in live_symbol_order and sname not in live_syms
    }

    compiled_fn = _build_native_torch_callable(
        prog,
        dict(tr.weights),
        input_names,
        out_names,
        returns_tuple=returns_tuple,
        execution=execution,
        enable_autograd=enable_autograd,
        target=target,
        gemm_precision=gemm_precision,
        cache_dir=cache_dir,
        dynamic_axes=live_dynamic_axes or None,
        symbol_order=live_symbol_order,
        index_target_symbols=index_target_symbols or None,
        tensor_positions=tuple(tensor_positions),
        sym_arg_positions=runtime_sym_arg_positions,
        total_orig_args=len(ext_inputs),
        shared_workspace=shared_workspace,
    )
    return compiled_fn, live_symbol_order


def _eval_arg_spec(spec: typing.Any, slots: list[typing.Any]) -> typing.Any:
    """Evaluate a pre-encoded FX arg/kwarg/output spec against ``slots``.

    Kept at module scope (rather than as a nested recursive closure inside
    ``__call__``) so ``slots`` is never trapped in a Python reference cycle.
    """
    tag = spec[0]
    if tag == 0:
        return slots[spec[1]]
    if tag == 1:
        return spec[1]
    if tag == 2:
        return tuple(_eval_arg_spec(x, slots) for x in spec[1])
    if tag == 3:
        return [_eval_arg_spec(x, slots) for x in spec[1]]
    if tag == 4:
        return {k: _eval_arg_spec(v, slots) for k, v in spec[1]}
    return spec[1]


class HybridCompiledGraph:
    """Flat-slot executor interleaving native compiled GC clusters and external PyTorch ops.

    All compiled clusters execute asynchronously on PyTorch's active CUDA stream
    via zero-copy ``run_raw_ptrs``, and external ops run natively on the same
    stream, enabling whole-graph ``torch.cuda.CUDAGraph`` capture and minimal
    live tensor memory via eager last-use slot clearing.
    """

    def __init__(
        self,
        *,
        n_placeholders: int,
        n_slots: int,
        attr_slots: tuple[tuple[int, typing.Any], ...],
        steps: tuple[tuple[typing.Any, ...], ...],
        output_spec: typing.Any,
        slot_last_step: tuple[int, ...],
        summary: HybridCompileSummary,
        shared_workspace: _SharedCudaWorkspace | None = None,
    ) -> None:
        self._n_placeholders = n_placeholders
        self._n_slots = n_slots
        self._attr_slots = attr_slots
        self._steps = steps
        self._output_spec = output_spec
        self._slot_last_step = slot_last_step
        self._generative_compiler_hybrid_info = summary
        self._shared_workspace = shared_workspace

    def hybrid_summary(self) -> HybridCompileSummary:
        """Return partitioning and native compilation statistics."""
        return self._generative_compiler_hybrid_info

    def close(self) -> None:
        """Release all native compiled cluster runtimes and their persistent arenas."""
        for step in self._steps:
            if step[0] == "cluster":
                fn = step[1]
                fwd_cache = getattr(fn, "_generative_compiler_fwd_cache", None)
                if isinstance(fwd_cache, dict):
                    for runner in fwd_cache.values():
                        if runner is not None and hasattr(runner, "close"):
                            runner.close()
                    fwd_cache.clear()
        if self._shared_workspace is not None:
            self._shared_workspace.close()

    def __call__(self, *args: typing.Any) -> typing.Any:
        if len(args) != self._n_placeholders:
            raise ValueError(
                f"HybridCompiledGraph expected {self._n_placeholders} arguments, got {len(args)}"
            )
        slots: list[typing.Any] = [None] * self._n_slots
        try:
            for i, val in enumerate(args):
                slots[i] = val
            for slot_idx, attr_val in self._attr_slots:
                slots[slot_idx] = attr_val

            for step in self._steps:
                kind = step[0]
                if kind == "cluster":
                    _, fn, in_slots, out_slots, is_tuple_out, free_after = step
                    in_vals = tuple(slots[i] for i in in_slots)
                    res = fn(*in_vals)
                    if is_tuple_out:
                        for o_slot, o_val in zip(out_slots, res, strict=True):
                            slots[o_slot] = o_val
                    else:
                        slots[out_slots[0]] = res
                    for f_slot in free_after:
                        slots[f_slot] = None
                elif kind == "ext_fn":
                    _, target, arg_specs, kwarg_specs, out_slot, free_after = step
                    c_args = tuple(_eval_arg_spec(a, slots) for a in arg_specs)
                    if kwarg_specs:
                        c_kwargs = {k: _eval_arg_spec(v, slots) for k, v in kwarg_specs}
                        slots[out_slot] = target(*c_args, **c_kwargs)
                    else:
                        slots[out_slot] = target(*c_args)
                    for f_slot in free_after:
                        slots[f_slot] = None
                elif kind == "ext_method":
                    (
                        _,
                        meth_name,
                        self_spec,
                        arg_specs,
                        kwarg_specs,
                        out_slot,
                        free_after,
                    ) = step
                    recv = _eval_arg_spec(self_spec, slots)
                    c_args = tuple(_eval_arg_spec(a, slots) for a in arg_specs)
                    if kwarg_specs:
                        c_kwargs = {k: _eval_arg_spec(v, slots) for k, v in kwarg_specs}
                        slots[out_slot] = getattr(recv, meth_name)(*c_args, **c_kwargs)
                    else:
                        slots[out_slot] = getattr(recv, meth_name)(*c_args)
                    for f_slot in free_after:
                        slots[f_slot] = None
                elif kind == "ext_mod":
                    _, mod, arg_specs, kwarg_specs, out_slot, free_after = step
                    c_args = tuple(_eval_arg_spec(a, slots) for a in arg_specs)
                    if kwarg_specs:
                        c_kwargs = {k: _eval_arg_spec(v, slots) for k, v in kwarg_specs}
                        slots[out_slot] = mod(*c_args, **c_kwargs)
                    else:
                        slots[out_slot] = mod(*c_args)
                    for f_slot in free_after:
                        slots[f_slot] = None
                else:
                    raise RuntimeError(f"Unknown hybrid step kind: {kind!r}")

            return _eval_arg_spec(self._output_spec, slots)
        finally:
            slots.clear()


def _encode_arg_spec(
    obj: typing.Any, node_to_slot: dict[typing.Any, int], fx_node_cls: type
) -> tuple[typing.Any, ...]:
    """Pre-compile an FX arg/kwarg/output tree into a fast tagged tuple."""
    if isinstance(obj, fx_node_cls):
        return (0, node_to_slot[obj])
    if isinstance(obj, tuple) and not hasattr(obj, "_fields"):
        return (2, tuple(_encode_arg_spec(x, node_to_slot, fx_node_cls) for x in obj))
    if isinstance(obj, list):
        return (3, tuple(_encode_arg_spec(x, node_to_slot, fx_node_cls) for x in obj))
    if isinstance(obj, dict):
        return (
            4,
            tuple(
                (k, _encode_arg_spec(v, node_to_slot, fx_node_cls))
                for k, v in obj.items()
            ),
        )
    return (1, obj)


def compile_fx_hybrid(
    gm: typing.Any,
    example_inputs: Sequence[typing.Any] | None = None,
    *,
    default_float_dtype: str = "float32",
    execution: str = "auto",
    enable_autograd: bool = True,
    target: str = "sm_80",
    gemm_precision: str = "fp32",
    cache_dir: str | None = None,
    min_cluster_ops: int = 3,
    fallback_on_error: bool = True,
) -> HybridCompiledGraph:
    """Partition an FX ``GraphModule`` around external ops and compile all Core ATen clusters.

    Uses a provably acyclic external-wave partitioner: every GC-lowerable node
    is assigned ``wave = max(wave[inp] + int(inp is external))``. Merging all
    GC-lowerable nodes sharing the same wave produces the coarsest possible
    cycle-free clusters, maximizing cross-op fusion within each compiled native
    bundle while keeping external custom ops untouched on the same stream.
    """
    from .backend import _require_torch

    torch = _require_torch()
    fx = torch.fx

    # Populate FakeTensor metadata from concrete example_inputs if the FX graph
    # was constructed manually without FakeTensor propagation.
    all_nodes = list(gm.graph.nodes)
    has_meta = any(
        _node_meta_val(nd) is not None for nd in all_nodes if nd.op == "call_function"
    )
    if not has_meta and example_inputs is not None:
        from torch.fx.passes.fake_tensor_prop import FakeTensorProp

        FakeTensorProp(gm).propagate(*example_inputs)
        all_nodes = list(gm.graph.nodes)

    placeholders = [nd for nd in all_nodes if nd.op == "placeholder"]
    get_attrs = [nd for nd in all_nodes if nd.op == "get_attr"]
    output_node = next(nd for nd in all_nodes if nd.op == "output")
    compute_nodes = [
        nd for nd in all_nodes if nd.op not in ("placeholder", "get_attr", "output")
    ]

    # Step 0: Pre-evaluate pure constant subgraphs depending exclusively on
    # `get_attr` weights/buffers and literal arguments (both external host->device
    # transfer chains and pure weight transforms like `.t()`, `.view()`, `.slice()`).
    # Folded tensors become static `get_attr` weights inside consuming GC clusters
    # (eliminating hundreds of redundant runtime cluster outputs & inputs) and
    # eliminate CPU->CUDA copies that would otherwise break `CUDAGraph` capture.
    attr_cache: dict[typing.Any, typing.Any] = {}
    for ga in get_attrs:
        cur = gm
        for part in str(ga.target).split("."):
            cur = getattr(cur, part)
        attr_cache[ga] = cur

    def _is_mutated_by_user(nd: typing.Any) -> bool:
        for usr in nd.users:
            if (
                usr.op == "call_function"
                and usr.args
                and usr.args[0] is nd
                and (
                    str(usr.target).endswith("_")
                    or "_.default" in str(usr.target)
                    or "_.Tensor" in str(usr.target)
                    or "_.Scalar" in str(usr.target)
                )
            ):
                return True
        return False

    _STATIC_FACTORY_OPS = frozenset(
        {
            "aten.arange.default",
            "aten.arange.start",
            "aten.arange.start_step",
            "aten.full.default",
            "aten.ones.default",
            "aten.scalar_tensor.default",
            "aten.zeros.default",
        }
    )

    const_vals: dict[typing.Any, typing.Any] = {}
    for nd in compute_nodes:
        if nd.op != "call_function":
            continue
        tname_c = str(nd.target)
        if tname_c in ("aten.sym_size.int", "aten.sym_numel.default"):
            continue
        ins = nd.all_input_nodes
        if not ins:
            if tname_c not in _STATIC_FACTORY_OPS:
                continue
            mv_f = _node_meta_val(nd)
            if not isinstance(mv_f, torch.Tensor):
                continue
            if any(
                not _safe_parse_symint(d, torch)[0]
                or _safe_parse_symint(d, torch)[1] is not None
                for d in mv_f.shape
            ):
                continue
        elif not all((i in attr_cache) or (i in const_vals) for i in ins):
            continue
        if _is_mutated_by_user(nd):
            continue
        # Skip folding if any input tensor requires_grad and autograd is enabled,
        # so parameter gradients remain intact when enable_autograd=True.
        if enable_autograd and any(
            isinstance(const_vals.get(i, attr_cache.get(i)), torch.Tensor)
            and bool(const_vals.get(i, attr_cache.get(i)).requires_grad)
            for i in ins
        ):
            continue
        try:
            c_args = _resolve_fx_tree(
                nd.args,
                lambda n: const_vals[n] if n in const_vals else attr_cache[n],
                fx.Node,
            )
            c_kwargs = _resolve_fx_tree(
                nd.kwargs,
                lambda n: const_vals[n] if n in const_vals else attr_cache[n],
                fx.Node,
            )
            with torch.no_grad():
                val_c = nd.target(*c_args, **c_kwargs)
            if isinstance(val_c, torch.Tensor):
                if val_c.numel() > 4_000_000:
                    continue
                const_vals[nd] = val_c.detach().contiguous()
            elif isinstance(val_c, (tuple, list)) and all(
                isinstance(x, torch.Tensor) and x.numel() <= 4_000_000 for x in val_c
            ):
                const_vals[nd] = type(val_c)(x.detach().contiguous() for x in val_c)
            elif isinstance(val_c, (int, float, bool)):
                const_vals[nd] = val_c
        except (RuntimeError, TypeError, ValueError):
            continue

    # Step 1: Classify every non-constant compute node as GC-lowerable or external.
    orig_pos = {nd: i for i, nd in enumerate(all_nodes)}
    gc_eligible: set[typing.Any] = set()
    ext_nodes: set[typing.Any] = set()
    for nd in compute_nodes:
        if nd in const_vals:
            continue
        if _is_gc_lowerable_node(nd, torch, orig_pos):
            gc_eligible.add(nd)
        else:
            ext_nodes.add(nd)

    # Ensure tuple-producing nodes (split, unbind) only stay inside a GC cluster
    # if all their consumers belong to the exact same wave cluster.
    for nd in list(gc_eligible):
        tname_nd = str(nd.target)
        if tname_nd in _PURE_TUPLE_ATEN_OPS and any(
            (usr.op == "output") or (usr not in gc_eligible) for usr in nd.users
        ):
            gc_eligible.discard(nd)
            ext_nodes.add(nd)

    # Rehome `aten.sym_size.int(intermediate, dim)` queries whose symbolic extent
    # already matches a placeholder dimension `(ph, ph_dim)`. Because make_fx proved
    # those dimensions share the exact same SymInt symbol, querying the placeholder
    # directly is semantically identical while allowing all shape queries (and any
    # scalar SymInt arithmetic on them) to run in the prologue before wave 0 instead
    # of splitting downstream compute waves.
    ph_sym_source: dict[str, tuple[typing.Any, int]] = {}
    for ph in placeholders:
        mv_ph = _node_meta_val(ph)
        if isinstance(mv_ph, torch.Tensor):
            for ax_ph, d_ph in enumerate(mv_ph.shape):
                ok_ph, parsed_ph = _safe_parse_symint(d_ph, torch)
                if ok_ph and parsed_ph is not None and parsed_ph[1] == 1:
                    ph_sym_source.setdefault(parsed_ph[0], (ph, ax_ph))

    rehomed_sym_size: dict[typing.Any, tuple[typing.Any, int]] = {}
    for nd in compute_nodes:
        if nd.op == "call_function" and str(nd.target) == "aten.sym_size.int":
            mv_sz = _node_meta_val(nd)
            ok_sz, parsed_sz = _safe_parse_symint(mv_sz, torch)
            if ok_sz and parsed_sz is not None and parsed_sz[1] == 1:
                src_ph = ph_sym_source.get(parsed_sz[0])
                if src_ph is not None:
                    rehomed_sym_size[nd] = src_ph

    def _effective_inputs(nd: typing.Any) -> Sequence[typing.Any]:
        if nd in rehomed_sym_size:
            return (rehomed_sym_size[nd][0],)
        return nd.all_input_nodes

    # Identify pure prologue external nodes (nodes depending only on placeholders,
    # get_attrs, or other prologue external nodes). Because no GC cluster feeds into
    # them, they always execute before wave 0 and never need to increment wave depth!
    prologue_ext: set[typing.Any] = set()
    for nd in all_nodes:
        if nd in ext_nodes and all(
            (inp.op in ("placeholder", "get_attr"))
            or (inp in const_vals)
            or (inp in prologue_ext)
            for inp in _effective_inputs(nd)
        ):
            prologue_ext.add(nd)

    # Step 2: Provably acyclic wave partitioning.
    # For every edge u -> v, wave[v] >= wave[u], and if u is a non-prologue external
    # node then wave[v] >= wave[u] + 1. Hence no path from wave d through any external
    # node can ever return to wave d, so grouping all GC nodes at wave d is acyclic.
    wave: dict[typing.Any, int] = {}
    for nd in all_nodes:
        if nd.op in ("placeholder", "get_attr") or nd in const_vals:
            wave[nd] = 0
        elif nd.op == "output":
            wave[nd] = max((wave.get(p, 0) for p in nd.all_input_nodes), default=0) + 1
        else:
            d = 0
            for inp in _effective_inputs(nd):
                bump = 1 if (inp in ext_nodes and inp not in prologue_ext) else 0
                cand = wave.get(inp, 0) + bump
                d = max(d, cand)
            wave[nd] = d

    # Also dissolve any tuple-producing node whose consumers landed in a different wave.
    for nd in list(gc_eligible):
        if str(nd.target) in _PURE_TUPLE_ATEN_OPS and any(
            wave.get(usr, -1) != wave[nd] for usr in nd.users
        ):
            gc_eligible.discard(nd)
            ext_nodes.add(nd)

    # Group GC-eligible nodes by wave.
    wave_clusters: dict[int, list[typing.Any]] = {}
    for nd in compute_nodes:
        if nd in gc_eligible:
            wave_clusters.setdefault(wave[nd], []).append(nd)

    # Dissolve unprofitable tiny/view-only clusters back to native PyTorch so we
    # never pay kernel-launch / dispatch overhead for a lone view or cast.
    profitable_waves: dict[int, list[typing.Any]] = {}
    for w_id, c_nodes in sorted(wave_clusters.items()):
        has_heavy = any(str(nd.target) in _HEAVY_COMPUTE_OPS for nd in c_nodes)
        non_trivial = sum(
            1 for nd in c_nodes if str(nd.target) not in _TRIVIAL_VIEW_OPS
        )
        if has_heavy or (len(c_nodes) >= min_cluster_ops and non_trivial >= 1):
            profitable_waves[w_id] = c_nodes
        else:
            for nd in c_nodes:
                gc_eligible.discard(nd)
                ext_nodes.add(nd)

    # Step 3: Build clean topological schedule of (cluster | external_node) units.
    # Because wave-dissolved nodes only had dependencies within their own wave
    # and earlier waves, we preserve topological order cleanly via Kahn's sort
    # over the quotient DAG of units.
    node_to_unit: dict[typing.Any, tuple[str, typing.Any]] = {}
    unit_nodes: dict[tuple[str, typing.Any], list[typing.Any]] = {}
    for w_id, c_nodes in profitable_waves.items():
        u = ("cluster", w_id)
        unit_nodes[u] = c_nodes
        for nd in c_nodes:
            node_to_unit[nd] = u
    for idx, nd in enumerate(compute_nodes):
        if nd in const_vals:
            continue
        if nd not in node_to_unit:
            u = ("ext", idx)
            unit_nodes[u] = [nd]
            node_to_unit[nd] = u

    # Deterministic topological ordering of quotient units (breaking ties by
    # earliest original FX node index so wave order stays natural).
    unit_first_pos = {u: min(orig_pos[n] for n in ns) for u, ns in unit_nodes.items()}
    in_deg: dict[tuple[str, typing.Any], int] = {u: 0 for u in unit_nodes}
    succ: dict[tuple[str, typing.Any], set[tuple[str, typing.Any]]] = {
        u: set() for u in unit_nodes
    }
    for u, ns in unit_nodes.items():
        deps: set[tuple[str, typing.Any]] = set()
        for nd in ns:
            for inp in _effective_inputs(nd):
                du = node_to_unit.get(inp)
                if du is not None and du != u:
                    deps.add(du)
        for du in deps:
            succ[du].add(u)
            in_deg[u] += 1

    import heapq

    ready: list[tuple[int, tuple[str, typing.Any]]] = [
        (unit_first_pos[u], u) for u, deg in in_deg.items() if deg == 0
    ]
    heapq.heapify(ready)
    ordered_units: list[tuple[str, typing.Any]] = []
    while ready:
        _, u = heapq.heappop(ready)
        ordered_units.append(u)
        for v in succ[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                heapq.heappush(ready, (unit_first_pos[v], v))
    if len(ordered_units) != len(unit_nodes):
        raise RuntimeError("Internal error: cyclic quotient graph in compile_fx_hybrid")

    # Step 3b: Fuse maximal acyclic same-shape groups of external CUDA integer/bool
    # pointwise ops (e.g. negative-index normalization `where(idx < 0, idx + N, idx)`,
    # mask construction, and int64/int32/bool casts) into one cached zero-copy CUDA
    # library when running on CUDA.
    int_pw_runners: dict[int, typing.Callable[..., typing.Any]] = {}
    int_pw_ext_ins: dict[int, list[typing.Any]] = {}
    int_pw_outs: dict[int, list[typing.Any]] = {}
    if execution in ("auto", "native_cuda") and torch.cuda.is_available():
        from ._int_pointwise_cuda import (
            _dtype_to_c,
            _is_scalar_shape_key,
            _shape_key,
            compile_int_pointwise_bundle,
            emit_int_pointwise_kernel_source,
            is_fusable_int_pointwise_node,
            make_int_pointwise_runner,
        )

        pw_unit_sk: dict[tuple[str, typing.Any], tuple[typing.Any, ...]] = {}
        for u in ordered_units:
            if u[0] == "ext":
                nd = unit_nodes[u][0]
                ok_pw, sk_pw = is_fusable_int_pointwise_node(
                    nd, torch, _node_meta_val, _safe_parse_symint
                )
                if ok_pw and sk_pw is not None:
                    pw_unit_sk[u] = sk_pw

        if len(pw_unit_sk) >= 2:
            # Build predecessor map on the already-acyclic quotient DAG.
            unit_preds: dict[tuple[str, typing.Any], set[tuple[str, typing.Any]]] = {
                u: set() for u in ordered_units
            }
            for u, vs in succ.items():
                for v in vs:
                    unit_preds[v].add(u)

            # Assign acyclic integer-pointwise waves: crossing any non-matching unit
            # bumps depth by +1 so merging all ext units with identical (pw_wave, sk)
            # is guaranteed cycle-free in the quotient DAG.
            pw_wave: dict[tuple[str, typing.Any], int] = {}
            for u in ordered_units:
                u_sk = pw_unit_sk.get(u)
                d_pw = 0
                for du in unit_preds[u]:
                    same = u_sk is not None and pw_unit_sk.get(du) == u_sk
                    cand = pw_wave[du] + (0 if same else 1)
                    d_pw = max(d_pw, cand)
                pw_wave[u] = d_pw

            pw_groups_raw: dict[
                tuple[int, tuple[typing.Any, ...]], list[typing.Any]
            ] = {}
            for u in ordered_units:
                if u in pw_unit_sk:
                    pw_groups_raw.setdefault((pw_wave[u], pw_unit_sk[u]), []).append(
                        unit_nodes[u][0]
                    )

            # Emit CUDA C++ kernels for every profitable group (>= 2 ops, >= 1 full-shape
            # tensor input, >= 1 live output) and compile all groups in one nvcc call.
            pending_pw: list[
                tuple[
                    int,
                    list[typing.Any],
                    list[typing.Any],
                    list[typing.Any],
                    int,
                    tuple[str, ...],
                    tuple[typing.Any, ...],
                    int,
                    str,
                ]
            ] = []
            gid_counter = 0
            for (_pw_w, _g_sk), g_nodes in sorted(
                pw_groups_raw.items(), key=lambda kv: min(orig_pos[n] for n in kv[1])
            ):
                if len(g_nodes) < 2:
                    continue
                g_nodes.sort(key=lambda n: orig_pos[n])
                g_set = set(g_nodes)
                t_ins: list[tuple[typing.Any, str, bool]] = []
                s_ins: list[tuple[typing.Any, str]] = []
                seen_in: set[typing.Any] = set()
                ref_in_idx = -1
                valid_group = True
                for nd in g_nodes:
                    for inp in nd.all_input_nodes:
                        if inp in g_set or inp in seen_in:
                            continue
                        seen_in.add(inp)
                        iv = _node_meta_val(inp)
                        if isinstance(iv, torch.Tensor):
                            c_ty = _dtype_to_c(iv.dtype, torch)
                            isk = _shape_key(iv, torch, _safe_parse_symint)
                            if c_ty is None or isk is None:
                                valid_group = False
                                break
                            is_sc = _is_scalar_shape_key(isk)
                            if not is_sc and ref_in_idx < 0:
                                ref_in_idx = len(t_ins)
                            t_ins.append((inp, c_ty, is_sc))
                        elif isinstance(iv, (int, bool, torch.SymInt)):
                            s_ins.append((inp, "int64_t"))
                        elif isinstance(iv, float):
                            s_ins.append((inp, "double"))
                        else:
                            valid_group = False
                            break
                    if not valid_group:
                        break
                if not valid_group or ref_in_idx < 0:
                    continue
                g_outs_nodes: list[typing.Any] = [
                    nd
                    for nd in g_nodes
                    if any(
                        (usr.op == "output")
                        or (usr not in g_set and usr not in const_vals)
                        for usr in nd.users
                    )
                ]
                if not g_outs_nodes:
                    continue
                g_outs: list[tuple[typing.Any, str]] = []
                out_dts: list[typing.Any] = []
                for o_nd in g_outs_nodes:
                    ov = _node_meta_val(o_nd)
                    c_ty = (
                        _dtype_to_c(ov.dtype, torch)
                        if isinstance(ov, torch.Tensor)
                        else None
                    )
                    if c_ty is None:
                        valid_group = False
                        break
                    g_outs.append((o_nd, c_ty))
                    out_dts.append(ov.dtype)
                if not valid_group:
                    continue
                kname = f"gc_int_pw_{gid_counter}"
                try:
                    ksrc = emit_int_pointwise_kernel_source(
                        kname,
                        g_nodes,
                        t_ins,
                        s_ins,
                        g_outs,
                        torch=torch,
                        node_meta_val=_node_meta_val,
                    )
                except NotImplementedError:
                    continue
                ordered_ext_ins = [x[0] for x in t_ins] + [x[0] for x in s_ins]
                pending_pw.append(
                    (
                        gid_counter,
                        g_nodes,
                        ordered_ext_ins,
                        g_outs_nodes,
                        ref_in_idx,
                        tuple(x[1] for x in s_ins),
                        tuple(out_dts),
                        len(t_ins),
                        ksrc,
                    )
                )
                gid_counter += 1

            if pending_pw:
                try:
                    pw_lib = compile_int_pointwise_bundle(
                        [item[8] for item in pending_pw],
                        target=target,
                        cache_dir=cache_dir,
                    )
                    # Replace grouped ext units with ("int_pw", gid) units and re-run Kahn's sort.
                    for (
                        pw_gid,
                        pw_nodes,
                        pw_ext_ins,
                        pw_out_nodes,
                        pw_ref_idx,
                        pw_sc_tys,
                        pw_out_dts,
                        pw_n_t_in,
                        _ksrc,
                    ) in pending_pw:
                        u_pw = ("int_pw", pw_gid)
                        for nd in pw_nodes:
                            old_u = node_to_unit.pop(nd)
                            unit_nodes.pop(old_u, None)
                            node_to_unit[nd] = u_pw
                        unit_nodes[u_pw] = list(pw_nodes)
                        int_pw_ext_ins[pw_gid] = pw_ext_ins
                        int_pw_outs[pw_gid] = pw_out_nodes
                        int_pw_runners[pw_gid] = make_int_pointwise_runner(
                            pw_lib,
                            f"gc_int_pw_{pw_gid}",
                            ref_tensor_in_idx=pw_ref_idx,
                            scalar_c_types=pw_sc_tys,
                            output_torch_dtypes=tuple(pw_out_dts),
                            n_tensor_inputs=pw_n_t_in,
                            torch=torch,
                        )

                    unit_first_pos = {
                        u: min(orig_pos[n] for n in ns) for u, ns in unit_nodes.items()
                    }
                    in_deg = {u: 0 for u in unit_nodes}
                    succ = {u: set() for u in unit_nodes}
                    for u, ns in unit_nodes.items():
                        deps_pw: set[tuple[str, typing.Any]] = set()
                        for nd in ns:
                            for inp in _effective_inputs(nd):
                                du = node_to_unit.get(inp)
                                if du is not None and du != u:
                                    deps_pw.add(du)
                        for du in deps_pw:
                            succ[du].add(u)
                            in_deg[u] += 1
                    ready = [
                        (unit_first_pos[u], u) for u, deg in in_deg.items() if deg == 0
                    ]
                    heapq.heapify(ready)
                    ordered_units = []
                    while ready:
                        _, u = heapq.heappop(ready)
                        ordered_units.append(u)
                        for v in succ[u]:
                            in_deg[v] -= 1
                            if in_deg[v] == 0:
                                heapq.heappush(ready, (unit_first_pos[v], v))
                    if len(ordered_units) != len(unit_nodes):
                        raise RuntimeError(
                            "Internal error: cyclic quotient graph after int pointwise fusion"
                        )
                except Exception:
                    if not fallback_on_error:
                        raise
                    int_pw_runners.clear()

    # Step 4: Compile each GC cluster and flatten into integer-indexed execution steps.
    node_to_slot: dict[typing.Any, int] = {}
    next_slot = 0
    for ph in placeholders:
        node_to_slot[ph] = next_slot
        next_slot += 1

    attr_slots: list[tuple[int, typing.Any]] = []
    for ga in get_attrs:
        # Only allocate an outer slot if referenced by a live external node or graph output.
        used_outside = any(
            (usr.op == "output")
            or (
                node_to_unit.get(usr, ("ext", -1))[0] in ("ext", "int_pw")
                and usr not in const_vals
            )
            for usr in ga.users
        )
        if used_outside:
            node_to_slot[ga] = next_slot
            attr_slots.append((next_slot, attr_cache[ga]))
            next_slot += 1

    for c_nd, c_val in const_vals.items():
        # Allocate an outer slot only if referenced by an external/int_pw node or graph output
        # (GC clusters absorb Tensor constants directly as static get_attr weights).
        used_by_ext_or_out = any(
            (usr.op == "output")
            or (
                usr not in const_vals
                and (
                    node_to_unit.get(usr, ("ext", -1))[0] in ("ext", "int_pw")
                    or not isinstance(c_val, torch.Tensor)
                )
            )
            for usr in c_nd.users
        )
        if used_by_ext_or_out:
            node_to_slot[c_nd] = next_slot
            attr_slots.append((next_slot, c_val))
            next_slot += 1

    # Identify which cluster outputs are needed outside each cluster.
    shared_workspace = (
        _SharedCudaWorkspace(torch) if execution in ("auto", "native_cuda") else None
    )
    cluster_reports: list[ClusterReport] = []
    raw_steps: list[tuple[typing.Any, ...]] = []
    ext_op_counter: Counter[str] = Counter()
    n_gc_ops = 0
    n_fallback_ops = 0
    n_ext_ops = 0
    cluster_seq = 0

    for u in ordered_units:
        u_kind, u_key = u
        if u_kind == "cluster":
            c_nodes = unit_nodes[u]
            c_set = set(c_nodes)
            # External inputs (excluding get_attr and folded Tensor constants, which
            # are bound as static buffers inside sub_gm).
            ext_ins: list[typing.Any] = []
            seen_ins: set[typing.Any] = set()
            for nd in c_nodes:
                for inp in nd.all_input_nodes:
                    is_static_const = inp.op == "get_attr" or (
                        inp in const_vals and isinstance(const_vals[inp], torch.Tensor)
                    )
                    if inp not in c_set and not is_static_const and inp not in seen_ins:
                        seen_ins.add(inp)
                        ext_ins.append(inp)
            # Live outputs consumed outside the cluster or by graph output.
            c_outs: list[typing.Any] = [
                nd
                for nd in c_nodes
                if any(
                    (usr.op == "output") or (usr not in c_set and usr not in const_vals)
                    for usr in nd.users
                )
            ]
            if not c_outs:
                continue

            sub_gm, _ = _extract_cluster_graph_module(
                gm, c_nodes, ext_ins, c_outs, torch, const_vals=const_vals
            )
            compiled_ok = False
            fallback_reason: str | None = None
            symbols: tuple[str, ...] = ()
            fn: typing.Callable[..., typing.Any]
            try:
                fn, symbols = _compile_cluster_direct(
                    sub_gm,
                    ext_ins,
                    c_nodes,
                    c_outs,
                    default_float_dtype=default_float_dtype,
                    execution=execution,
                    enable_autograd=enable_autograd,
                    target=target,
                    gemm_precision=gemm_precision,
                    cache_dir=cache_dir,
                    shared_workspace=shared_workspace,
                    torch=torch,
                )
                compiled_ok = True
                n_gc_ops += len(c_nodes)
            except Exception as exc:
                if not fallback_on_error:
                    raise
                fallback_reason = f"{type(exc).__name__}: {exc}"
                fn = sub_gm
                n_fallback_ops += len(c_nodes)

            in_slots = tuple(node_to_slot[inp] for inp in ext_ins)
            out_slots: list[int] = []
            for o_nd in c_outs:
                node_to_slot[o_nd] = next_slot
                out_slots.append(next_slot)
                next_slot += 1
            raw_steps.append(
                ("cluster", fn, in_slots, tuple(out_slots), len(out_slots) > 1)
            )
            cluster_reports.append(
                ClusterReport(
                    cluster_id=cluster_seq,
                    wave=int(u_key),
                    n_ops=len(c_nodes),
                    n_inputs=len(ext_ins),
                    n_outputs=len(c_outs),
                    symbols=symbols,
                    compiled_native=compiled_ok,
                    fallback_reason=fallback_reason,
                )
            )
            cluster_seq += 1
        elif u_kind == "int_pw":
            gid = int(u_key)
            g_nodes = unit_nodes[u]
            pw_fn = int_pw_runners[gid]
            g_ext_ins = int_pw_ext_ins[gid]
            g_outs = int_pw_outs[gid]
            in_slots = tuple(node_to_slot[inp] for inp in g_ext_ins)
            out_slots = []
            for o_nd in g_outs:
                node_to_slot[o_nd] = next_slot
                out_slots.append(next_slot)
                next_slot += 1
            raw_steps.append(
                ("cluster", pw_fn, in_slots, tuple(out_slots), len(out_slots) > 1)
            )
            n_gc_ops += len(g_nodes)
            cluster_reports.append(
                ClusterReport(
                    cluster_id=cluster_seq,
                    wave=-1,
                    n_ops=len(g_nodes),
                    n_inputs=len(g_ext_ins),
                    n_outputs=len(g_outs),
                    symbols=(),
                    compiled_native=True,
                    fallback_reason=None,
                )
            )
            cluster_seq += 1
        else:
            nd = unit_nodes[u][0]
            if nd in const_vals:
                continue
            n_ext_ops += 1
            ext_op_counter[str(nd.target)] += 1
            out_slot = next_slot
            node_to_slot[nd] = out_slot
            next_slot += 1
            if nd.op == "call_function":
                if nd in rehomed_sym_size:
                    ph_nd, ph_ax = rehomed_sym_size[nd]
                    arg_specs = ((0, node_to_slot[ph_nd]), (1, ph_ax))
                    kwarg_specs = ()
                else:
                    arg_specs = tuple(
                        _encode_arg_spec(a, node_to_slot, fx.Node) for a in nd.args
                    )
                    kwarg_specs = tuple(
                        (k, _encode_arg_spec(v, node_to_slot, fx.Node))
                        for k, v in nd.kwargs.items()
                    )
                raw_steps.append(
                    ("ext_fn", nd.target, arg_specs, kwarg_specs, out_slot)
                )
            elif nd.op == "call_method":
                self_spec = _encode_arg_spec(nd.args[0], node_to_slot, fx.Node)
                arg_specs = tuple(
                    _encode_arg_spec(a, node_to_slot, fx.Node) for a in nd.args[1:]
                )
                kwarg_specs = tuple(
                    (k, _encode_arg_spec(v, node_to_slot, fx.Node))
                    for k, v in nd.kwargs.items()
                )
                raw_steps.append(
                    (
                        "ext_method",
                        str(nd.target),
                        self_spec,
                        arg_specs,
                        kwarg_specs,
                        out_slot,
                    )
                )
            elif nd.op == "call_module":
                mod = gm.get_submodule(str(nd.target))
                arg_specs = tuple(
                    _encode_arg_spec(a, node_to_slot, fx.Node) for a in nd.args
                )
                kwarg_specs = tuple(
                    (k, _encode_arg_spec(v, node_to_slot, fx.Node))
                    for k, v in nd.kwargs.items()
                )
                raw_steps.append(("ext_mod", mod, arg_specs, kwarg_specs, out_slot))
            else:
                raise NotImplementedError(
                    f"Unsupported FX node op {nd.op!r} in compile_fx_hybrid"
                )

    output_spec = _encode_arg_spec(output_node.args[0], node_to_slot, fx.Node)

    # Step 5: Compute exact last-use step per slot for eager VRAM release.
    def _referenced_slots(spec: typing.Any, out: set[int]) -> None:
        tag = spec[0]
        if tag == 0:
            out.add(spec[1])
        elif tag in (2, 3):
            for x in spec[1]:
                _referenced_slots(x, out)
        elif tag == 4:
            for _, v in spec[1]:
                _referenced_slots(v, out)

    last_use = [-1] * next_slot
    for s_idx, step in enumerate(raw_steps):
        refs: set[int] = set()
        kind = step[0]
        if kind == "cluster":
            refs.update(step[2])
        elif kind in ("ext_fn", "ext_mod"):
            for a in step[2]:
                _referenced_slots(a, refs)
            for _, v in step[3]:
                _referenced_slots(v, refs)
        elif kind == "ext_method":
            _referenced_slots(step[2], refs)
            for a in step[3]:
                _referenced_slots(a, refs)
            for _, v in step[4]:
                _referenced_slots(v, refs)
        for r in refs:
            last_use[r] = s_idx

    out_refs: set[int] = set()
    _referenced_slots(output_spec, out_refs)
    for r in out_refs:
        last_use[r] = len(raw_steps)

    # Do not free input placeholders or persistent get_attr slots mid-step.
    # Also free any produced slot whose last_use is -1 immediately on its producer step.
    protected = set(range(len(placeholders))) | {s for s, _ in attr_slots}
    free_by_step: list[list[int]] = [[] for _ in range(len(raw_steps))]
    produced_at: dict[int, int] = {}
    for s_idx, step in enumerate(raw_steps):
        if step[0] == "cluster":
            for o_slot in step[3]:
                produced_at[o_slot] = s_idx
        elif step[0] in ("ext_fn", "ext_mod"):
            produced_at[step[4]] = s_idx
        elif step[0] == "ext_method":
            produced_at[step[5]] = s_idx
    for slot_id, lu in enumerate(last_use):
        if slot_id in protected:
            continue
        if 0 <= lu < len(raw_steps):
            free_by_step[lu].append(slot_id)
        elif lu == -1 and slot_id in produced_at:
            free_by_step[produced_at[slot_id]].append(slot_id)

    final_steps = tuple(
        (*step, tuple(free_by_step[s_idx])) for s_idx, step in enumerate(raw_steps)
    )

    summary = HybridCompileSummary(
        n_total_ops=len(compute_nodes),
        n_gc_ops=n_gc_ops,
        n_external_ops=n_ext_ops,
        n_fallback_ops=n_fallback_ops,
        clusters=cluster_reports,
        external_op_counts=dict(ext_op_counter.most_common()),
    )

    return HybridCompiledGraph(
        n_placeholders=len(placeholders),
        n_slots=next_slot,
        attr_slots=tuple(attr_slots),
        steps=final_steps,
        output_spec=output_spec,
        slot_last_step=tuple(last_use),
        summary=summary,
        shared_workspace=shared_workspace,
    )
