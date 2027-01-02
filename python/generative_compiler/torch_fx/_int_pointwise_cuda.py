"""Generic CUDA kernel fuser for pure integer/bool/cast pointwise FX subgraphs.

Compiles maximal acyclic same-shape subgraphs of PyTorch Core ATen integer/bool
pointwise operations (comparisons, integer arithmetic, ``where``, logical ops,
and dtype casts) into a single cached CUDA shared library that reads and writes
PyTorch device pointers directly (zero-copy) on ``torch.cuda.current_stream()``.

Because every fused kernel executes asynchronously on PyTorch's active CUDA
stream with zero host synchronization, fused integer subgraphs capture cleanly
inside whole-graph ``torch.cuda.CUDAGraph`` replays alongside native TensorIR
clusters and external custom ops.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import typing
from pathlib import Path

from ..tensor.native_jit import (
    _default_cache_dir,
    _find_nvcc,
    _resolve_nvcc_arch_flags,
)

# Pure pointwise ATen ops supported by the generic integer/bool CUDA fuser.
INT_POINTWISE_ATEN_OPS: frozenset[str] = frozenset(
    {
        "aten._to_copy.default",
        "aten.abs.default",
        "aten.add.Scalar",
        "aten.add.Tensor",
        "aten.bitwise_and.Tensor",
        "aten.bitwise_not.default",
        "aten.bitwise_or.Tensor",
        "aten.clamp.default",
        "aten.eq.Scalar",
        "aten.eq.Tensor",
        "aten.full_like.default",
        "aten.ge.Scalar",
        "aten.ge.Tensor",
        "aten.gt.Scalar",
        "aten.gt.Tensor",
        "aten.le.Scalar",
        "aten.le.Tensor",
        "aten.logical_and.default",
        "aten.logical_not.default",
        "aten.logical_or.default",
        "aten.lt.Scalar",
        "aten.lt.Tensor",
        "aten.maximum.default",
        "aten.minimum.default",
        "aten.mul.Scalar",
        "aten.mul.Tensor",
        "aten.ne.Scalar",
        "aten.ne.Tensor",
        "aten.neg.default",
        "aten.ones_like.default",
        "aten.sub.Scalar",
        "aten.sub.Tensor",
        "aten.where.self",
        "aten.zeros_like.default",
    }
)


def _dtype_to_c(dt: typing.Any, torch: typing.Any) -> str | None:
    if dt == torch.int64:
        return "int64_t"
    if dt == torch.int32:
        return "int32_t"
    if dt == torch.bool:
        return "uint8_t"
    if dt == torch.float32:
        return "float"
    if dt == torch.float64:
        return "double"
    return None


def _dtype_name(dt: typing.Any, torch: typing.Any) -> str:
    if dt == torch.int64:
        return "int64"
    if dt == torch.int32:
        return "int32"
    if dt == torch.bool:
        return "bool"
    if dt == torch.float32:
        return "float32"
    if dt == torch.float64:
        return "float64"
    raise ValueError(f"Unsupported dtype {dt!r}")


def _shape_key(
    val: typing.Any,
    torch: typing.Any,
    safe_parse_symint: typing.Callable[
        [typing.Any, typing.Any], tuple[bool, tuple[str, int] | None]
    ],
) -> tuple[typing.Any, ...] | None:
    """Return a canonical hashable shape key for a FakeTensor/Tensor, or None."""
    if not isinstance(val, torch.Tensor):
        return None
    if _dtype_to_c(val.dtype, torch) is None:
        return None
    key: list[typing.Any] = []
    for d in val.shape:
        ok, parsed = safe_parse_symint(d, torch)
        if not ok:
            return None
        if parsed is None:
            iv = int(d)
            if iv <= 0:
                return None
            key.append(iv)
        else:
            key.append(parsed)
    return tuple(key)


def _is_scalar_shape_key(sk: tuple[typing.Any, ...]) -> bool:
    return all(isinstance(d, int) and d == 1 for d in sk)


def is_fusable_int_pointwise_node(
    node: typing.Any,
    torch: typing.Any,
    node_meta_val: typing.Callable[[typing.Any], typing.Any],
    safe_parse_symint: typing.Callable[
        [typing.Any, typing.Any], tuple[bool, tuple[str, int] | None]
    ],
) -> tuple[bool, tuple[typing.Any, ...] | None]:
    """Return ``(ok, shape_key)`` if an external FX node is fusable in a CUDA int pointwise kernel."""
    if node.op != "call_function":
        return False, None
    tname = str(node.target)
    if tname not in INT_POINTWISE_ATEN_OPS:
        return False, None
    out_val = node_meta_val(node)
    out_sk = _shape_key(out_val, torch, safe_parse_symint)
    if out_sk is None or _is_scalar_shape_key(out_sk):
        return False, None
    # Reject cross-device _to_copy (only fuse same-device CUDA casts/copies).
    if tname == "aten._to_copy.default":
        dev_kw = node.kwargs.get("device")
        if dev_kw is not None and getattr(dev_kw, "type", str(dev_kw)) != "cuda":
            return False, None
        src_val = (
            node_meta_val(node.args[0])
            if node.args and hasattr(node.args[0], "meta")
            else None
        )
        if isinstance(src_val, torch.Tensor) and src_val.device.type != "cuda":
            return False, None
    if isinstance(out_val, torch.Tensor) and out_val.device.type != "cuda":
        return False, None
    # Reject unsupported kwargs (e.g. non-1 alpha on add/sub is handled explicitly).
    if tname in (
        "aten.add.Tensor",
        "aten.sub.Tensor",
        "aten.add.Scalar",
        "aten.sub.Scalar",
    ):
        alpha = node.kwargs.get("alpha", 1)
        if not isinstance(alpha, (int, float)):
            return False, None

    # Every tensor input must match out_sk exactly or be a 1-element scalar tensor.
    # Every non-tensor FX node input must be a scalar int/SymInt/float/bool.
    for inp in node.all_input_nodes:
        iv = node_meta_val(inp)
        if isinstance(iv, torch.Tensor):
            if iv.device.type != "cuda":
                return False, None
            isk = _shape_key(iv, torch, safe_parse_symint)
            if isk is None:
                return False, None
            if isk != out_sk and not _is_scalar_shape_key(isk):
                return False, None
        elif isinstance(iv, (int, float, bool, torch.SymInt)):
            continue
        else:
            return False, None
    return True, out_sk


def _c_literal(val: typing.Any, c_ty: str) -> str:
    if c_ty == "uint8_t":
        return "1u" if bool(val) else "0u"
    if c_ty == "int64_t":
        return f"static_cast<int64_t>({int(val)}LL)"
    if c_ty == "int32_t":
        return f"static_cast<int32_t>({int(val)})"
    if c_ty == "float":
        return f"static_cast<float>({float(val)!r})"
    return f"static_cast<double>({float(val)!r})"


def _promote_c_type(t1: str, t2: str) -> str:
    order = {"uint8_t": 0, "int32_t": 1, "int64_t": 2, "float": 3, "double": 4}
    return t1 if order[t1] >= order[t2] else t2


def emit_int_pointwise_kernel_source(
    kernel_name: str,
    group_nodes: typing.Sequence[typing.Any],
    tensor_inputs: typing.Sequence[tuple[typing.Any, str, bool]],
    scalar_inputs: typing.Sequence[tuple[typing.Any, str]],
    group_outputs: typing.Sequence[tuple[typing.Any, str]],
    *,
    torch: typing.Any,
    node_meta_val: typing.Callable[[typing.Any], typing.Any],
) -> str:
    """Emit CUDA C++ kernel + extern 'C' launcher for one fused pointwise subgraph."""
    params: list[str] = ["int64_t n"]
    call_args: list[str] = ["n"]
    c_params: list[str] = ["int64_t n"]
    for idx, (_nd, c_ty, _is_scalar) in enumerate(tensor_inputs):
        params.append(f"const {c_ty}* __restrict__ in_{idx}")
        c_params.append(f"const void* in_{idx}")
        call_args.append(f"static_cast<const {c_ty}*>(in_{idx})")
    for idx, (_nd, c_ty) in enumerate(scalar_inputs):
        params.append(f"{c_ty} sc_{idx}")
        c_params.append(f"{c_ty} sc_{idx}")
        call_args.append(f"sc_{idx}")
    for idx, (_nd, c_ty) in enumerate(group_outputs):
        params.append(f"{c_ty}* __restrict__ out_{idx}")
        c_params.append(f"void* out_{idx}")
        call_args.append(f"static_cast<{c_ty}*>(out_{idx})")
    c_params.append("void* stream_ptr")

    var_name: dict[typing.Any, str] = {}
    var_type: dict[typing.Any, str] = {}
    lines: list[str] = [
        "  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i >= n) return;",
    ]
    for idx, (nd, c_ty, is_sc) in enumerate(tensor_inputs):
        v = f"t_in_{idx}"
        load_idx = "0" if is_sc else "i"
        lines.append(f"  const {c_ty} {v} = in_{idx}[{load_idx}];")
        var_name[nd] = v
        var_type[nd] = c_ty
    for idx, (nd, c_ty) in enumerate(scalar_inputs):
        var_name[nd] = f"sc_{idx}"
        var_type[nd] = c_ty

    def _arg_expr(arg: typing.Any, hint_ty: str) -> tuple[str, str]:
        if arg in var_name:
            return var_name[arg], var_type[arg]
        return _c_literal(arg, hint_ty), hint_ty

    for step_i, nd in enumerate(group_nodes):
        out_val = node_meta_val(nd)
        out_cty = _dtype_to_c(out_val.dtype, torch)
        assert out_cty is not None
        v = f"v_{step_i}"
        tname = str(nd.target)
        args = nd.args

        if tname in (
            "aten.zeros_like.default",
            "aten.ones_like.default",
            "aten.full_like.default",
        ):
            fill = (
                0
                if tname == "aten.zeros_like.default"
                else (1 if tname == "aten.ones_like.default" else args[1])
            )
            expr = _c_literal(fill, out_cty)
        elif tname == "aten._to_copy.default":
            e0, _ = _arg_expr(args[0], out_cty)
            expr = (
                f"static_cast<uint8_t>(({e0}) != 0)"
                if out_cty == "uint8_t"
                else f"static_cast<{out_cty}>({e0})"
            )
        elif tname == "aten.neg.default":
            e0, _ = _arg_expr(args[0], out_cty)
            expr = f"static_cast<{out_cty}>(-({e0}))"
        elif tname == "aten.abs.default":
            e0, _ = _arg_expr(args[0], out_cty)
            expr = f"(({e0}) < static_cast<{out_cty}>(0) ? static_cast<{out_cty}>(-({e0})) : ({e0}))"
        elif tname in ("aten.logical_not.default", "aten.bitwise_not.default"):
            e0, t0 = _arg_expr(args[0], out_cty)
            expr = (
                f"static_cast<uint8_t>(!({e0}))"
                if out_cty == "uint8_t"
                else f"static_cast<{out_cty}>(~({e0}))"
            )
        elif tname in ("aten.logical_and.default", "aten.bitwise_and.Tensor"):
            e0, _ = _arg_expr(args[0], out_cty)
            e1, _ = _arg_expr(args[1], out_cty)
            expr = (
                f"static_cast<uint8_t>(({e0}) && ({e1}))"
                if out_cty == "uint8_t"
                else f"static_cast<{out_cty}>(({e0}) & ({e1}))"
            )
        elif tname in ("aten.logical_or.default", "aten.bitwise_or.Tensor"):
            e0, _ = _arg_expr(args[0], out_cty)
            e1, _ = _arg_expr(args[1], out_cty)
            expr = (
                f"static_cast<uint8_t>(({e0}) || ({e1}))"
                if out_cty == "uint8_t"
                else f"static_cast<{out_cty}>(({e0}) | ({e1}))"
            )
        elif tname in (
            "aten.lt.Scalar",
            "aten.lt.Tensor",
            "aten.le.Scalar",
            "aten.le.Tensor",
            "aten.gt.Scalar",
            "aten.gt.Tensor",
            "aten.ge.Scalar",
            "aten.ge.Tensor",
            "aten.eq.Scalar",
            "aten.eq.Tensor",
            "aten.ne.Scalar",
            "aten.ne.Tensor",
        ):
            op_map = {
                "aten.lt": "<",
                "aten.le": "<=",
                "aten.gt": ">",
                "aten.ge": ">=",
                "aten.eq": "==",
                "aten.ne": "!=",
            }
            op = op_map[tname.rsplit(".", 1)[0]]
            e0, t0 = _arg_expr(args[0], "int64_t")
            e1, t1 = _arg_expr(args[1], t0)
            pt = _promote_c_type(t0, t1)
            expr = f"static_cast<uint8_t>(static_cast<{pt}>({e0}) {op} static_cast<{pt}>({e1}))"
        elif tname in (
            "aten.add.Tensor",
            "aten.add.Scalar",
            "aten.sub.Tensor",
            "aten.sub.Scalar",
            "aten.mul.Tensor",
            "aten.mul.Scalar",
        ):
            e0, _ = _arg_expr(args[0], out_cty)
            e1, _ = _arg_expr(args[1], out_cty)
            alpha = nd.kwargs.get("alpha", 1)
            rhs = (
                f"(static_cast<{out_cty}>({e1}) * {_c_literal(alpha, out_cty)})"
                if alpha != 1
                else f"static_cast<{out_cty}>({e1})"
            )
            if tname.startswith("aten.add"):
                expr = f"static_cast<{out_cty}>(static_cast<{out_cty}>({e0}) + {rhs})"
            elif tname.startswith("aten.sub"):
                expr = f"static_cast<{out_cty}>(static_cast<{out_cty}>({e0}) - {rhs})"
            else:
                expr = f"static_cast<{out_cty}>(static_cast<{out_cty}>({e0}) * static_cast<{out_cty}>({e1}))"
        elif tname == "aten.where.self":
            ec, _ = _arg_expr(args[0], "uint8_t")
            ea, _ = _arg_expr(args[1], out_cty)
            eb, _ = _arg_expr(args[2], out_cty)
            expr = f"(({ec}) ? static_cast<{out_cty}>({ea}) : static_cast<{out_cty}>({eb}))"
        elif tname in ("aten.minimum.default", "aten.maximum.default"):
            e0, _ = _arg_expr(args[0], out_cty)
            e1, _ = _arg_expr(args[1], out_cty)
            cmp_op = "<" if tname == "aten.minimum.default" else ">"
            expr = f"(static_cast<{out_cty}>({e0}) {cmp_op} static_cast<{out_cty}>({e1}) ? static_cast<{out_cty}>({e0}) : static_cast<{out_cty}>({e1}))"
        elif tname == "aten.clamp.default":
            e0, _ = _arg_expr(args[0], out_cty)
            cur = f"static_cast<{out_cty}>({e0})"
            lo = args[1] if len(args) > 1 else nd.kwargs.get("min")
            hi = args[2] if len(args) > 2 else nd.kwargs.get("max")
            if lo is not None:
                elo, _ = _arg_expr(lo, out_cty)
                cur = f"(({cur}) < static_cast<{out_cty}>({elo}) ? static_cast<{out_cty}>({elo}) : ({cur}))"
            if hi is not None:
                ehi, _ = _arg_expr(hi, out_cty)
                cur = f"(({cur}) > static_cast<{out_cty}>({ehi}) ? static_cast<{out_cty}>({ehi}) : ({cur}))"
            expr = cur
        else:
            raise NotImplementedError(f"Unsupported int pointwise op {tname!r}")

        lines.append(f"  const {out_cty} {v} = {expr};")
        var_name[nd] = v
        var_type[nd] = out_cty

    for idx, (o_nd, c_ty) in enumerate(group_outputs):
        lines.append(f"  out_{idx}[i] = static_cast<{c_ty}>({var_name[o_nd]});")

    body = "\n".join(lines)
    return f"""
__global__ void __launch_bounds__(256) {kernel_name}_kernel({", ".join(params)}) {{
{body}
}}

extern "C" int {kernel_name}_launch({", ".join(c_params)}) {{
  if (n <= 0) return 0;
  const unsigned int blocks = static_cast<unsigned int>((n + 255LL) / 256LL);
  {kernel_name}_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream_ptr)>>>({", ".join(call_args)});
  return 0;
}}
"""


def compile_int_pointwise_bundle(
    kernel_sources: typing.Sequence[str],
    *,
    target: str = "sm_80",
    cache_dir: str | None = None,
) -> ctypes.CDLL:
    """Compile all fused integer/bool pointwise kernels for one graph into a single cached .so."""
    full_src = "#include <cuda_runtime.h>\n#include <cstdint>\n\n" + "\n".join(
        kernel_sources
    )
    nvcc = _find_nvcc()
    if nvcc is None:
        raise RuntimeError(
            "No nvcc compiler found for fused integer pointwise CUDA kernels"
        )
    norm_arch = target.strip().lower()
    if not norm_arch.startswith("sm_"):
        norm_arch = f"sm_{norm_arch}"
    arch_flags = _resolve_nvcc_arch_flags(nvcc, norm_arch)
    h = hashlib.sha256()
    h.update(b"int_pw_v1:")
    h.update(nvcc.encode("utf-8"))
    h.update(" ".join(arch_flags).encode("utf-8"))
    h.update(full_src.encode("utf-8"))
    key = h.hexdigest()[:20]

    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    so_path = cdir / f"int_pw_{key}.so"
    if not so_path.is_file():
        cu_path = cdir / f"int_pw_{key}.cu"
        tmp_so = cdir / f"int_pw_{key}.{os.getpid()}.tmp.so"
        cu_path.write_text(full_src, encoding="utf-8")
        cmd = [
            nvcc,
            "-O3",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            *arch_flags,
            str(cu_path),
            "-o",
            str(tmp_so),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            tmp_so.unlink(missing_ok=True)
            raise RuntimeError(
                f"nvcc failed compiling fused integer pointwise bundle:\n{proc.stderr[:800]}"
            )
        os.replace(tmp_so, so_path)
    return ctypes.CDLL(str(so_path))


def make_int_pointwise_runner(
    lib: ctypes.CDLL,
    kernel_name: str,
    *,
    ref_tensor_in_idx: int,
    scalar_c_types: tuple[str, ...],
    output_torch_dtypes: tuple[typing.Any, ...],
    n_tensor_inputs: int,
    torch: typing.Any,
) -> typing.Callable[..., typing.Any]:
    """Wrap a compiled fused integer pointwise launcher into a fast zero-copy callable."""
    fn = getattr(lib, f"{kernel_name}_launch")
    c_type_map = {
        "int64_t": ctypes.c_int64,
        "int32_t": ctypes.c_int32,
        "uint8_t": ctypes.c_uint8,
        "float": ctypes.c_float,
        "double": ctypes.c_double,
    }
    fn.argtypes = (
        [ctypes.c_int64]
        + [ctypes.c_void_p] * n_tensor_inputs
        + [c_type_map[t] for t in scalar_c_types]
        + [ctypes.c_void_p] * len(output_torch_dtypes)
        + [ctypes.c_void_p]
    )
    fn.restype = ctypes.c_int
    n_out = len(output_torch_dtypes)
    n_sc = len(scalar_c_types)
    sc_casters = tuple(
        float if t in ("float", "double") else int for t in scalar_c_types
    )

    def _run(*args: typing.Any) -> typing.Any:
        t_ins: list[typing.Any] = []
        t_ptrs: list[int] = []
        for idx in range(n_tensor_inputs):
            t = args[idx]
            if not t.is_contiguous():
                t = t.contiguous()
            t_ins.append(t)
            t_ptrs.append(int(t.data_ptr()))
        ref_t = t_ins[ref_tensor_in_idx]
        ref_shape = ref_t.shape
        n_elem = int(ref_t.numel())
        dev = ref_t.device
        sc_vals = [sc_casters[k](args[n_tensor_inputs + k]) for k in range(n_sc)]
        outs = [
            torch.empty(ref_shape, dtype=dt, device=dev) for dt in output_torch_dtypes
        ]
        out_ptrs = [int(o.data_ptr()) for o in outs]
        stream = int(torch.cuda.current_stream(dev).cuda_stream)
        fn(n_elem, *t_ptrs, *sc_vals, *out_ptrs, stream)
        return tuple(outs) if n_out > 1 else outs[0]

    # Keep CDLL alive for the lifetime of the callable.
    _run_any = typing.cast("typing.Any", _run)
    _run_any._int_pw_lib = lib
    return _run
