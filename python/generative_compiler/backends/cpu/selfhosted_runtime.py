"""Self-hosted zero-NumPy native CPU execution runtime for TensorIR and ``low_ir``.

Proves that ``generative-compiler`` can compile and execute TensorIR programs
(elementwise, einsum, reductions, reverse-mode AD, dynamic shapes, dense linear
algebra) and ``low_ir`` modules natively on CPU using **100% Python stdlib**
with zero ``numpy`` dependency (even under ``sys.modules["numpy"] = None``).

Key components:

- :class:`HostTensor`: pure-stdlib typed N-D contiguous tensor buffer backed by
  ``bytearray`` + ``ctypes`` with ``__array_interface__`` for zero-copy NumPy
  interoperability without importing NumPy.
- :class:`SelfHostedCpuModule` / :func:`compile_selfhosted_cpu`: compiles a
  :class:`~generative_compiler.ir.program.Program` or
  :class:`~generative_compiler.backends.export.DynamicProgram` to a cached
  native C++17 shared library (using ``ccache`` when available) and binds the
  canonical ``<prefix>model_*`` C ABI via ``ctypes.CDLL``.
- :class:`SelfHostedLowIrModule` / :func:`compile_selfhosted_low_ir`: compiles
  any :class:`~generative_compiler.low_ir.ir.LowIrModule` directly via
  ``compile_low_ir_for_target(module, "cpp", emit_launch_wrappers=False)`` and
  invokes every emitted ``extern "C"`` kernel with ``HostTensor`` buffers,
  nullable ``None`` pointers, and typed scalars.
- :func:`eval_program_selfhosted`: one-call self-hosted compile-and-run helper.

Strictly target-isolated from CUDA and strictly stdlib-only (no NumPy imports).
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from generative_compiler.common.paths import asset_path

from ...ir.dynamic_symbolic import _parse_dynamic_axis_spec
from ...ir.program import Program

if typing.TYPE_CHECKING:
    from typing_extensions import Self

    from ...ir.dynamic_symbolic import DynamicAxisSpec
    from ...low_ir.ir import KernelParam, LowIrModule, ScalarType
    from ...low_ir.target_backend import TargetCodegenArtifact
    from ..export import DynamicProgramLike


# ---------------------------------------------------------------------------
# Pure-Stdlib Dtype Metadata & Conversion Helpers
# ---------------------------------------------------------------------------

_HOST_ENDIAN: str = "<" if sys.byteorder == "little" else ">"


@dataclass(frozen=True, slots=True)
class _DtypeSpec:
    """Storage layout metadata for one supported :class:`HostTensor` dtype."""

    name: str
    itemsize: int
    struct_char: str
    typestr: str
    is_complex: bool = False
    is_float: bool = False
    is_int: bool = False
    is_bool: bool = False


_DTYPE_SPECS: dict[str, _DtypeSpec] = {
    "float32": _DtypeSpec("float32", 4, "f", f"{_HOST_ENDIAN}f4", is_float=True),
    "float64": _DtypeSpec("float64", 8, "d", f"{_HOST_ENDIAN}f8", is_float=True),
    "int32": _DtypeSpec("int32", 4, "i", f"{_HOST_ENDIAN}i4", is_int=True),
    "int64": _DtypeSpec("int64", 8, "q", f"{_HOST_ENDIAN}i8", is_int=True),
    "uint8": _DtypeSpec("uint8", 1, "B", "|u1", is_int=True),
    "bool": _DtypeSpec("bool", 1, "?", "|b1", is_bool=True),
    "complex64": _DtypeSpec("complex64", 8, "f", f"{_HOST_ENDIAN}c8", is_complex=True),
    "complex128": _DtypeSpec(
        "complex128", 16, "d", f"{_HOST_ENDIAN}c16", is_complex=True
    ),
}

_DTYPE_ALIASES: dict[str, str] = {
    "f32": "float32",
    "float": "float32",
    "f64": "float64",
    "double": "float64",
    "i32": "int32",
    "i64": "int64",
    "u8": "uint8",
    "bool_": "bool",
    "c64": "complex64",
    "c128": "complex128",
}

_SUPPORTED_DTYPES_STR = ", ".join(sorted(_DTYPE_SPECS))


def _normalize_dtype(dtype: str) -> _DtypeSpec:
    if not isinstance(dtype, str):
        raise TypeError(f"dtype must be a str, got {type(dtype).__name__}")
    canon = _DTYPE_ALIASES.get(dtype, dtype)
    spec = _DTYPE_SPECS.get(canon)
    if spec is None:
        raise ValueError(
            f"Unsupported HostTensor dtype {dtype!r}; "
            f"supported dtypes: {_SUPPORTED_DTYPES_STR}"
        )
    return spec


def _normalize_shape(shape: Sequence[int]) -> tuple[int, ...]:
    dims: list[int] = []
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise TypeError(f"shape dimensions must be non-negative ints, got {dim!r}")
        if dim < 0:
            raise ValueError(f"shape dimensions must be non-negative, got {dim}")
        dims.append(dim)
    return tuple(dims)


def _coerce_scalar_for_spec(
    value: typing.Any, spec: _DtypeSpec
) -> int | float | bool | complex:
    if spec.is_bool:
        return bool(value)
    if spec.is_int:
        if isinstance(value, complex):
            raise TypeError(f"Cannot convert complex value {value!r} to {spec.name}")
        return int(value)
    if spec.is_float:
        if isinstance(value, complex):
            raise TypeError(f"Cannot convert complex value {value!r} to {spec.name}")
        return float(value)
    return complex(value)


def _pack_flat_values(values: Sequence[typing.Any], spec: _DtypeSpec) -> bytearray:
    n = len(values)
    if n == 0:
        return bytearray()
    if spec.is_complex:
        interleaved: list[float] = []
        for v in values:
            c = complex(v)
            interleaved.append(c.real)
            interleaved.append(c.imag)
        return bytearray(struct.pack(f"={2 * n}{spec.struct_char}", *interleaved))
    if spec.is_bool:
        return bytearray(struct.pack(f"={n}?", *(bool(v) for v in values)))
    if spec.is_int:
        coerced_ints: list[int] = []
        for v in values:
            if isinstance(v, complex):
                raise TypeError(f"Cannot convert complex value {v!r} to {spec.name}")
            coerced_ints.append(int(v))
        return bytearray(struct.pack(f"={n}{spec.struct_char}", *coerced_ints))
    coerced_floats: list[float] = []
    for v in values:
        if isinstance(v, complex):
            raise TypeError(f"Cannot convert complex value {v!r} to {spec.name}")
        coerced_floats.append(float(v))
    return bytearray(struct.pack(f"={n}{spec.struct_char}", *coerced_floats))


def _unpack_flat_bytes(
    buf: bytearray | bytes | memoryview,
    size: int,
    spec: _DtypeSpec,
    *,
    endian: str = "=",
) -> list[int | float | bool | complex]:
    if size == 0:
        return []
    if spec.is_complex:
        raw = struct.unpack(f"{endian}{2 * size}{spec.struct_char}", buf)
        return [complex(raw[2 * i], raw[2 * i + 1]) for i in range(size)]
    return list(struct.unpack(f"{endian}{size}{spec.struct_char}", buf))


def _parse_pep3118_format(fmt: str, itemsize: int) -> tuple[str | None, str]:
    """Map a PEP 3118 ``memoryview.format`` string to ``(dtype_name, struct_endian)``."""
    endian = "="
    code = fmt
    if code and code[0] in ("@", "=", "<", ">", "!"):
        prefix = code[0]
        code = code[1:]
        if prefix == "@":
            endian = "="
        elif prefix == "!":
            endian = ">"
        else:
            endian = prefix

    if code == "f" and itemsize == 4:
        return "float32", endian
    if code == "d" and itemsize == 8:
        return "float64", endian
    if code == "i" and itemsize == 4:
        return "int32", endian
    if code == "l":
        if itemsize == 4:
            return "int32", endian
        if itemsize == 8:
            return "int64", endian
    if code == "q" and itemsize == 8:
        return "int64", endian
    if code == "B" and itemsize == 1:
        return "uint8", endian
    if code == "?" and itemsize == 1:
        return "bool", endian
    if code == "Zf" and itemsize == 8:
        return "complex64", endian
    if code == "Zd" and itemsize == 16:
        return "complex128", endian
    return None, endian


def _is_native_endian(endian: str) -> bool:
    return endian in ("=", _HOST_ENDIAN)


def _infer_nested_list(nested: typing.Any) -> tuple[tuple[int, ...], list[typing.Any]]:
    """Infer rectangular shape and flattened elements from nested Python lists/tuples."""
    if not isinstance(nested, (list, tuple)):
        return (), [nested]
    n = len(nested)
    if n == 0:
        return (0,), []
    first_shape, first_flat = _infer_nested_list(nested[0])
    flat: list[typing.Any] = list(first_flat)
    for idx in range(1, n):
        sub_shape, sub_flat = _infer_nested_list(nested[idx])
        if sub_shape != first_shape:
            raise ValueError(
                f"Ragged nested sequence: element 0 has shape {first_shape}, "
                f"element {idx} has shape {sub_shape}"
            )
        flat.extend(sub_flat)
    return (n, *first_shape), flat


def _reshape_flat_to_list(
    flat: Sequence[typing.Any], shape: tuple[int, ...]
) -> typing.Any:
    if not shape:
        return flat[0]
    if len(shape) == 1:
        return list(flat)
    dim0 = shape[0]
    tail = shape[1:]
    stride = math.prod(tail)
    if stride == 0:
        return [_reshape_flat_to_list((), tail) for _ in range(dim0)]
    return [
        _reshape_flat_to_list(flat[i * stride : (i + 1) * stride], tail)
        for i in range(dim0)
    ]


# ---------------------------------------------------------------------------
# HostTensor: Pure-Stdlib Typed N-D Tensor Buffer
# ---------------------------------------------------------------------------


class HostTensor:
    """Pure-stdlib contiguous N-D typed tensor buffer with raw native pointer access.

    Backed by a pinned ``bytearray`` and an attached ``ctypes`` byte-array view
    so :attr:`data_ptr` stays valid for the lifetime of the tensor without
    requiring ``numpy``. Exposes :attr:`__array_interface__` (version 3) for
    zero-copy interoperability with NumPy whenever NumPy is installed.
    """

    __slots__ = (
        "_buf",
        "_c_view",
        "_data_ptr",
        "_dtype_spec",
        "_nbytes",
        "_shape",
        "_size",
    )

    def __init__(
        self,
        shape: Sequence[int],
        dtype: str = "float64",
        *,
        data: bytearray | bytes | None = None,
        _take_buffer: bool = False,
    ) -> None:
        self._shape: tuple[int, ...] = _normalize_shape(shape)
        self._dtype_spec: _DtypeSpec = _normalize_dtype(dtype)
        self._size: int = math.prod(self._shape)
        self._nbytes: int = self._size * self._dtype_spec.itemsize
        if data is None:
            buf = bytearray(self._nbytes)
        else:
            if len(data) != self._nbytes:
                raise ValueError(
                    f"Buffer byte length mismatch for shape={self._shape}, "
                    f"dtype={self._dtype_spec.name!r}: got {len(data)}, "
                    f"expected {self._nbytes}"
                )
            buf = (
                data
                if (_take_buffer and isinstance(data, bytearray))
                else bytearray(data)
            )
        self._buf: bytearray = buf
        # Pin the bytearray storage with a ctypes view so its native address
        # cannot move while this HostTensor is alive.
        if self._nbytes > 0:
            c_view = (ctypes.c_ubyte * self._nbytes).from_buffer(self._buf)
            self._c_view: ctypes.Array[ctypes.c_ubyte] | None = c_view
            self._data_ptr: int = int(ctypes.addressof(c_view))
        else:
            self._c_view = None
            self._data_ptr = 0

    @property
    def shape(self) -> tuple[int, ...]:
        """Tuple of axis extents."""
        return self._shape

    @property
    def ndim(self) -> int:
        """Number of tensor dimensions."""
        return len(self._shape)

    @property
    def dtype(self) -> str:
        """Canonical TensorIR dtype name (e.g. ``'float64'``, ``'int64'``)."""
        return self._dtype_spec.name

    @property
    def size(self) -> int:
        """Total number of scalar elements."""
        return self._size

    @property
    def itemsize(self) -> int:
        """Element storage size in bytes."""
        return self._dtype_spec.itemsize

    @property
    def nbytes(self) -> int:
        """Total buffer size in bytes."""
        return self._nbytes

    @property
    def data_ptr(self) -> int:
        """Native memory address of element 0 (``0`` for 0-byte empty tensors)."""
        return self._data_ptr

    @property
    def raw_bytes(self) -> bytes:
        """Immutable ``bytes`` copy of the contiguous buffer contents."""
        return bytes(self._buf)

    @property
    def __array_interface__(self) -> dict[str, typing.Any]:
        """NumPy Array Interface v3 descriptor for zero-copy views without importing NumPy."""
        return {
            "shape": self._shape,
            "typestr": self._dtype_spec.typestr,
            "data": (self._data_ptr, False),
            "strides": None,
            "version": 3,
        }

    # --- Constructors -------------------------------------------------------

    @classmethod
    def zeros(cls, shape: Sequence[int], dtype: str = "float64") -> HostTensor:
        """Allocate a zero-initialized ``HostTensor``."""
        return cls(shape, dtype=dtype)

    @classmethod
    def ones(cls, shape: Sequence[int], dtype: str = "float64") -> HostTensor:
        """Allocate a ``HostTensor`` filled with ``1`` (or ``True`` for ``bool``)."""
        spec = _normalize_dtype(dtype)
        one: int | float | bool | complex = True if spec.is_bool else 1
        return cls.full(shape, one, dtype=spec.name)

    @classmethod
    def full(
        cls,
        shape: Sequence[int],
        value: bool | complex,
        dtype: str = "float64",
    ) -> HostTensor:
        """Allocate a ``HostTensor`` filled with a constant scalar ``value``."""
        norm_shape = _normalize_shape(shape)
        spec = _normalize_dtype(dtype)
        size = math.prod(norm_shape)
        if size == 0:
            return cls(norm_shape, dtype=spec.name)
        coerced = _coerce_scalar_for_spec(value, spec)
        elem_bytes = bytes(_pack_flat_values([coerced], spec))
        buf = bytearray(elem_bytes * size)
        return cls(norm_shape, dtype=spec.name, data=buf, _take_buffer=True)

    @classmethod
    def from_flat(
        cls,
        values: Sequence[typing.Any] | typing.Iterable[typing.Any],
        shape: Sequence[int],
        dtype: str = "float64",
    ) -> HostTensor:
        """Construct a ``HostTensor`` from a flat iterable of scalar values and ``shape``."""
        norm_shape = _normalize_shape(shape)
        spec = _normalize_dtype(dtype)
        vals = values if isinstance(values, (list, tuple)) else list(values)
        expected = math.prod(norm_shape)
        if len(vals) != expected:
            raise ValueError(
                f"Expected {expected} elements for shape {norm_shape}, got {len(vals)}"
            )
        buf = _pack_flat_values(vals, spec)
        return cls(norm_shape, dtype=spec.name, data=buf, _take_buffer=True)

    @classmethod
    def from_list(
        cls,
        nested: typing.Any,
        dtype: str = "float64",
    ) -> HostTensor:
        """Construct a ``HostTensor`` from nested Python lists/tuples or a scalar."""
        if isinstance(nested, (str, bytes, bytearray)):
            raise TypeError(
                f"HostTensor.from_list expects nested sequences or a scalar, got {type(nested).__name__}"
            )
        shape, flat = _infer_nested_list(nested)
        return cls.from_flat(flat, shape, dtype=dtype)

    @classmethod
    def from_buffer(
        cls,
        obj: typing.Any,
        *,
        shape: Sequence[int] | None = None,
        dtype: str | None = None,
    ) -> HostTensor:
        """Construct a ``HostTensor`` from a ``HostTensor``, ``memoryview``, or PEP 3118 buffer.

        Supports ``np.ndarray``, ``array.array``, ``memoryview``, ``bytes``, and
        ``bytearray`` transparently without importing ``numpy``.
        """
        target_spec = _normalize_dtype(dtype) if dtype is not None else None

        if isinstance(obj, HostTensor):
            resolved_spec = target_spec or obj._dtype_spec
            resolved_shape = (
                _normalize_shape(shape) if shape is not None else obj._shape
            )
            if math.prod(resolved_shape) != obj._size:
                raise ValueError(
                    f"Cannot reshape HostTensor of size {obj._size} into shape {resolved_shape}"
                )
            if resolved_spec.name == obj._dtype_spec.name:
                return cls(
                    resolved_shape,
                    dtype=resolved_spec.name,
                    data=bytearray(obj._buf),
                    _take_buffer=True,
                )
            return cls.from_flat(obj.flat(), resolved_shape, dtype=resolved_spec.name)

        mv = obj if isinstance(obj, memoryview) else memoryview(obj)
        try:
            src_dtype_name, src_endian = _parse_pep3118_format(mv.format, mv.itemsize)
            is_raw_bytes_obj = isinstance(obj, (bytes, bytearray))

            # Reinterpret raw byte containers when caller explicitly supplies
            # target dtype (and optionally shape) whose byte length matches.
            if (
                is_raw_bytes_obj
                and target_spec is not None
                and target_spec.name != "uint8"
            ):
                raw_bytes = mv.tobytes(order="C")
                if shape is not None:
                    resolved_shape = _normalize_shape(shape)
                else:
                    if len(raw_bytes) % target_spec.itemsize != 0:
                        raise ValueError(
                            f"Raw buffer length {len(raw_bytes)} is not a multiple of "
                            f"{target_spec.name} itemsize ({target_spec.itemsize})"
                        )
                    resolved_shape = (len(raw_bytes) // target_spec.itemsize,)
                return cls(
                    resolved_shape,
                    dtype=target_spec.name,
                    data=bytearray(raw_bytes),
                    _take_buffer=True,
                )

            if src_dtype_name is None:
                if target_spec is None:
                    raise ValueError(
                        f"Cannot infer HostTensor dtype from PEP 3118 format {mv.format!r} "
                        f"(itemsize={mv.itemsize}); pass dtype=... explicitly"
                    )
                raw_bytes = mv.tobytes(order="C")
                mv_shape: tuple[int, ...] = (
                    (mv.nbytes // max(1, mv.itemsize),)
                    if mv.shape is None
                    else tuple(mv.shape)
                )
                resolved_shape = (
                    _normalize_shape(shape) if shape is not None else mv_shape
                )
                return cls(
                    resolved_shape,
                    dtype=target_spec.name,
                    data=bytearray(raw_bytes),
                    _take_buffer=True,
                )

            src_spec = _DTYPE_SPECS[src_dtype_name]
            resolved_spec = target_spec or src_spec
            src_shape: tuple[int, ...] = (
                (mv.nbytes // max(1, mv.itemsize),)
                if mv.shape is None
                else tuple(mv.shape)
            )
            src_size = math.prod(src_shape)
            resolved_shape = _normalize_shape(shape) if shape is not None else src_shape
            if math.prod(resolved_shape) != src_size:
                raise ValueError(
                    f"Cannot reshape buffer of size {src_size} (shape {src_shape}) "
                    f"into shape {resolved_shape}"
                )

            raw_bytes = mv.tobytes(order="C")
            if resolved_spec.name == src_spec.name and _is_native_endian(src_endian):
                return cls(
                    resolved_shape,
                    dtype=resolved_spec.name,
                    data=bytearray(raw_bytes),
                    _take_buffer=True,
                )

            unpacked = _unpack_flat_bytes(
                raw_bytes, src_size, src_spec, endian=src_endian
            )
            return cls.from_flat(unpacked, resolved_shape, dtype=resolved_spec.name)
        finally:
            if not isinstance(obj, memoryview):
                mv.release()

    # --- Extraction & Utilities --------------------------------------------

    def flat(self) -> list[int | float | bool | complex]:
        """Return all elements in row-major C order as a flat Python ``list``."""
        return _unpack_flat_bytes(self._buf, self._size, self._dtype_spec)

    def to_list(self) -> typing.Any:
        """Return contents as nested Python lists matching :attr:`shape` (or scalar if 0-D)."""
        return _reshape_flat_to_list(self.flat(), self._shape)

    def item(self) -> int | float | bool | complex:
        """Return the single Python scalar value of a 1-element tensor."""
        if self._size != 1:
            raise ValueError(
                f"item() requires a 1-element HostTensor, got shape={self._shape} "
                f"(size={self._size})"
            )
        return self.flat()[0]

    def copy(self) -> HostTensor:
        """Return a deep copy with an independent backing buffer."""
        return HostTensor(
            self._shape,
            dtype=self._dtype_spec.name,
            data=bytearray(self._buf),
            _take_buffer=True,
        )

    def __repr__(self) -> str:
        return f"HostTensor(shape={self._shape}, dtype={self._dtype_spec.name!r})"


# ---------------------------------------------------------------------------
# Native C++17 Shared Library Compiler & Atomic Content-Hashed Cache
# ---------------------------------------------------------------------------

_CACHE_LOCK = threading.RLock()
_CDLL_CACHE: dict[str, ctypes.CDLL] = {}


def _default_cache_dir() -> Path:
    env_dir = os.environ.get(
        "GENERATIVE_COMPILER_SELFHOSTED_CACHE_DIR"
    ) or os.environ.get("GENERATIVE_COMPILER_JIT_CACHE_DIR")
    if env_dir:
        base = Path(env_dir)
    else:
        base = Path(tempfile.gettempdir()) / "generative_compiler_selfhosted"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _find_cxx_compiler() -> str:
    for candidate in (os.environ.get("CXX"), "g++", "clang++", "c++"):
        if candidate:
            found = shutil.which(candidate)
            if found:
                return found
    raise RuntimeError(
        "No C++17 compiler (g++/clang++/c++) found in PATH; set CXX or install g++"
    )


def _atomic_build_shared(
    *,
    source_text: str,
    build_key: str,
    cache_dir: Path,
    compile_cmd_fn: typing.Callable[[Path, Path], list[str]],
) -> Path:
    """Compile C++17 source into a content-hashed ``.so`` atomically across processes."""
    so_path = cache_dir / f"gc_selfhosted_{build_key}.so"
    if so_path.is_file():
        return so_path

    pid_tid = f"{os.getpid()}_{threading.get_ident()}"
    stage_dir = cache_dir / f".stage_{build_key}_{pid_tid}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    src_path = stage_dir / "module.cpp"
    tmp_so = stage_dir / "module.so"
    try:
        src_path.write_text(source_text, encoding="utf-8")
        cmd = compile_cmd_fn(src_path, tmp_so)
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Self-hosted C++17 compilation failed (exit {proc.returncode}):\n"
                f"Command: {' '.join(cmd)}\n"
                f"Stderr:\n{proc.stderr[-4000:]}"
            )
        os.replace(tmp_so, so_path)
        return so_path
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def _load_cdll(so_path: Path) -> ctypes.CDLL:
    key = str(so_path.resolve())
    with _CACHE_LOCK:
        lib = _CDLL_CACHE.get(key)
        if lib is None:
            lib = ctypes.CDLL(key)
            _CDLL_CACHE[key] = lib
        return lib


# ---------------------------------------------------------------------------
# Manifest Symbolic Shape Utilities
# ---------------------------------------------------------------------------


def _parse_manifest_sym_dim(entry: typing.Any) -> tuple[str | None, int]:
    """Decode one ``sym_shape`` entry from a CPU resident manifest into ``(sym, factor)``."""
    if isinstance(entry, int):
        return None, int(entry)
    if isinstance(entry, str):
        if "*" in entry:
            fac_s, sym_s = entry.split("*", 1)
            return sym_s.strip(), int(fac_s.strip())
        if entry.isdigit():
            return None, int(entry)
        return entry, 1
    if isinstance(entry, Mapping):
        sym = entry.get("sym")
        fac = int(entry.get("factor", 1))
        return (None if sym is None else str(sym)), fac
    if isinstance(entry, (list, tuple)) and len(entry) == 2:
        sym, fac = entry
        return (None if sym is None else str(sym)), int(fac)
    raise ValueError(f"Unsupported manifest sym_shape entry: {entry!r}")


def _eval_sym_shape(
    sym_shape: Sequence[typing.Any], sym_map: Mapping[str, int]
) -> tuple[int, ...]:
    dims: list[int] = []
    for entry in sym_shape:
        sym, factor = _parse_manifest_sym_dim(entry)
        if sym is None:
            dims.append(factor)
        else:
            if sym not in sym_map:
                raise ValueError(f"Missing runtime extent for dynamic symbol {sym!r}")
            dims.append(factor * sym_map[sym])
    return tuple(dims)


def _coerce_feed_tensor(value: typing.Any, expected_dtype: str) -> HostTensor:
    """Coerce a user feed (``HostTensor``, nested sequence, scalar, or PEP 3118 buffer)."""
    if isinstance(value, HostTensor):
        if value.dtype == expected_dtype:
            return value
        return HostTensor.from_buffer(value, dtype=expected_dtype)
    if isinstance(value, (bool, int, float, complex, list, tuple)):
        return HostTensor.from_list(value, dtype=expected_dtype)
    return HostTensor.from_buffer(value, dtype=expected_dtype)


# ---------------------------------------------------------------------------
# SelfHostedCpuModule & compile_selfhosted_cpu
# ---------------------------------------------------------------------------


class SelfHostedCpuModule:
    """Native C++17 CPU executable bound directly via stdlib ``ctypes.CDLL``.

    Executes static and dynamic-shape TensorIR programs with zero NumPy
    imports, zero-copy ``HostTensor`` buffer binding via ``model_run_bound``,
    and deterministic native resource cleanup via :meth:`close` or context
    management.
    """

    def __init__(
        self,
        *,
        lib: ctypes.CDLL,
        so_path: Path,
        prefix: str,
        manifest: dict[str, typing.Any],
        cpp_source: str,
        weights_blob: bytes,
        bound_weights: Mapping[str, HostTensor] | None = None,
    ) -> None:
        self._lib = lib
        self.so_path: Path = so_path
        self.prefix: str = prefix
        self.manifest: dict[str, typing.Any] = manifest
        self.cpp_source: str = cpp_source
        self.symbol_order: tuple[str, ...] = tuple(
            str(s) for s in manifest.get("symbols", ())
        )
        self._bound_weights: dict[str, HostTensor] = dict(bound_weights or {})
        self._lock = threading.RLock()
        self._closed: bool = False
        self._ctx: int | None = None
        self._last_syms: tuple[int, ...] | None = None

        dyn_inputs: Mapping[str, Mapping[str, typing.Any]] = manifest["dynamic_inputs"]
        outputs_meta: Mapping[str, Mapping[str, typing.Any]] = manifest["outputs"]
        self._input_entries: tuple[
            tuple[str, int, str, tuple[tuple[str | None, int], ...]], ...
        ] = tuple(
            (
                name,
                int(meta["slot"]),
                str(meta["dtype"]),
                tuple(_parse_manifest_sym_dim(d) for d in meta["sym_shape"]),
            )
            for name, meta in dyn_inputs.items()
        )
        self._output_entries: tuple[
            tuple[str, int, str, tuple[typing.Any, ...]], ...
        ] = tuple(
            (
                name,
                int(meta["slot"]),
                str(meta["dtype"]),
                tuple(meta["sym_shape"]),
            )
            for name, meta in outputs_meta.items()
        )

        # Preallocate ctypes argument arrays for zero-copy model_run_bound().
        n_in = max(1, len(self._input_entries))
        n_out = max(1, len(self._output_entries))
        self._in_slots = (ctypes.c_size_t * n_in)(
            *(entry[1] for entry in self._input_entries)
        )
        self._in_ptrs = (ctypes.c_void_p * n_in)()
        self._in_bytes = (ctypes.c_size_t * n_in)()
        self._out_slots = (ctypes.c_size_t * n_out)(
            *(entry[1] for entry in self._output_entries)
        )
        self._out_ptrs = (ctypes.c_void_p * n_out)()
        self._out_bytes = (ctypes.c_size_t * n_out)()

        self._bind_symbols()
        self._init_context(weights_blob)

    def _bind_symbols(self) -> None:
        p = self.prefix
        lib = self._lib
        with _CACHE_LOCK:
            self._fn_create = getattr(lib, f"{p}model_create")
            self._fn_create.argtypes = []
            self._fn_create.restype = ctypes.c_void_p

            self._fn_destroy = getattr(lib, f"{p}model_destroy")
            self._fn_destroy.argtypes = [ctypes.c_void_p]
            self._fn_destroy.restype = None

            self._fn_load_weights = getattr(lib, f"{p}model_load_weights")
            self._fn_load_weights.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            self._fn_load_weights.restype = ctypes.c_int

            self._fn_prepare = getattr(lib, f"{p}model_prepare")
            self._fn_prepare.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            self._fn_prepare.restype = ctypes.c_int

            self._fn_slot_ptr = getattr(lib, f"{p}model_slot_ptr")
            self._fn_slot_ptr.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            self._fn_slot_ptr.restype = ctypes.c_void_p

            self._fn_slot_bytes = getattr(lib, f"{p}model_slot_bytes")
            self._fn_slot_bytes.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            self._fn_slot_bytes.restype = ctypes.c_size_t

            self._fn_run = getattr(lib, f"{p}model_run")
            self._fn_run.argtypes = [ctypes.c_void_p]
            self._fn_run.restype = ctypes.c_int

            self._fn_run_bound = getattr(lib, f"{p}model_run_bound", None)
            if self._fn_run_bound is not None:
                self._fn_run_bound.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_size_t),
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.POINTER(ctypes.c_size_t),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_size_t),
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.POINTER(ctypes.c_size_t),
                ]
                self._fn_run_bound.restype = ctypes.c_int

            self._fn_dynamic_arena_bytes = getattr(
                lib, f"{p}model_dynamic_arena_bytes", None
            )
            if self._fn_dynamic_arena_bytes is not None:
                self._fn_dynamic_arena_bytes.argtypes = [ctypes.c_void_p]
                self._fn_dynamic_arena_bytes.restype = ctypes.c_size_t

    def _init_context(self, weights_blob: bytes) -> None:
        ctx = self._fn_create()
        if not ctx:
            raise RuntimeError("Failed to create self-hosted native CPU context")
        self._ctx = int(ctx)
        if weights_blob:
            buf = (ctypes.c_ubyte * len(weights_blob)).from_buffer_copy(weights_blob)
            rc = int(self._fn_load_weights(self._ctx, buf, len(weights_blob)))
            if rc != 0:
                self.close()
                raise RuntimeError(
                    f"Failed to load static weights blob into native CPU context (rc={rc})"
                )
        if not self.symbol_order:
            self._ensure_prepared(())

    @property
    def closed(self) -> bool:
        """Whether the underlying native context has been destroyed."""
        return self._closed

    @property
    def input_names(self) -> tuple[str, ...]:
        """Ordered runtime input names expected by the compiled module."""
        return tuple(entry[0] for entry in self._input_entries)

    @property
    def output_names(self) -> tuple[str, ...]:
        """Ordered output names produced by the compiled module."""
        return tuple(entry[0] for entry in self._output_entries)

    @property
    def dynamic_arena_bytes(self) -> int:
        """Current dynamic scratch/slot arena size in bytes."""
        with self._lock:
            if (
                self._closed
                or self._ctx is None
                or self._fn_dynamic_arena_bytes is None
            ):
                return 0
            return int(self._fn_dynamic_arena_bytes(self._ctx))

    def slot_bytes(self, slot_id: int) -> int:
        """Return the prepared byte size of public slot ``slot_id``."""
        with self._lock:
            if self._closed or self._ctx is None:
                raise RuntimeError("SelfHostedCpuModule has been closed")
            return int(self._fn_slot_bytes(self._ctx, slot_id))

    def _normalize_symbol_values(
        self, symbols: Mapping[str, int] | Sequence[int]
    ) -> tuple[int, ...]:
        if isinstance(symbols, Mapping):
            sym_dict: dict[str, typing.Any] = {str(k): v for k, v in symbols.items()}
            unknown = set(sym_dict) - set(self.symbol_order)
            if unknown:
                raise ValueError(f"Unknown dynamic symbol(s): {sorted(unknown)}")
            missing = [s for s in self.symbol_order if s not in sym_dict]
            if missing:
                raise ValueError(f"Missing dynamic symbol(s): {missing}")
            raw_vals = [sym_dict[s] for s in self.symbol_order]
        else:
            raw_vals = list(symbols)
            if len(raw_vals) != len(self.symbol_order):
                raise ValueError(
                    f"Expected {len(self.symbol_order)} symbol extent(s) for "
                    f"{self.symbol_order}, got {len(raw_vals)}"
                )
        out: list[int] = []
        for sym, v in zip(self.symbol_order, raw_vals, strict=True):
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(
                    f"Dynamic symbol {sym!r} extent must be a non-negative int, got {v!r}"
                )
            out.append(v)
        return tuple(out)

    def _ensure_prepared(self, sym_values: tuple[int, ...]) -> None:
        if self._ctx is None:
            raise RuntimeError("SelfHostedCpuModule has been closed")
        if self._last_syms == sym_values:
            return
        self._last_syms = None
        if sym_values:
            arr = (ctypes.c_int32 * len(sym_values))(*sym_values)
            rc = int(self._fn_prepare(self._ctx, arr, len(sym_values)))
        else:
            dummy = ctypes.c_int32(0)
            rc = int(self._fn_prepare(self._ctx, ctypes.byref(dummy), 0))
        if rc != 0:
            raise RuntimeError(
                f"Native CPU model_prepare failed for symbols {sym_values} (rc={rc})"
            )
        self._last_syms = sym_values

    def prepare(self, symbols: Mapping[str, int] | Sequence[int] = ()) -> None:
        """Prepare the native dynamic arena for concrete symbol extents."""
        with self._lock:
            if self._closed or self._ctx is None:
                raise RuntimeError("SelfHostedCpuModule has been closed")
            sym_values = self._normalize_symbol_values(symbols)
            self._ensure_prepared(sym_values)

    def infer_symbols(
        self,
        shapes: Mapping[str, Sequence[int]],
        explicit: Mapping[str, int] | None = None,
    ) -> tuple[int, ...]:
        """Infer concrete runtime extents for :attr:`symbol_order` from input shapes."""
        resolved: dict[str, int] = {}
        if explicit is not None:
            unknown = set(explicit) - set(self.symbol_order)
            if unknown:
                raise ValueError(f"Unknown dynamic symbol(s): {sorted(unknown)}")
            for sym, val in explicit.items():
                if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                    raise ValueError(
                        f"Dynamic symbol {sym!r} extent must be a non-negative int, got {val!r}"
                    )
                resolved[sym] = val

        for name, _slot, _dtype, sym_dims in self._input_entries:
            if name not in shapes:
                continue
            shp = tuple(int(d) for d in shapes[name])
            if len(shp) != len(sym_dims):
                raise ValueError(
                    f"Input {name!r} rank mismatch: expected {len(sym_dims)}, "
                    f"got {len(shp)} (shape={shp})"
                )
            for ax, (actual, (sym, factor)) in enumerate(
                zip(shp, sym_dims, strict=True)
            ):
                if sym is None:
                    if actual != factor:
                        raise ValueError(
                            f"Input {name!r} static axis {ax} mismatch: "
                            f"expected {factor}, got {actual}"
                        )
                else:
                    if factor <= 0 or actual % factor != 0:
                        raise ValueError(
                            f"Input {name!r} axis {ax} extent {actual} is not "
                            f"divisible by symbolic factor {factor} for {sym!r}"
                        )
                    inferred = actual // factor
                    if sym in resolved and resolved[sym] != inferred:
                        raise ValueError(
                            f"Inconsistent runtime extent for symbol {sym!r}: "
                            f"{resolved[sym]} vs {inferred} on input {name!r} axis {ax}"
                        )
                    resolved[sym] = inferred

        missing = [s for s in self.symbol_order if s not in resolved]
        if missing:
            raise ValueError(f"Could not infer runtime extents for symbols {missing}")
        return tuple(resolved[s] for s in self.symbol_order)

    def output_shape(
        self, name: str, sym_values: tuple[int, ...] = ()
    ) -> tuple[int, ...]:
        """Compute concrete output shape for ``name`` given ordered ``sym_values``."""
        sym_map = dict(zip(self.symbol_order, sym_values, strict=True))
        out_meta = self.manifest["outputs"][name]
        return _eval_sym_shape(out_meta["sym_shape"], sym_map)

    def run(
        self,
        feeds: Mapping[str, typing.Any],
        *,
        symbols: Mapping[str, int] | None = None,
    ) -> dict[str, HostTensor]:
        """Execute the compiled CPU program natively and return output ``HostTensor``s."""
        with self._lock:
            if self._closed or self._ctx is None:
                raise RuntimeError("SelfHostedCpuModule has been closed")

            merged_feeds: dict[str, typing.Any] = dict(self._bound_weights)
            merged_feeds.update(feeds)

            coerced_inputs: list[HostTensor] = []
            shapes_map: dict[str, tuple[int, ...]] = {}
            for name, _slot, dtype, _sym_dims in self._input_entries:
                if name not in merged_feeds:
                    raise KeyError(
                        f"Missing required input {name!r}; expected {self.input_names}"
                    )
                ht = _coerce_feed_tensor(merged_feeds[name], dtype)
                coerced_inputs.append(ht)
                shapes_map[name] = ht.shape

            sym_values = self.infer_symbols(shapes_map, explicit=symbols)
            sym_map = dict(zip(self.symbol_order, sym_values, strict=True))

            # Validate concrete expected input shapes after symbol resolution.
            for (name, _slot, _dtype, sym_dims), ht in zip(
                self._input_entries, coerced_inputs, strict=True
            ):
                expected_shape = tuple(
                    factor if sym is None else factor * sym_map[sym]
                    for sym, factor in sym_dims
                )
                if ht.shape != expected_shape:
                    raise ValueError(
                        f"Input {name!r} shape mismatch: expected {expected_shape}, "
                        f"got {ht.shape}"
                    )

            self._ensure_prepared(sym_values)

            # Allocate output HostTensors matching the resolved symbolic shapes.
            outputs: dict[str, HostTensor] = {}
            out_list: list[HostTensor] = []
            for name, _slot, dtype, sym_shape in self._output_entries:
                out_shape = _eval_sym_shape(sym_shape, sym_map)
                out_ht = HostTensor(out_shape, dtype=dtype)
                outputs[name] = out_ht
                out_list.append(out_ht)

            # Verify slot byte sizes match every input and output buffer.
            for (name, slot, _dtype, _sym_dims), ht in zip(
                self._input_entries, coerced_inputs, strict=True
            ):
                expected_bytes = int(self._fn_slot_bytes(self._ctx, slot))
                if ht.nbytes != expected_bytes:
                    raise ValueError(
                        f"Input {name!r} byte size mismatch: got {ht.nbytes}, "
                        f"expected {expected_bytes}"
                    )
            for (name, slot, _dtype, _sym_shape), out_ht in zip(
                self._output_entries, out_list, strict=True
            ):
                expected_bytes = int(self._fn_slot_bytes(self._ctx, slot))
                if out_ht.nbytes != expected_bytes:
                    raise ValueError(
                        f"Output {name!r} byte size mismatch: got {out_ht.nbytes}, "
                        f"expected {expected_bytes}"
                    )

            if self._fn_run_bound is not None:
                for idx, ht in enumerate(coerced_inputs):
                    self._in_ptrs[idx] = ht.data_ptr if ht.nbytes > 0 else 0
                    self._in_bytes[idx] = ht.nbytes
                for idx, out_ht in enumerate(out_list):
                    self._out_ptrs[idx] = out_ht.data_ptr if out_ht.nbytes > 0 else 0
                    self._out_bytes[idx] = out_ht.nbytes
                rc = int(
                    self._fn_run_bound(
                        self._ctx,
                        len(coerced_inputs),
                        self._in_slots,
                        self._in_ptrs,
                        self._in_bytes,
                        len(out_list),
                        self._out_slots,
                        self._out_ptrs,
                        self._out_bytes,
                    )
                )
                if rc != 0:
                    raise RuntimeError(
                        f"Self-hosted native CPU model_run_bound failed (rc={rc})"
                    )
                return outputs

            # Fallback path via model_slot_ptr + model_run if model_run_bound is absent.
            for (name, slot, _dtype, _sym_dims), ht in zip(
                self._input_entries, coerced_inputs, strict=True
            ):
                if ht.nbytes > 0:
                    dst_ptr = int(self._fn_slot_ptr(self._ctx, slot) or 0)
                    if dst_ptr == 0:
                        raise RuntimeError(
                            f"Null native slot pointer copying input {name!r}"
                        )
                    ctypes.memmove(dst_ptr, ht.data_ptr, ht.nbytes)
            rc = int(self._fn_run(self._ctx))
            if rc != 0:
                raise RuntimeError(f"Self-hosted native CPU model_run failed (rc={rc})")
            for (name, slot, _dtype, _sym_shape), out_ht in zip(
                self._output_entries, out_list, strict=True
            ):
                if out_ht.nbytes > 0:
                    src_ptr = int(self._fn_slot_ptr(self._ctx, slot) or 0)
                    if src_ptr == 0:
                        raise RuntimeError(
                            f"Null native slot pointer reading output {name!r}"
                        )
                    ctypes.memmove(out_ht.data_ptr, src_ptr, out_ht.nbytes)
            return outputs

    def close(self) -> None:
        """Destroy the native C++17 context (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            ctx = self._ctx
            self._ctx = None
            self._last_syms = None
            if ctx is not None:
                self._fn_destroy(ctx)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


def _infer_symbol_order_from_dynamic_axes(
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]],
) -> tuple[str, ...]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for axis_map in dynamic_axes.values():
        for spec in axis_map.values():
            sym, _factor = _parse_dynamic_axis_spec(spec)
            if sym not in seen_set:
                seen_set.add(sym)
                seen.append(sym)
    return tuple(seen)


def compile_selfhosted_cpu(
    program: Program | DynamicProgramLike,
    *,
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]] | None = None,
    symbol_order: Sequence[str] | None = None,
    weight_feeds: Mapping[str, typing.Any] | None = None,
    index_target_symbols: Mapping[str, str] | None = None,
    optimize_program: bool = True,
    prefix: str = "gqc_",
    cache_dir: str | Path | None = None,
    enable_openmp: bool = True,
    opt_level: str = "-O2",
) -> SelfHostedCpuModule:
    """Compile a TensorIR ``Program`` or ``DynamicProgram`` to a zero-NumPy native CPU module.

    Generates C++17 source via ``compile_dynamic_program(..., backend="cpu")``,
    compiles a content-hashed shared library with ``ccache`` when available,
    and binds the emitted ``<prefix>model_*`` C ABI through stdlib ``ctypes``.
    """
    from ...opt.optimize import optimize
    from .. import compile_dynamic_program
    from .cpu_resident_emit import CpuResidentBundle

    if isinstance(program, Program):
        resolved_prog = program
        dyn_axes = dict(dynamic_axes or {})
        sym_order = tuple(symbol_order or ())
        raw_weights = dict(weight_feeds or {})
        idx_targets = dict(index_target_symbols or {})
    else:
        resolved_prog = program.program
        dyn_axes = dict(program.dynamic_axes if dynamic_axes is None else dynamic_axes)
        sym_order = tuple(
            program.symbol_order if symbol_order is None else symbol_order
        )
        raw_weights = dict(
            program.weight_feeds if weight_feeds is None else weight_feeds
        )
        idx_targets = dict(
            program.index_target_symbols
            if index_target_symbols is None
            else index_target_symbols
        )

    if dyn_axes and not sym_order:
        sym_order = _infer_symbol_order_from_dynamic_axes(dyn_axes)

    if optimize_program:
        resolved_prog = optimize(resolved_prog)

    # Convert any external weight feeds to HostTensors and bind them at runtime
    # instead of calling pack_dynamic_weights_blob's NumPy weight path, keeping
    # compilation 100% NumPy-free even when weight_feeds are provided.
    input_dtypes = {
        nd.attrs["name"]: nd.spec.dtype
        for nd in resolved_prog.live_nodes
        if nd.op == "input"
    }
    bound_weights: dict[str, HostTensor] = {}
    for w_name, w_val in raw_weights.items():
        if w_name in input_dtypes:
            bound_weights[w_name] = _coerce_feed_tensor(w_val, input_dtypes[w_name])

    bundle = compile_dynamic_program(
        resolved_prog,
        backend="cpu",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        weight_feeds=None,
        index_target_symbols=idx_targets or None,
        prefix=prefix,
    )
    if not isinstance(bundle, CpuResidentBundle):
        raise TypeError(
            f"Expected CpuResidentBundle from compile_dynamic_program(backend='cpu'), "
            f"got {type(bundle).__name__}"
        )

    cxx = _find_cxx_compiler()
    ccache = shutil.which("ccache")
    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    tensor_inc = str(asset_path("src/tensor"))
    runtime_hdr = Path(tensor_inc) / "cpu_resident_runtime.hpp"

    h = hashlib.sha256()
    h.update(b"selfhosted_cpu_v1\0")
    h.update(cxx.encode("utf-8"))
    h.update(b"\0")
    h.update(opt_level.encode("ascii"))
    h.update(b"\0omp" if enable_openmp else b"\0noomp")
    h.update(b"\0posix" if os.name == "posix" else b"\0other")
    if runtime_hdr.is_file():
        h.update(runtime_hdr.read_bytes())
    h.update(bundle.cpp_source.encode("utf-8"))
    build_key = h.hexdigest()[:24]

    def _compile_cmd(src: Path, out: Path) -> list[str]:
        cmd: list[str] = []
        if ccache:
            cmd.append(ccache)
        cmd.extend(
            [
                cxx,
                "-std=c++17",
                opt_level,
                "-shared",
                "-fPIC",
                "-ffp-contract=off",
                "-I",
                tensor_inc,
            ]
        )
        if enable_openmp:
            cmd.extend(["-DGENERATIVEQC_CPU_RESIDENT_THREADS", "-fopenmp", "-pthread"])
        if os.name == "posix":
            cmd.append("-DGENERATIVEQC_CPU_DYNAMIC_LAPACK")
        cmd.extend([str(src), "-o", str(out)])
        if os.name == "posix":
            cmd.append("-ldl")
        return cmd

    so_path = _atomic_build_shared(
        source_text=bundle.cpp_source,
        build_key=build_key,
        cache_dir=cdir,
        compile_cmd_fn=_compile_cmd,
    )
    lib = _load_cdll(so_path)
    return SelfHostedCpuModule(
        lib=lib,
        so_path=so_path,
        prefix=prefix,
        manifest=bundle.manifest,
        cpp_source=bundle.cpp_source,
        weights_blob=bundle.weights_blob,
        bound_weights=bound_weights,
    )


def eval_program_selfhosted(
    program: Program | DynamicProgramLike,
    feeds: Mapping[str, typing.Any],
    *,
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]] | None = None,
    symbol_order: Sequence[str] | None = None,
    weight_feeds: Mapping[str, typing.Any] | None = None,
    index_target_symbols: Mapping[str, str] | None = None,
    symbols: Mapping[str, int] | None = None,
    optimize_program: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, HostTensor]:
    """Compile and execute a TensorIR ``Program`` natively on CPU with zero NumPy."""
    with compile_selfhosted_cpu(
        program,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        weight_feeds=weight_feeds,
        index_target_symbols=index_target_symbols,
        optimize_program=optimize_program,
        cache_dir=cache_dir,
    ) as mod:
        return mod.run(feeds, symbols=symbols)


# ---------------------------------------------------------------------------
# SelfHostedLowIrModule & compile_selfhosted_low_ir
# ---------------------------------------------------------------------------

_LOW_IR_CTYPE_MAP: dict[str, type[ctypes._SimpleCData[typing.Any]]] = {
    "f16": ctypes.c_float,
    "bf16": ctypes.c_float,
    "f32": ctypes.c_float,
    "f64": ctypes.c_double,
    "i32": ctypes.c_int32,
    "i64": ctypes.c_int64,
    "u8": ctypes.c_uint8,
    "u32": ctypes.c_uint32,
    "u64": ctypes.c_uint64,
    "bool": ctypes.c_bool,
}

# Compatible HostTensor dtypes for low_ir BufferParam scalar types. Interleaved
# complex buffers (complex64 / complex128) are valid aliases for f32 / f64
# kernels such as scale_complex_kernel.
_LOW_IR_COMPAT_BUFFER_DTYPES: dict[str, frozenset[str]] = {
    "f16": frozenset({"float32"}),
    "bf16": frozenset({"float32"}),
    "f32": frozenset({"float32", "complex64"}),
    "f64": frozenset({"float64", "complex128"}),
    "i32": frozenset({"int32"}),
    "i64": frozenset({"int64"}),
    "u8": frozenset({"uint8", "bool"}),
    "u32": frozenset({"int32"}),
    "u64": frozenset({"int64"}),
    "bool": frozenset({"bool", "uint8"}),
}


def _low_ir_scalar_ctype(dtype: ScalarType) -> type[ctypes._SimpleCData[typing.Any]]:
    ct = _LOW_IR_CTYPE_MAP.get(dtype)
    if ct is None:
        raise ValueError(f"Unsupported low_ir scalar parameter dtype: {dtype!r}")
    return ct


def _convert_low_ir_arg(
    param: KernelParam, arg: typing.Any, kernel_name: str
) -> typing.Any:
    from ...low_ir.ir import BufferParam

    if isinstance(param, BufferParam):
        if arg is None:
            return ctypes.c_void_p(0)
        if isinstance(arg, HostTensor):
            allowed = _LOW_IR_COMPAT_BUFFER_DTYPES.get(param.dtype)
            if allowed is not None and arg.dtype not in allowed:
                raise TypeError(
                    f"Kernel {kernel_name!r} buffer param {param.name!r} expects "
                    f"low_ir dtype {param.dtype!r} (compatible HostTensor dtypes: "
                    f"{sorted(allowed)}), got HostTensor(dtype={arg.dtype!r})"
                )
            return ctypes.c_void_p(arg.data_ptr)
        if isinstance(arg, int) and not isinstance(arg, bool):
            if arg < 0:
                raise ValueError(
                    f"Kernel {kernel_name!r} buffer param {param.name!r} pointer "
                    f"address must be non-negative, got {arg}"
                )
            return ctypes.c_void_p(arg)
        array_iface = getattr(arg, "__array_interface__", None)
        if isinstance(array_iface, Mapping):
            strides = array_iface.get("strides")
            if strides is not None:
                raise ValueError(
                    f"Kernel {kernel_name!r} buffer param {param.name!r} requires a "
                    "C-contiguous buffer"
                )
            ptr_entry = array_iface.get("data")
            if isinstance(ptr_entry, tuple) and ptr_entry:
                return ctypes.c_void_p(int(ptr_entry[0]))
        raise TypeError(
            f"Kernel {kernel_name!r} buffer param {param.name!r} expects HostTensor, "
            f"None, integer pointer, or contiguous array-interface object; "
            f"got {type(arg).__name__}"
        )

    # ScalarParam conversion
    ct = _low_ir_scalar_ctype(param.dtype)
    if param.dtype == "bool":
        return ct(bool(arg))
    if param.dtype in ("f16", "bf16", "f32", "f64"):
        if isinstance(arg, complex):
            raise TypeError(
                f"Kernel {kernel_name!r} scalar param {param.name!r} ({param.dtype}) "
                f"cannot accept complex value {arg!r}"
            )
        return ct(float(arg))
    if isinstance(arg, (float, complex)):
        raise TypeError(
            f"Kernel {kernel_name!r} integer param {param.name!r} ({param.dtype}) "
            f"expects an int, got {type(arg).__name__}"
        )
    return ct(int(arg))


class SelfHostedLowIrModule:
    """Compiled native CPU shared library for a ``low_ir.LowIrModule``.

    Invokes every emitted ``extern "C"`` kernel via :meth:`call` with typed
    ``ctypes`` bindings accepting :class:`HostTensor` buffers, ``None`` for
    nullable pointer parameters, and Python scalars.
    """

    def __init__(
        self,
        *,
        lib: ctypes.CDLL,
        so_path: Path,
        artifact: TargetCodegenArtifact,
        kernels: Sequence[typing.Any],
    ) -> None:
        from ...low_ir.ir import BufferParam

        self._lib = lib
        self.so_path: Path = so_path
        self.artifact: TargetCodegenArtifact = artifact
        self.cpp_source: str = artifact.source
        self._kernels: dict[str, tuple[typing.Any, tuple[KernelParam, ...]]] = {}

        with _CACHE_LOCK:
            for kernel in kernels:
                fn = getattr(lib, kernel.name)
                argtypes: list[typing.Any] = []
                for param in kernel.params:
                    if isinstance(param, BufferParam):
                        argtypes.append(ctypes.c_void_p)
                    else:
                        argtypes.append(_low_ir_scalar_ctype(param.dtype))
                fn.argtypes = argtypes
                fn.restype = None
                self._kernels[kernel.name] = (fn, tuple(kernel.params))

    @property
    def kernel_names(self) -> tuple[str, ...]:
        """Tuple of exported kernel names available for :meth:`call`."""
        return tuple(self._kernels.keys())

    def __contains__(self, kernel_name: object) -> bool:
        return isinstance(kernel_name, str) and kernel_name in self._kernels

    def call(self, kernel_name: str, *args: typing.Any) -> None:
        """Invoke ``kernel_name`` natively on CPU with ``HostTensor`` and scalar arguments."""
        entry = self._kernels.get(kernel_name)
        if entry is None:
            available = ", ".join(self._kernels)
            raise KeyError(
                f"Unknown low_ir kernel {kernel_name!r}; available: [{available}]"
            )
        fn, params = entry
        if len(args) != len(params):
            raise TypeError(
                f"Kernel {kernel_name!r} expects {len(params)} argument(s) "
                f"({', '.join(p.name for p in params)}), got {len(args)}"
            )
        c_args = [
            _convert_low_ir_arg(param, arg, kernel_name)
            for param, arg in zip(params, args, strict=True)
        ]
        fn(*c_args)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


def compile_selfhosted_low_ir(
    module: LowIrModule,
    *,
    optimize: bool = True,
    verify: bool = True,
    enable_openmp: bool = True,
    opt_level: str = "-O2",
    cache_dir: str | Path | None = None,
) -> SelfHostedLowIrModule:
    """Compile any ``LowIrModule`` directly to a native CPU shared library with zero NumPy.

    Lowers ``module`` through ``compile_low_ir_for_target(module, "cpp",
    emit_launch_wrappers=False)``, compiles the emitted ``extern "C"`` C++17
    source with ``ccache`` when available, and binds every kernel into a
    :class:`SelfHostedLowIrModule`.
    """
    from ...low_ir.target_backend import compile_low_ir_for_target

    artifact = compile_low_ir_for_target(
        module,
        "cpp",
        optimize=optimize,
        verify=verify,
        emit_launch_wrappers=False,
    )

    cxx = _find_cxx_compiler()
    ccache = shutil.which("ccache")
    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)

    h = hashlib.sha256()
    h.update(b"selfhosted_low_ir_v1\0")
    h.update(cxx.encode("utf-8"))
    h.update(b"\0")
    h.update(opt_level.encode("ascii"))
    h.update(b"\0omp" if enable_openmp else b"\0noomp")
    h.update(artifact.source.encode("utf-8"))
    build_key = h.hexdigest()[:24]

    def _compile_cmd(src: Path, out: Path) -> list[str]:
        cmd: list[str] = []
        if ccache:
            cmd.append(ccache)
        cmd.extend(
            [
                cxx,
                "-std=c++17",
                opt_level,
                "-shared",
                "-fPIC",
                "-ffp-contract=off",
            ]
        )
        if enable_openmp:
            cmd.extend(["-fopenmp", "-pthread"])
        cmd.extend([str(src), "-o", str(out)])
        return cmd

    so_path = _atomic_build_shared(
        source_text=artifact.source,
        build_key=build_key,
        cache_dir=cdir,
        compile_cmd_fn=_compile_cmd,
    )
    lib = _load_cdll(so_path)
    return SelfHostedLowIrModule(
        lib=lib,
        so_path=so_path,
        artifact=artifact,
        kernels=module.kernels,
    )


__all__ = [
    "HostTensor",
    "SelfHostedCpuModule",
    "SelfHostedLowIrModule",
    "compile_selfhosted_cpu",
    "compile_selfhosted_low_ir",
    "eval_program_selfhosted",
]
