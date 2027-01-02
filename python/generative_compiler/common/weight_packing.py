"""Pure-stdlib weight and constant tensor binary packing (zero NumPy dependency).

Serializes weight feeds (``HostTensor``, any PEP 3118 buffer such as
``numpy.ndarray`` without importing NumPy, or nested Python lists/scalars) into
packed little-endian ``weights.bin`` bytes with strict dtype, shape,
finiteness, and FP16-overflow validation.

Strictly layer-0 stdlib-only (zero ``numpy``, ``ir``, or ``backends`` imports).
"""

from __future__ import annotations

import math
import struct
import typing

_STRUCT_FMT: dict[str, str] = {
    "float16": "e",
    "float32": "f",
    "float64": "d",
    "int32": "i",
    "int64": "q",
    "uint8": "B",
    "bool": "?",
}

_FORMAT_TO_DTYPE: dict[tuple[str, int], str] = {
    ("e", 2): "float16",
    ("f", 4): "float32",
    ("d", 8): "float64",
    ("i", 4): "int32",
    ("l", 4): "int32",
    ("q", 8): "int64",
    ("l", 8): "int64",
    ("B", 1): "uint8",
    ("?", 1): "bool",
    ("Zf", 8): "complex64",
    ("Zd", 16): "complex128",
}


def _normalize_mv_format(fmt: str) -> str:
    if fmt and fmt[0] in "@=<>!":
        return fmt[1:]
    return fmt


def _infer_nested_shape_and_flat(
    obj: typing.Any,
) -> tuple[tuple[int, ...], list[typing.Any]]:
    """Infer rectangular shape and flat leaf list from nested Python sequences or a scalar."""
    if isinstance(obj, (list, tuple)):
        if len(obj) == 0:
            return (0,), []
        sub_shape, first_flat = _infer_nested_shape_and_flat(obj[0])
        flat: list[typing.Any] = list(first_flat)
        for item in obj[1:]:
            sh, item_flat = _infer_nested_shape_and_flat(item)
            if sh != sub_shape:
                raise ValueError(
                    f"ragged weight sequence: expected sub-shape {sub_shape}, got {sh}"
                )
            flat.extend(item_flat)
        return (len(obj), *sub_shape), flat
    return (), [obj]


def _extract_shape_dtype_and_flat(
    raw_input: typing.Any,
) -> tuple[tuple[int, ...], str | None, list[typing.Any], bytes | None]:
    """Extract ``(shape, detected_dtype, flat_values, fast_contiguous_bytes)`` without NumPy."""
    # 1. HostTensor-like protocol (duck-typed so common stays strictly layer-0).
    if (
        hasattr(raw_input, "shape")
        and hasattr(raw_input, "dtype")
        and hasattr(raw_input, "raw_bytes")
        and hasattr(raw_input, "flat")
        and isinstance(raw_input.dtype, str)
    ):
        shape = tuple(int(d) for d in raw_input.shape)
        dt = str(raw_input.dtype)
        raw_b = bytes(raw_input.raw_bytes)
        flat = list(raw_input.flat())
        return shape, dt, flat, raw_b

    # 2. Any PEP 3118 buffer (including numpy.ndarray without importing numpy).
    try:
        mv = memoryview(raw_input)
    except TypeError:
        mv = None

    if mv is not None:
        shape = tuple(int(d) for d in (mv.shape or ()))
        norm_fmt = _normalize_mv_format(mv.format)
        detected_dt = _FORMAT_TO_DTYPE.get((norm_fmt, mv.itemsize))
        total = math.prod(shape) if shape else 1
        fast_bytes: bytes | None = None
        if mv.c_contiguous and (not mv.format or mv.format[0] not in ">!"):
            fast_bytes = mv.tobytes()
        if total == 0:
            return shape, detected_dt, [], b""
        if fast_bytes is not None and norm_fmt in (
            "e",
            "f",
            "d",
            "i",
            "q",
            "l",
            "B",
            "?",
        ):
            unpack_ch = (
                "q"
                if (norm_fmt == "l" and mv.itemsize == 8)
                else ("i" if (norm_fmt == "l" and mv.itemsize == 4) else norm_fmt)
            )
            flat = list(struct.unpack(f"<{total}{unpack_ch}", fast_bytes))
            return shape, detected_dt, flat, fast_bytes
        if fast_bytes is not None and norm_fmt in ("Zf", "Zd"):
            ch = "f" if norm_fmt == "Zf" else "d"
            pairs = struct.unpack(f"<{2 * total}{ch}", fast_bytes)
            flat = [complex(pairs[2 * k], pairs[2 * k + 1]) for k in range(total)]
            return shape, detected_dt, flat, fast_bytes
        # Non-contiguous view fallback via memoryview.tolist().
        nested = mv.tolist()
        if shape == ():
            return (), detected_dt, [nested], None
        _, flat = _infer_nested_shape_and_flat(nested)
        return shape, detected_dt, flat, None

    # 3. Nested Python lists/tuples or scalar.
    shape, flat = _infer_nested_shape_and_flat(raw_input)
    detected_dt = None
    if flat and all(type(v) is int for v in flat):
        detected_dt = "int64"
    elif flat and all(isinstance(v, bool) for v in flat):
        detected_dt = "bool"
    return shape, detected_dt, flat, None


def pack_weight_tensor_bytes(
    raw_input: typing.Any,
    *,
    name: str,
    dtype: str,
    expected_shape: typing.Sequence[int],
    storage_dtype: str,
    expected_nbytes: int,
) -> bytes:
    """Validate and pack a weight tensor into little-endian bytes without NumPy.

    Accepts ``HostTensor``, any PEP 3118 buffer (including ``numpy.ndarray``
    without importing NumPy), or nested Python lists/tuples/scalars.
    """
    shape, detected_dt, flat, fast_bytes = _extract_shape_dtype_and_flat(raw_input)
    exp_shape = [int(d) for d in expected_shape]
    if dtype == "int64" and detected_dt != "int64":
        raise ValueError(f"weight {name!r} must be an int64 array")
    if list(shape) != exp_shape:
        raise ValueError(
            f"weight {name!r} shape mismatch: expected {exp_shape}, got {list(shape)}"
        )

    if dtype in ("float32", "float64"):
        float_vals = [float(v) for v in flat]
        if any(not math.isfinite(v) for v in float_vals):
            raise ValueError(f"weight {name!r} contains non-finite values")
        if storage_dtype == "float16":
            try:
                raw = struct.pack(f"<{len(float_vals)}e", *float_vals)
            except OverflowError as exc:
                raise ValueError(
                    f"weight {name!r} overflows float16 representation; use weight_storage_dtype='float32'"
                ) from exc
            # Guard against rounding to +/-inf in float16.
            unpacked_f16 = struct.unpack(f"<{len(float_vals)}e", raw)
            if any(not math.isfinite(v) for v in unpacked_f16):
                raise ValueError(
                    f"weight {name!r} overflows float16 representation; use weight_storage_dtype='float32'"
                )
        elif storage_dtype == dtype and fast_bytes is not None and detected_dt == dtype:
            raw = fast_bytes
        else:
            fmt = _STRUCT_FMT.get(storage_dtype)
            if fmt is None:
                raise ValueError(f"Unsupported weight storage_dtype: {storage_dtype!r}")
            try:
                raw = struct.pack(f"<{len(float_vals)}{fmt}", *float_vals)
            except OverflowError as exc:
                raise ValueError(
                    f"weight {name!r} overflows {storage_dtype} representation"
                ) from exc
            if storage_dtype in ("float32", "float64"):
                unpacked = struct.unpack(f"<{len(float_vals)}{fmt}", raw)
                if any(not math.isfinite(v) for v in unpacked):
                    raise ValueError(f"weight {name!r} contains non-finite values")
    elif dtype in ("complex64", "complex128"):
        ch = "f" if dtype == "complex64" else "d"
        cvals = [complex(v) for v in flat]
        if any(not (math.isfinite(v.real) and math.isfinite(v.imag)) for v in cvals):
            raise ValueError(f"weight {name!r} contains non-finite values")
        if storage_dtype == dtype and fast_bytes is not None and detected_dt == dtype:
            raw = fast_bytes
        else:
            interleaved: list[float] = []
            for cv in cvals:
                interleaved.append(cv.real)
                interleaved.append(cv.imag)
            raw = struct.pack(f"<{len(interleaved)}{ch}", *interleaved)
    elif dtype == "bool":
        if storage_dtype == "bool" and fast_bytes is not None and detected_dt == "bool":
            raw = fast_bytes
        else:
            raw = struct.pack(f"<{len(flat)}?", *(bool(v) for v in flat))
    else:
        fmt = _STRUCT_FMT.get(storage_dtype)
        if fmt is None:
            raise ValueError(
                f"Unsupported weight dtype/storage: {dtype!r}/{storage_dtype!r}"
            )
        if storage_dtype == dtype and fast_bytes is not None and detected_dt == dtype:
            raw = fast_bytes
        else:
            raw = struct.pack(f"<{len(flat)}{fmt}", *(int(v) for v in flat))

    if len(raw) != expected_nbytes:
        raise ValueError(
            f"weight {name!r} byte length mismatch: expected {expected_nbytes}, got {len(raw)}"
        )
    return raw


__all__ = ["pack_weight_tensor_bytes"]
