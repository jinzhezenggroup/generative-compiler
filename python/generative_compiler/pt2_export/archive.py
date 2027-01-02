"""Zero-dependency PyTorch PT2 Archive (``.pt2`` / ``.pte``) parser.

Reads PyTorch ``torch.export.save`` / PT2 Archive Specification ZIP bundles
using only the Python standard library (``zipfile``, ``json``) and lazy
``numpy`` for raw binary weight/constant buffers — requiring neither ``torch``
nor ``pickle``.

Also provides :func:`inspect_pt2_archive`, a lightweight stdlib-only probe
that classifies any ``.pt2`` / ``.pte`` archive into its available payloads:

- ``exported_program``: ``models/model.json`` (``torch.export.save`` ATen JSON IR)
- ``deepmd_dpmodel``: embedded ``extra/model.json`` (DeePMD ``pt_expt``)
- ``aoti``: precompiled AOTInductor ``data/aotinductor/model/*.wrapper.so``
"""

from __future__ import annotations

import json
import math
import typing
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

if typing.TYPE_CHECKING:
    import numpy as np

# Exact integer values from ``torch._export.serde.schema.ScalarType``.
PT2_SCALAR_TYPE_TO_STR: dict[int, str] = {
    1: "uint8",  # BYTE
    2: "int8",  # CHAR
    3: "int16",  # SHORT
    4: "int32",  # INT
    5: "int64",  # LONG
    6: "float16",  # HALF
    7: "float32",  # FLOAT
    8: "float64",  # DOUBLE
    10: "complex64",  # COMPLEXFLOAT
    11: "complex128",  # COMPLEXDOUBLE
    12: "bool",  # BOOL
    13: "bfloat16",  # BFLOAT16
    28: "uint16",  # UINT16
    34: "uint32",  # UINT32
    35: "uint64",  # UINT64
}

PT2_SCALAR_TYPE_ITEMSIZE: dict[int, int] = {
    1: 1,
    2: 1,
    3: 2,
    4: 4,
    5: 8,
    6: 2,
    7: 4,
    8: 8,
    10: 8,
    11: 16,
    12: 1,
    13: 2,
    28: 2,
    34: 4,
    35: 8,
}


def pt2_scalar_type_to_ir_str(code: int, *, default_float: str = "float32") -> str:
    """Map a PT2 ``ScalarType`` enum integer to a TensorIR dtype string."""
    raw = PT2_SCALAR_TYPE_TO_STR.get(int(code))
    if raw is None:
        raise ValueError(f"Unsupported PT2 ScalarType enum code: {code}")
    if raw == "float64":
        return "float64"
    if raw in ("float32", "float16", "bfloat16"):
        return "float32"
    if raw == "complex128":
        return "complex128"
    if raw == "complex64":
        return "complex64"
    if raw == "bool":
        return "bool"
    if raw in (
        "int64",
        "int32",
        "int16",
        "int8",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
    ):
        return "int64"
    return default_float


@dataclass(frozen=True)
class Pt2ArchiveInfo:
    """Lightweight stdlib-only classification of a ``.pt2`` / ``.pte`` ZIP archive."""

    path: str
    archive_format: str
    archive_version: str
    byteorder: str
    has_exported_program: bool
    has_aoti: bool
    has_deepmd_dpmodel: bool
    has_deepmd_metadata: bool
    model_json_entry: str | None = None
    aoti_wrapper_so_entry: str | None = None
    aoti_device_key: str | None = None
    deepmd_model_json_entry: str | None = None
    deepmd_metadata_entry: str | None = None
    extra_entries: dict[str, str] = field(default_factory=dict)

    @property
    def kind(self) -> str:
        """Primary archive classification string for user diagnostics."""
        if self.has_exported_program:
            return "exported_program"
        if self.has_deepmd_dpmodel and self.has_aoti:
            return "deepmd_pt2_hybrid"
        if self.has_deepmd_dpmodel:
            return "deepmd_dpmodel"
        if self.has_aoti:
            return "aoti"
        return "unknown"


@dataclass(frozen=True)
class Pt2TensorMeta:
    """Tensor shape/stride/dtype metadata from ``model.json`` or weight configs."""

    dtype_code: int
    dtype_name: str
    sizes: tuple[int | str, ...]
    strides: tuple[int | str, ...]
    storage_offset: int | str = 0


@dataclass(frozen=True)
class Pt2InputSpec:
    """One entry from ``graph_module.signature.input_specs``."""

    kind: str  # "parameter" | "buffer" | "tensor_constant" | "user_input" | "constant_input" | "token" | "custom_obj"
    arg_name: str | None
    arg_kind: str = "as_tensor"
    target_name: str | None = None
    constant_value: typing.Any = None


@dataclass(frozen=True)
class Pt2OutputSpec:
    """One entry from ``graph_module.signature.output_specs``."""

    kind: str  # "user_output" | "buffer_mutation" | "loss_output" | "token" | ...
    arg_name: str | None
    arg_kind: str = "as_tensor"
    constant_value: typing.Any = None


@dataclass(frozen=True)
class Pt2NamedArg:
    """One named input argument of a PT2 FX graph node."""

    name: str
    arg: dict[str, typing.Any]
    kind: int = 1  # 1 = POSITIONAL, 2 = KEYWORD


@dataclass(frozen=True)
class Pt2Node:
    """One FX call node in ``graph_module.graph.nodes``."""

    name: str
    target: str
    inputs: tuple[Pt2NamedArg, ...]
    outputs: tuple[dict[str, typing.Any], ...]
    metadata: dict[str, typing.Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Pt2Graph:
    """Parsed ExportedProgram graph and signature."""

    inputs: tuple[dict[str, typing.Any], ...]
    nodes: tuple[Pt2Node, ...]
    outputs: tuple[dict[str, typing.Any], ...]
    input_specs: tuple[Pt2InputSpec, ...]
    output_specs: tuple[Pt2OutputSpec, ...]
    tensor_values: dict[str, Pt2TensorMeta]
    sym_int_values: dict[str, dict[str, typing.Any]] = field(default_factory=dict)
    sym_float_values: dict[str, dict[str, typing.Any]] = field(default_factory=dict)
    sym_bool_values: dict[str, dict[str, typing.Any]] = field(default_factory=dict)
    schema_version: tuple[int, int] = (0, 0)


@dataclass
class Pt2Archive:
    """Fully decoded zero-PyTorch ``torch.export.save`` PT2 archive."""

    info: Pt2ArchiveInfo
    graph: Pt2Graph
    weights: dict[str, np.ndarray]
    constants: dict[str, np.ndarray]
    extra_files: dict[str, bytes] = field(default_factory=dict)

    def read_extra_json(self, filename: str) -> dict[str, typing.Any] | None:
        """Decode an embedded JSON file from ``extra/`` (e.g. ``'metadata.json'``)."""
        raw = self.extra_files.get(filename)
        if raw is None:
            return None
        parsed = json.loads(raw.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else None


def find_entry_by_suffix(
    names: typing.Sequence[str], suffixes: str | typing.Sequence[str]
) -> str | None:
    """Return the shortest ZIP member path matching any of ``suffixes``."""
    suf_tuple = (suffixes,) if isinstance(suffixes, str) else tuple(suffixes)
    matches = [
        n for n in names if any(n == suf or n.endswith("/" + suf) for suf in suf_tuple)
    ]
    if not matches:
        return None
    return min(matches, key=lambda name: len(name))


_find_entry_by_suffix = find_entry_by_suffix


def _is_strict_int(val: typing.Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def validate_relative_zip_subpath(
    path_name: str, *, field_label: str = "archive entry"
) -> str:
    """Reject absolute paths, backslashes, NUL bytes, and ``..`` traversal in ZIP subpaths."""
    if not isinstance(path_name, str) or not path_name:
        raise ValueError(f"Invalid empty {field_label}: {path_name!r}")
    if path_name.startswith("/") or "\\" in path_name or "\x00" in path_name:
        raise ValueError(f"Unsafe {field_label} in PT2 archive: {path_name!r}")
    parts = PurePosixPath(path_name).parts
    if not parts or any(part in ("..", "", "/") for part in parts):
        raise ValueError(f"Unsafe traversal in PT2 {field_label}: {path_name!r}")
    return path_name


_validate_relative_zip_subpath = validate_relative_zip_subpath


def inspect_pt2_archive(path: str | Path) -> Pt2ArchiveInfo:
    """Inspect a ``.pt2`` / ``.pte`` ZIP archive using only the Python stdlib.

    Raises ``FileNotFoundError`` if ``path`` does not exist, or ``ValueError``
    if the file is not a valid ZIP archive.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"PT2 archive not found: {p}")
    if not zipfile.is_zipfile(p):
        raise ValueError(f"File is not a valid ZIP/PT2 archive: {p}")

    with zipfile.ZipFile(p, "r") as zf:
        names = zf.namelist()

        fmt_entry = _find_entry_by_suffix(names, ("archive_format",))
        ver_entry = _find_entry_by_suffix(names, ("archive_version",))
        bo_entry = _find_entry_by_suffix(names, ("byteorder",))
        archive_format = (
            zf.read(fmt_entry).decode("utf-8", errors="replace").strip()
            if fmt_entry
            else ""
        )
        archive_version = (
            zf.read(ver_entry).decode("utf-8", errors="replace").strip()
            if ver_entry
            else ""
        )
        byteorder = (
            zf.read(bo_entry).decode("utf-8", errors="replace").strip()
            if bo_entry
            else "little"
        )

        model_json_entry = _find_entry_by_suffix(
            names, ("models/model.json", "serialized_exported_program.json")
        )

        aoti_so_candidates = [
            n
            for n in names
            if "/data/aotinductor/" in f"/{n}" and n.endswith(".wrapper.so")
        ]
        if not aoti_so_candidates:
            aoti_so_candidates = [
                n
                for n in names
                if "/data/aotinductor/" in f"/{n}" and n.endswith(".so")
            ]
        aoti_wrapper_so_entry = (
            min(aoti_so_candidates, key=lambda name: len(name))
            if aoti_so_candidates
            else None
        )
        aoti_device_key: str | None = None
        wmeta_candidates = [
            n
            for n in names
            if "/data/aotinductor/" in f"/{n}"
            and n.endswith(("wrapper_metadata.json", "metadata.json"))
        ]
        for wmeta in sorted(wmeta_candidates, key=lambda name: len(name)):
            try:
                wm = json.loads(zf.read(wmeta).decode("utf-8"))
                if isinstance(wm, dict) and "AOTI_DEVICE_KEY" in wm:
                    aoti_device_key = str(wm["AOTI_DEVICE_KEY"])
                    break
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue

        extra_entries: dict[str, str] = {}
        for n in names:
            if n.endswith("/"):
                continue
            for marker in ("/extra/", "/extra_files/"):
                if marker in f"/{n}":
                    rel = f"/{n}".split(marker, 1)[1]
                    if rel and rel not in extra_entries:
                        extra_entries[rel] = n
                    break

        dp_model_entry = extra_entries.get("model.json")
        dp_meta_entry = extra_entries.get("metadata.json")

        return Pt2ArchiveInfo(
            path=str(p),
            archive_format=archive_format,
            archive_version=archive_version,
            byteorder=byteorder,
            has_exported_program=model_json_entry is not None,
            has_aoti=aoti_wrapper_so_entry is not None,
            has_deepmd_dpmodel=dp_model_entry is not None,
            has_deepmd_metadata=dp_meta_entry is not None,
            model_json_entry=model_json_entry,
            aoti_wrapper_so_entry=aoti_wrapper_so_entry,
            aoti_device_key=aoti_device_key,
            deepmd_model_json_entry=dp_model_entry,
            deepmd_metadata_entry=dp_meta_entry,
            extra_entries=extra_entries,
        )


def _parse_sym_int_value(raw: typing.Any) -> int | str:
    if _is_strict_int(raw):
        return int(raw)
    if isinstance(raw, dict):
        if "as_int" in raw and _is_strict_int(raw["as_int"]):
            return int(raw["as_int"])
        if "as_expr" in raw:
            expr = raw["as_expr"]
            if isinstance(expr, dict):
                return str(expr.get("expr_str", ""))
            return str(expr)
        if "as_name" in raw:
            return str(raw["as_name"])
    return str(raw)


def _decode_constant_value(raw: typing.Any) -> typing.Any:
    """Decode a PT2 ``ConstantValue`` tagged union (``as_int``, ``as_float``, ...)."""
    if not isinstance(raw, dict):
        return raw
    if "as_none" in raw:
        return None
    if "as_int" in raw:
        return int(raw["as_int"])
    if "as_float" in raw:
        return float(raw["as_float"])
    if "as_bool" in raw:
        return bool(raw["as_bool"])
    if "as_string" in raw:
        return str(raw["as_string"])
    return raw


def _parse_tensor_meta(raw: dict[str, typing.Any]) -> Pt2TensorMeta:
    dtype_code = int(raw.get("dtype", 7))
    dtype_name = PT2_SCALAR_TYPE_TO_STR.get(dtype_code, f"unknown({dtype_code})")
    sizes = tuple(_parse_sym_int_value(s) for s in raw.get("sizes", ()))
    strides = tuple(_parse_sym_int_value(s) for s in raw.get("strides", ()))
    offset = _parse_sym_int_value(raw.get("storage_offset", 0))
    return Pt2TensorMeta(
        dtype_code=dtype_code,
        dtype_name=dtype_name,
        sizes=sizes,
        strides=strides,
        storage_offset=offset,
    )


def _parse_input_spec(raw: dict[str, typing.Any]) -> Pt2InputSpec:
    if "parameter" in raw:
        sub = raw["parameter"]
        return Pt2InputSpec(
            kind="parameter",
            arg_name=str(sub["arg"]["name"]),
            target_name=str(sub["parameter_name"]),
        )
    if "buffer" in raw:
        sub = raw["buffer"]
        return Pt2InputSpec(
            kind="buffer",
            arg_name=str(sub["arg"]["name"]),
            target_name=str(sub["buffer_name"]),
        )
    if "tensor_constant" in raw:
        sub = raw["tensor_constant"]
        return Pt2InputSpec(
            kind="tensor_constant",
            arg_name=str(sub["arg"]["name"]),
            target_name=str(sub["tensor_constant_name"]),
        )
    if "user_input" in raw:
        sub = raw["user_input"]
        arg = sub.get("arg", {})
        if "as_tensor" in arg:
            return Pt2InputSpec(
                kind="user_input",
                arg_name=str(arg["as_tensor"]["name"]),
                arg_kind="as_tensor",
            )
        if "as_sym_int" in arg:
            si = arg["as_sym_int"]
            if isinstance(si, dict) and "as_int" in si:
                return Pt2InputSpec(
                    kind="constant_input",
                    arg_name=None,
                    arg_kind="as_int",
                    constant_value=int(si["as_int"]),
                )
            return Pt2InputSpec(
                kind="user_input",
                arg_name=str(_parse_sym_int_value(si)),
                arg_kind="as_sym_int",
            )
        if "as_sym_float" in arg:
            sf = arg["as_sym_float"]
            if isinstance(sf, dict) and "as_float" in sf:
                return Pt2InputSpec(
                    kind="constant_input",
                    arg_name=None,
                    arg_kind="as_float",
                    constant_value=float(sf["as_float"]),
                )
            return Pt2InputSpec(
                kind="user_input",
                arg_name=str(
                    sf["as_name"] if isinstance(sf, dict) and "as_name" in sf else sf
                ),
                arg_kind="as_sym_float",
            )
        if "as_sym_bool" in arg:
            sb = arg["as_sym_bool"]
            if isinstance(sb, dict) and "as_bool" in sb:
                return Pt2InputSpec(
                    kind="constant_input",
                    arg_name=None,
                    arg_kind="as_bool",
                    constant_value=bool(sb["as_bool"]),
                )
            return Pt2InputSpec(
                kind="user_input",
                arg_name=str(
                    sb["as_name"] if isinstance(sb, dict) and "as_name" in sb else sb
                ),
                arg_kind="as_sym_bool",
            )
        if "as_int" in arg:
            return Pt2InputSpec(
                kind="constant_input",
                arg_name=None,
                arg_kind="as_int",
                constant_value=int(arg["as_int"]),
            )
        if "as_float" in arg:
            return Pt2InputSpec(
                kind="constant_input",
                arg_name=None,
                arg_kind="as_float",
                constant_value=float(arg["as_float"]),
            )
        if "as_bool" in arg:
            return Pt2InputSpec(
                kind="constant_input",
                arg_name=None,
                arg_kind="as_bool",
                constant_value=bool(arg["as_bool"]),
            )
        if "as_string" in arg:
            return Pt2InputSpec(
                kind="constant_input",
                arg_name=None,
                arg_kind="as_string",
                constant_value=str(arg["as_string"]),
            )
        if "as_none" in arg:
            return Pt2InputSpec(
                kind="constant_input",
                arg_name=None,
                arg_kind="as_none",
                constant_value=None,
            )
        return Pt2InputSpec(kind="user_input", arg_name=None, arg_kind="unknown")
    if "constant_input" in raw:
        sub = raw["constant_input"]
        return Pt2InputSpec(
            kind="constant_input",
            arg_name=str(sub.get("name", "")) or None,
            arg_kind="constant",
            constant_value=_decode_constant_value(sub.get("value")),
        )
    if "token" in raw:
        sub = raw["token"]
        return Pt2InputSpec(
            kind="token",
            arg_name=str(sub["arg"]["name"]),
            arg_kind="token",
        )
    if "custom_obj" in raw:
        sub = raw["custom_obj"]
        return Pt2InputSpec(
            kind="custom_obj",
            arg_name=str(sub["arg"]["name"]),
            arg_kind="custom_obj",
            target_name=str(sub.get("custom_obj_name", "")),
        )
    raise ValueError(f"Unsupported PT2 InputSpec entry: {list(raw.keys())}")


def _parse_output_spec(raw: dict[str, typing.Any]) -> Pt2OutputSpec:
    for kind in (
        "user_output",
        "buffer_mutation",
        "gradient_to_parameter",
        "gradient_to_user_input",
        "user_input_mutation",
        "loss_output",
        "token",
    ):
        if kind in raw:
            sub = raw[kind]
            arg = sub.get("arg", {})
            if "as_tensor" in arg:
                return Pt2OutputSpec(
                    kind=kind,
                    arg_name=str(arg["as_tensor"]["name"]),
                    arg_kind="as_tensor",
                )
            if "as_sym_int" in arg:
                si = arg["as_sym_int"]
                if (
                    isinstance(si, dict)
                    and "as_int" in si
                    and _is_strict_int(si["as_int"])
                ):
                    return Pt2OutputSpec(
                        kind=kind,
                        arg_name=None,
                        arg_kind="as_int",
                        constant_value=int(si["as_int"]),
                    )
                return Pt2OutputSpec(
                    kind=kind,
                    arg_name=str(_parse_sym_int_value(si)),
                    arg_kind="as_sym_int",
                )
            if "as_sym_float" in arg:
                sf = arg["as_sym_float"]
                if isinstance(sf, dict) and "as_float" in sf:
                    return Pt2OutputSpec(
                        kind=kind,
                        arg_name=None,
                        arg_kind="as_float",
                        constant_value=float(sf["as_float"]),
                    )
                return Pt2OutputSpec(
                    kind=kind,
                    arg_name=str(
                        sf["as_name"]
                        if isinstance(sf, dict) and "as_name" in sf
                        else sf
                    ),
                    arg_kind="as_sym_float",
                )
            if "as_sym_bool" in arg:
                sb = arg["as_sym_bool"]
                if isinstance(sb, dict) and "as_bool" in sb:
                    return Pt2OutputSpec(
                        kind=kind,
                        arg_name=None,
                        arg_kind="as_bool",
                        constant_value=bool(sb["as_bool"]),
                    )
                return Pt2OutputSpec(
                    kind=kind,
                    arg_name=str(
                        sb["as_name"]
                        if isinstance(sb, dict) and "as_name" in sb
                        else sb
                    ),
                    arg_kind="as_sym_bool",
                )
            if "as_int" in arg:
                return Pt2OutputSpec(
                    kind=kind,
                    arg_name=None,
                    arg_kind="as_int",
                    constant_value=int(arg["as_int"]),
                )
            if "as_float" in arg:
                return Pt2OutputSpec(
                    kind=kind,
                    arg_name=None,
                    arg_kind="as_float",
                    constant_value=float(arg["as_float"]),
                )
            if "as_bool" in arg:
                return Pt2OutputSpec(
                    kind=kind,
                    arg_name=None,
                    arg_kind="as_bool",
                    constant_value=bool(arg["as_bool"]),
                )
            if "as_none" in arg:
                return Pt2OutputSpec(
                    kind=kind,
                    arg_name=None,
                    arg_kind="as_none",
                    constant_value=None,
                )
            if "name" in arg:
                return Pt2OutputSpec(
                    kind=kind, arg_name=str(arg["name"]), arg_kind="as_tensor"
                )
            return Pt2OutputSpec(kind=kind, arg_name=None, arg_kind="unknown")
    raise ValueError(f"Unsupported PT2 OutputSpec entry: {list(raw.keys())}")


def _decode_raw_tensor(
    raw_bytes: bytes,
    meta: Pt2TensorMeta,
    *,
    byteorder: str = "little",
) -> np.ndarray:
    """Decode a raw little/big-endian binary tensor payload into a contiguous NumPy array.

    Supports ``storage_offset``, non-contiguous ``strides``, and ``bfloat16``
    (promoted cleanly to ``float32`` via pure-NumPy bit shifting).
    """
    import numpy as np

    endian = "<" if byteorder.lower() != "big" else ">"
    code = meta.dtype_code
    itemsize = PT2_SCALAR_TYPE_ITEMSIZE.get(code)
    if itemsize is None:
        raise ValueError(f"Unsupported PT2 weight ScalarType code: {code}")

    sizes: list[int] = []
    for s in meta.sizes:
        if not _is_strict_int(s):
            raise ValueError(f"Weight tensor has non-concrete symbolic size {s!r}")
        if int(s) < 0:
            raise ValueError(f"Weight tensor has negative dimension size {s!r}")
        sizes.append(int(s))

    strides: list[int] = []
    for st in meta.strides:
        if not _is_strict_int(st):
            raise ValueError(f"Weight tensor has non-concrete symbolic stride {st!r}")
        strides.append(int(st))

    if not _is_strict_int(meta.storage_offset):
        raise ValueError(
            f"Weight tensor has non-concrete symbolic storage_offset {meta.storage_offset!r}"
        )
    offset = int(meta.storage_offset)
    if offset < 0:
        raise ValueError(f"Negative tensor storage_offset: {offset}")

    shape = tuple(sizes)
    if strides and len(strides) != len(shape):
        raise ValueError(
            f"Weight tensor strides length ({len(strides)}) does not match "
            f"shape rank ({len(shape)}): shape={shape}, strides={strides}"
        )

    numel = math.prod(shape) if shape else 1

    # BFloat16: 16-bit upper half of IEEE-754 float32.
    if code == 13:
        raw_dt = np.dtype(f"{endian}u2")
        flat_u16 = np.frombuffer(raw_bytes, dtype=raw_dt)
        arr_u16 = _apply_offset_and_strides(flat_u16, shape, strides, offset, numel)
        f32_bits = arr_u16.astype(np.uint32) << np.uint32(16)
        return f32_bits.view(np.float32).copy()

    np_dt_map: dict[int, str] = {
        1: "u1",
        2: "i1",
        3: f"{endian}i2",
        4: f"{endian}i4",
        5: f"{endian}i8",
        6: f"{endian}f2",
        7: f"{endian}f4",
        8: f"{endian}f8",
        10: f"{endian}c8",
        11: f"{endian}c16",
        12: "?",
        28: f"{endian}u2",
        34: f"{endian}u4",
        35: f"{endian}u8",
    }
    np_dt = np.dtype(np_dt_map[code])
    flat = np.frombuffer(raw_bytes, dtype=np_dt)
    arr = _apply_offset_and_strides(flat, shape, strides, offset, numel)
    native_dt = np_dt.newbyteorder("=")
    return np.ascontiguousarray(arr, dtype=native_dt)


def _apply_offset_and_strides(
    flat: np.ndarray,
    shape: tuple[int, ...],
    strides: list[int],
    offset: int,
    numel: int,
) -> np.ndarray:
    import numpy as np

    if numel == 0:
        return np.empty(shape, dtype=flat.dtype)

    if not shape:
        if offset >= flat.size:
            raise ValueError(
                f"Scalar tensor storage_offset {offset} exceeds buffer length {flat.size}"
            )
        return flat[offset].reshape(())

    if strides:
        max_idx = offset
        min_idx = offset
        for dim, st in zip(shape, strides, strict=True):
            span = (dim - 1) * st
            if span >= 0:
                max_idx += span
            else:
                min_idx += span
        if min_idx < 0 or max_idx >= flat.size:
            raise ValueError(
                f"Tensor view (shape={shape}, strides={strides}, offset={offset}) "
                f"exceeds raw buffer length {flat.size}"
            )
        itemsize = flat.dtype.itemsize
        byte_strides = tuple(st * itemsize for st in strides)
        base = flat[offset:]
        return np.lib.stride_tricks.as_strided(
            base, shape=shape, strides=byte_strides
        ).copy()

    end = offset + numel
    if end > flat.size:
        raise ValueError(
            f"Contiguous tensor slice [{offset}:{end}] exceeds raw buffer length {flat.size}"
        )
    return flat[offset:end].reshape(shape).copy()


def _load_payload_config(
    zf: zipfile.ZipFile,
    names: list[str],
    names_set: set[str],
    *,
    config_suffix: str,
    data_subdir: str,
    byteorder: str,
) -> dict[str, np.ndarray]:
    """Read ``model_weights_config.json`` or ``model_constants_config.json``."""
    cfg_entry = _find_entry_by_suffix(names, (config_suffix,))
    if cfg_entry is None:
        return {}
    cfg = json.loads(zf.read(cfg_entry).decode("utf-8"))
    payload_meta = cfg.get("config")
    if not isinstance(payload_meta, dict):
        raise ValueError(  # noqa: TRY004 - preserve ValueError API contract
            f"Malformed PT2 payload config {cfg_entry!r}: expected dict 'config'"
        )

    cfg_prefix = cfg_entry.rsplit("/", 1)[0] + "/" if "/" in cfg_entry else ""
    out: dict[str, np.ndarray] = {}
    for fqn, entry in payload_meta.items():
        if not isinstance(entry, dict):
            raise ValueError(  # noqa: TRY004 - preserve ValueError API contract
                f"Malformed PT2 payload entry for {fqn!r} in {cfg_entry!r}"
            )
        if entry.get("use_pickle", False):
            raise ValueError(
                f"PT2 archive entry {fqn!r} uses pickle serialization (`use_pickle: true`), "
                "which is rejected by the zero-PyTorch/no-pickle PT2 loader for safety. "
                "Re-export with `torch.export.save` (PyTorch >= 2.6 PT2 archive format)."
            )
        raw_path = entry.get("path_name")
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError(
                f"PT2 payload entry {fqn!r} in {cfg_entry!r} is missing 'path_name'"
            )
        path_name = _validate_relative_zip_subpath(raw_path, field_label="path_name")
        tensor_meta_raw = entry.get("tensor_meta")
        if not isinstance(tensor_meta_raw, dict):
            raise ValueError(  # noqa: TRY004 - preserve ValueError API contract
                f"PT2 payload entry {fqn!r} in {cfg_entry!r} is missing 'tensor_meta'"
            )
        meta = _parse_tensor_meta(tensor_meta_raw)

        # Restrict resolution strictly to the payload config directory or data_subdir.
        member: str | None = None
        direct_cand = f"{cfg_prefix}{path_name}"
        if direct_cand in names_set:
            member = direct_cand
        else:
            subdir_cand = f"{data_subdir}/{path_name}"
            if subdir_cand in names_set:
                member = subdir_cand
            else:
                member = _find_entry_by_suffix(names, (subdir_cand,))
        if member is None:
            raise FileNotFoundError(
                f"PT2 archive is missing binary payload {path_name!r} under "
                f"{data_subdir!r} for {fqn!r}"
            )
        out[str(fqn)] = _decode_raw_tensor(zf.read(member), meta, byteorder=byteorder)
    return out


def load_pt2_archive(source: str | Path | Pt2Archive) -> Pt2Archive:
    """Load a ``torch.export.save`` ``.pt2`` / ``.pte`` archive without importing PyTorch.

    Decodes ``models/model.json``, raw binary weights (``data/weights/*``),
    constants (``data/constants/*``), and any embedded ``extra/*`` files.
    """
    if isinstance(source, Pt2Archive):
        return source

    info = inspect_pt2_archive(source)
    if not info.has_exported_program or info.model_json_entry is None:
        raise ValueError(
            f"Archive {source!r} (detected kind={info.kind!r}) does not contain an "
            "ExportedProgram `models/model.json` graph. "
            + (
                "It is a compiled AOTInductor (.pt2) package; use the AOTI runtime "
                "or DeePMD dpmodel loader instead."
                if info.has_aoti
                else "Re-export with `torch.export.save(exported_program, path)`."
            )
        )

    with zipfile.ZipFile(source, "r") as zf:
        names = zf.namelist()
        names_set = set(names)
        model_doc = json.loads(zf.read(info.model_json_entry).decode("utf-8"))
        gm = model_doc["graph_module"]
        g_doc = gm["graph"]
        sig_doc = gm["signature"]

        sv = model_doc.get("schema_version", {})
        schema_ver = (int(sv.get("major", 0)), int(sv.get("minor", 0)))

        nodes = tuple(
            Pt2Node(
                name=str(nd.get("name", f"node_{idx}")),
                target=str(nd["target"]),
                inputs=tuple(
                    Pt2NamedArg(
                        name=str(inp.get("name", "")),
                        arg=dict(inp.get("arg", {})),
                        kind=int(inp.get("kind", 1)),
                    )
                    for inp in nd.get("inputs", ())
                ),
                outputs=tuple(dict(o) for o in nd.get("outputs", ())),
                metadata=dict(nd.get("metadata", {}) or {}),
            )
            for idx, nd in enumerate(g_doc.get("nodes", ()))
        )

        input_specs = tuple(
            _parse_input_spec(s) for s in sig_doc.get("input_specs", ())
        )
        output_specs = tuple(
            _parse_output_spec(s) for s in sig_doc.get("output_specs", ())
        )
        tensor_values = {
            str(k): _parse_tensor_meta(v)
            for k, v in (g_doc.get("tensor_values", {}) or {}).items()
            if isinstance(v, dict)
        }

        graph = Pt2Graph(
            inputs=tuple(dict(i) for i in g_doc.get("inputs", ())),
            nodes=nodes,
            outputs=tuple(dict(o) for o in g_doc.get("outputs", ())),
            input_specs=input_specs,
            output_specs=output_specs,
            tensor_values=tensor_values,
            sym_int_values=dict(g_doc.get("sym_int_values", {}) or {}),
            sym_float_values=dict(g_doc.get("sym_float_values", {}) or {}),
            sym_bool_values=dict(g_doc.get("sym_bool_values", {}) or {}),
            schema_version=schema_ver,
        )

        has_weights_cfg = (
            _find_entry_by_suffix(names, ("data/weights/model_weights_config.json",))
            is not None
        )
        legacy_pickle = _find_entry_by_suffix(
            names, ("serialized_state_dict.pt", "serialized_constants.pt")
        )
        if not has_weights_cfg and legacy_pickle is not None:
            raise ValueError(
                f"PT2 archive {source!r} stores weights in legacy pickle file "
                f"{legacy_pickle!r} (`use_pickle`), which is unsupported by the "
                "zero-PyTorch/no-pickle PT2 loader. Re-export with PyTorch >= 2.6 "
                "`torch.export.save` (PT2 archive format)."
            )

        weights = _load_payload_config(
            zf,
            names,
            names_set,
            config_suffix="data/weights/model_weights_config.json",
            data_subdir="data/weights",
            byteorder=info.byteorder,
        )
        constants = _load_payload_config(
            zf,
            names,
            names_set,
            config_suffix="data/constants/model_constants_config.json",
            data_subdir="data/constants",
            byteorder=info.byteorder,
        )
        extra_files = {
            rel: zf.read(member) for rel, member in info.extra_entries.items()
        }

    return Pt2Archive(
        info=info,
        graph=graph,
        weights=weights,
        constants=constants,
        extra_files=extra_files,
    )
