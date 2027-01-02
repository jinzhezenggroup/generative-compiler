"""Shared non-kernel helpers for MLIP C++/CUDA export bridge emitters.

This module intentionally contains zero CUDA ``__global__`` kernels.
"""

from __future__ import annotations

import typing


def _escape_c_str(text: str) -> str:
    """Escape backslashes and double quotes for embedding in a C++ string literal."""
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _slot_of(mapping: typing.Mapping[str, typing.Any], key: str) -> int:
    """Return the integer slot index for ``key`` in a manifest slot table, or ``-1``."""
    return int(mapping[key]["slot"]) if key in mapping else -1


def _sym_index(symbols: typing.Sequence[str], name: str) -> int:
    """Return the positional index of symbolic extent ``name`` in ``symbols``, or ``-1``."""
    return list(symbols).index(name) if name in symbols else -1


def emit_dladdr_weights_path_cpp(
    fn_name: str,
    anchor_symbol: str,
    default_filename: str,
    *,
    guard_unix: bool = False,
    strip_so_only: bool = False,
) -> str:
    """Emit a ``static std::string`` helper resolving a sidecar ``.weights.bin`` via ``dladdr``."""
    if strip_so_only:
        body = (
            '    if (p.size() > 3 && p.compare(p.size() - 3, 3, ".so") == 0) {\n'
            '      return p.substr(0, p.size() - 3) + ".weights.bin";\n'
            "    }\n"
            '    return p + ".weights.bin";'
        )
    else:
        body = (
            "    const std::size_t dot = p.rfind('.');\n"
            "    if (dot != std::string::npos) {\n"
            '      return p.substr(0, dot) + ".weights.bin";\n'
            "    }\n"
            '    return p + ".weights.bin";'
        )
    dl_block = (
        f"  Dl_info info = {{}};\n"
        f"  if (dladdr(reinterpret_cast<const void*>(&{anchor_symbol}), &info) != 0 &&\n"
        f"      info.dli_fname != nullptr) {{\n"
        f"    std::string p(info.dli_fname);\n"
        f"{body}\n"
        f"  }}\n"
    )
    if guard_unix:
        dl_block = f"#if defined(__unix__) || defined(__APPLE__)\n{dl_block}#endif\n"
    return (
        f"static std::string {fn_name}() {{\n"
        f"{dl_block}"
        f'  return std::string("{_escape_c_str(default_filename)}");\n'
        f"}}\n"
    )
