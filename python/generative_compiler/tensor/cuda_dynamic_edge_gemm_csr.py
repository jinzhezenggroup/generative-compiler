"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cuda.cuda_dynamic_edge_gemm_csr`.

The canonical implementation lives in :mod:`generative_compiler.backends.cuda.cuda_dynamic_edge_gemm_csr`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.cuda_dynamic_edge_gemm_csr``
imports, monkeypatch targets, and downstream build-system source tracking.
"""

from __future__ import annotations

import sys as _sys
import typing as _typing

from ..backends.cuda import cuda_dynamic_edge_gemm_csr as _canonical
from ..backends.cuda.cuda_dynamic_edge_gemm_csr import *  # noqa: F403
from ..backends.cuda.cuda_dynamic_edge_gemm_csr import (
    _emit_edge_gemm_subgraph,  # noqa: F401
    _unwrap_static_view,  # noqa: F401
)


def __getattr__(name: str) -> _typing.Any:
    return getattr(_canonical, name)


_sys.modules[__name__] = _canonical
