"""Backward-compatible re-exports for :mod:`generative_compiler.array_api._symbolic_int`.

The canonical implementation now lives in
:mod:`generative_compiler.array_api._symbolic_int`.
"""

from __future__ import annotations

from generative_compiler.array_api._symbolic_int import (
    _compute_sliced_shape as _compute_sliced_shape,
)
from generative_compiler.array_api._symbolic_int import (
    _DeferredBoolAsInt as _DeferredBoolAsInt,
)
from generative_compiler.array_api._symbolic_int import (
    _DeferredIntGather as _DeferredIntGather,
)
from generative_compiler.array_api._symbolic_int import (
    _DeferredIntMasked as _DeferredIntMasked,
)
from generative_compiler.array_api._symbolic_int import (
    _DeferredIntSlice as _DeferredIntSlice,
)
from generative_compiler.array_api._symbolic_int import (
    _DeferredIntStaticTake as _DeferredIntStaticTake,
)
from generative_compiler.array_api._symbolic_int import (
    _DeferredIntTile as _DeferredIntTile,
)
from generative_compiler.array_api._symbolic_int import (
    _DeferredPairIndex as _DeferredPairIndex,
)
from generative_compiler.array_api._symbolic_int import (
    _IntExprMixin as _IntExprMixin,
)
from generative_compiler.array_api._symbolic_int import (
    _is_int64_like as _is_int64_like,
)
from generative_compiler.array_api._symbolic_int import (
    _SymbolicIntStack as _SymbolicIntStack,
)
