"""Public Array API shape, axis, index, and exact-scalar validation helpers.

Downstream eager or hybrid frontends can reuse these validators so host
execution enforces the exact same shape, axis, and scalar contracts as
:mod:`generative_compiler.array_api.namespace` without touching private
attributes.
"""

from __future__ import annotations

from .namespace import (
    _axis as validate_axis,
)
from .namespace import (
    _creation_shape as validate_creation_shape,
)
from .namespace import (
    _exact as validate_exact_scalar,
)
from .namespace import (
    _expand_shape as validate_expand_shape,
)
from .namespace import (
    _generic_indices as generic_indices,
)
from .namespace import (
    _generic_scalar as validate_generic_scalar,
)
from .namespace import (
    _moveaxis_order as validate_moveaxis_order,
)
from .namespace import (
    _normalized_axes as normalize_axes,
)
from .namespace import (
    _permutation as validate_permutation,
)
from .namespace import (
    _reduction_axes as validate_reduction_axes,
)
from .namespace import (
    _reshape_shape as validate_reshape_shape,
)
from .namespace import (
    _shape as validate_shape,
)
from .namespace import (
    _squeezed_shape as validate_squeezed_shape,
)
from .namespace import (
    _take_axis as validate_take_axis,
)
from .namespace import (
    _take_indices as validate_take_indices,
)

__all__ = [
    "generic_indices",
    "normalize_axes",
    "validate_axis",
    "validate_creation_shape",
    "validate_exact_scalar",
    "validate_expand_shape",
    "validate_generic_scalar",
    "validate_moveaxis_order",
    "validate_permutation",
    "validate_reduction_axes",
    "validate_reshape_shape",
    "validate_shape",
    "validate_squeezed_shape",
    "validate_take_axis",
    "validate_take_indices",
]
