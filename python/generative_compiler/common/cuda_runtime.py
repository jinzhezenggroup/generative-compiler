"""Native artifact/metrics ABI and allocation-snapshot synchronization.

The metrics layout matches src/tensor/cuda_runtime.cuh and its DFT consumers.
All providers share one lock so creation/destruction cannot corrupt another
provider's allocation delta. Execution on independent streams remains parallel.
"""

import ctypes
import threading
from dataclasses import dataclass
from pathlib import Path

CUDA_PREPARATION_LOCK = threading.RLock()
_PREPARATION_LOCK = CUDA_PREPARATION_LOCK


class CudaRuntimeMetrics(ctypes.Structure):
    """Native CUDA execution and allocation metrics ABI matching ``cuda_runtime.cuh``."""

    _fields_ = [
        ("owned_device_bytes", ctypes.c_uint64),
        ("provider_retained_bytes", ctypes.c_uint64),
        ("prepare_device_delta", ctypes.c_uint64),
        ("observed_device_delta", ctypes.c_uint64),
        *[
            (name, ctypes.c_double)
            for name in (
                "device_ms",
                "input_ms",
                "output_ms",
                "packing_ms",
                "library_ms",
                "kernel_ms",
            )
        ],
    ]


# Backwards-compatible alias for legacy callers importing ``_Metrics``.
_Metrics = CudaRuntimeMetrics


@dataclass(frozen=True)
class CudaArtifact:
    """Content-verified native artifact; compilation alone is not validation."""

    library: Path
    metadata: dict


__all__ = [
    "CUDA_PREPARATION_LOCK",
    "CudaArtifact",
    "CudaRuntimeMetrics",
]
