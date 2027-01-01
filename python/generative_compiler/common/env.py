"""Environment variable lookup helpers supporting canonical and legacy names.

Canonical compiler environment variables use the ``GENERATIVE_COMPILER_*`` or
``GC_*`` prefix.  Legacy ``GENERATIVEQC_*`` and ``GQC_*`` names remain
supported as automatic fallbacks for downstream compatibility.
"""

from __future__ import annotations

import os


def env_get(
    primary: str,
    *legacy: str,
    default: str | None = None,
) -> str | None:
    """Return the first set (non-empty) environment variable among ``primary`` and ``legacy``.

    When ``primary`` is explicitly set to an empty string ``""`` and no legacy
    variable overrides it, returns ``default``.
    """
    for name in (primary, *legacy):
        val = os.environ.get(name)
        if val is not None and val != "":
            return val
    return default


def env_flag_enabled(
    primary: str,
    *legacy: str,
    default: bool = True,
) -> bool:
    """Parse a boolean toggle environment variable with legacy fallback names.

    Recognizes ``0``/``false``/``no``/``off`` as False and
    ``1``/``true``/``yes``/``on`` as True; falls back to ``default`` otherwise.
    """
    raw = env_get(primary, *legacy)
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in ("0", "false", "no", "off"):
        return False
    if norm in ("1", "true", "yes", "on"):
        return True
    return default


__all__ = ["env_flag_enabled", "env_get"]
