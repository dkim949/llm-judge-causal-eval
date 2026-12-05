"""Style counts.

Arena battles use the totals already stored in ``conv_metadata``. The text
counter is for the offline judge and for later rewrites. It is not a second
definition of the Arena covariates.
"""

from __future__ import annotations

import math
import re
from typing import Any

_HEADER = re.compile(r"(?m)^#{1,6}\s")
_LIST = re.compile(r"(?m)^\s*(?:[-*+]|\d+\.)\s")
_BOLD = re.compile(r"\*\*|__")


def counts_from_text(text: str) -> dict[str, float]:
    """Character length and markdown marker counts.

    Bold is the number of ``**`` and ``__`` markers, not the number of pairs.
    That matches the Arena metadata, which counts those markers separately.
    """
    return {
        "length": float(len(text)),
        "headers": float(len(_HEADER.findall(text))),
        "lists": float(len(_LIST.findall(text))),
        "bold": float(len(_BOLD.findall(text))),
    }


def counts_from_metadata(metadata: Any, side: str) -> dict[str, float]:
    """Read one side (``a`` or ``b``) of an Arena ``conv_metadata`` struct."""
    if side not in {"a", "b"}:
        raise ValueError("side must be 'a' or 'b'")
    meta = _mapping(metadata)
    return {
        "length": _number(meta.get(f"sum_assistant_{side}_tokens")),
        "headers": _sum_numbers(meta.get(f"header_count_{side}")),
        "lists": _sum_numbers(meta.get(f"list_count_{side}")),
        "bold": _sum_numbers(meta.get(f"bold_count_{side}")),
    }


def _mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "as_py"):
        converted = value.as_py()
        if isinstance(converted, dict):
            return converted
    if hasattr(value, "tolist"):
        converted = value.tolist()
        if isinstance(converted, dict):
            return converted
    if hasattr(value, "_asdict"):
        return dict(value._asdict())
    return {}


def _sum_numbers(value: Any) -> float:
    mapping = _mapping(value)
    if mapping:
        return float(sum(_number(item) for item in mapping.values()))
    return _number(value)


def _number(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        if value != value:  # NaN
            return 0.0
    except TypeError:
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(number):
        return 0.0
    return number
