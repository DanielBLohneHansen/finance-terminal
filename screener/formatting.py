"""Number formats."""

from __future__ import annotations

DASH = "–"


def number(value: float | None, decimals: int = 0, sign: bool = False) -> str:
    if value is None:
        return DASH
    value = round(value, decimals) or 0.0  # avoids "−0"
    text = f"{value:{'+' if sign else ''},.{decimals}f}"
    return text.replace("-", "−")


def percent(value: float | None, decimals: int = 1, sign: bool = False) -> str:
    return DASH if value is None else number(value * 100, decimals, sign) + "%"


def multiple(value: float | None) -> str:
    return DASH if value is None else number(value, 1) + "x"
