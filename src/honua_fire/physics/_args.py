"""Shared argument range and type checks for physics formulas."""

from __future__ import annotations

__all__ = []


def _check_range(
    name: str, value: float, low: float, high: float, *, open_low: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite int or float")
    x = float(value)
    if open_low:
        if not (low < x <= high):
            raise ValueError(f"{name} must be in ({low}, {high}]")
    elif not (low <= x <= high):
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return x


def _check_month(month: int) -> int:
    if isinstance(month, bool) or not isinstance(month, int) or not 1 <= month <= 12:
        raise ValueError("month must be an integer from 1 to 12")
    return month
