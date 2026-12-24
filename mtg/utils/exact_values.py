"""Exact values shared by row comparisons and complete FK group sums."""
from decimal import Decimal, InvalidOperation
from datetime import datetime, timedelta, timezone

from .core import require

NUMERIC_DECIMALS = 6
NUMERIC_SCALE = 10 ** NUMERIC_DECIMALS
NUMERIC_UNIT = "millionths"


def scaled_number(value):
    """Convert original units to exact scaled integers, rejecting implicit rounding."""
    require(not isinstance(value, bool), "numeric_value", "Boolean is not a numeric amount")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        require(False, "numeric_value", "Expected a finite number")
    require(number.is_finite(), "numeric_value", "Expected a finite number")
    scaled = number * NUMERIC_SCALE
    require(scaled == scaled.to_integral_value(), "numeric_precision",
            f"Preprocess numeric values to at most {NUMERIC_DECIMALS} decimal places before Analysis")
    result = int(scaled)
    require(-(2 ** 63) <= result < 2 ** 63, "numeric_range", "Scaled value exceeds SQLite integer range")
    return result


def runtime_value(value, dtype):
    if value is None:
        return None
    if dtype in {"integer", "numerical"}:
        return scaled_number(value)
    if dtype == "datetime":
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        require(parsed.tzinfo is not None, "datetime_value", "Datetime requires a timezone")
        delta = parsed.astimezone(timezone.utc) - datetime(1970, 1, 1, tzinfo=timezone.utc)
        return (delta.days * 86400 + delta.seconds) * 1000000 + delta.microseconds
    return value


def original_value(value, dtype):
    """Decode a candidate without introducing rounding or losing CSV precision."""
    if value is None:
        return None
    if dtype == "integer":
        require(type(value) is int and value % NUMERIC_SCALE == 0, "integer_value", "Integer candidate needs whole units")
        return value // NUMERIC_SCALE
    if dtype == "numerical":
        result = float(Decimal(value) / NUMERIC_SCALE)
        require(scaled_number(result) == value, "numeric_precision", "Candidate cannot round-trip in CSV units")
        return result
    if dtype == "datetime":
        return (datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=value)).isoformat()
    return bool(value) if dtype == "boolean" else value
