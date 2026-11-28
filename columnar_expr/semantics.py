"""Cell-level semantics shared by the scalar and columnar evaluators.

Keeping every per-row rule in one module is what makes the two engines
comparable: they differ only in *scheduling* (one row at a time versus a
batch with a selection mask), never in what an operator means.
"""

from __future__ import annotations

import re

from .values import (
    DIVISION_BY_ZERO,
    INVALID_CAST,
    MISSING_COLUMN,
    TYPE_ERROR,
    Cell,
    Err,
    Value,
)

ARITHMETIC_OPS = frozenset({"+", "-", "*", "/"})
COMPARISON_OPS = frozenset({"==", "!=", "<", "<=", ">", ">="})

_ASCII_INT = re.compile(r"[+-]?[0-9]+")
_ASCII_SPACE = " \t\n\r\f\v"


def type_name(cell: Cell) -> str:
    if cell is None:
        return "null"
    if isinstance(cell, bool):
        return "boolean"
    if isinstance(cell, int):
        return "integer"
    if isinstance(cell, str):
        return "string"
    return type(cell).__name__


def _is_int(cell: Cell) -> bool:
    # ``bool`` is a subclass of ``int`` in Python, but it is a distinct
    # type in this value domain and must not silently enter integer math.
    return isinstance(cell, int) and not isinstance(cell, bool)


def _err(kind: str, message: str) -> Err:
    return Err(kind, message)


def missing_column_err(name: str) -> Err:
    return _err(MISSING_COLUMN, f"no column named {name!r}")


def invalid_cast_err(cell: Cell) -> Err:
    return _err(INVALID_CAST, f"cannot convert {cell!r} to integer")


def cast_int_cell(cell: Cell) -> Cell:
    """Cast a single cell to integer, SQL-null-preserving and row-local.

    Conversion is intentionally strict: optional sign plus ASCII digits,
    surrounding ASCII whitespace allowed.  ``"1.5"``, ``"0x10"``,
    ``"1_000"``, empty strings and non-ASCII digits are all invalid casts.
    A failed cast is data, never an exception.
    """

    if isinstance(cell, Err):
        return cell
    if cell is None:
        return None
    if isinstance(cell, bool):
        # The value domain is integer / string / null; booleans are a
        # distinct type and do not silently degrade to 0/1.
        return invalid_cast_err(cell)
    if isinstance(cell, int):
        return cell
    if isinstance(cell, str):
        text = cell.strip(_ASCII_SPACE)
        if _ASCII_INT.fullmatch(text):
            return int(text, 10)
        return invalid_cast_err(cell)
    return invalid_cast_err(cell)


def _type_error(op: str, left: Cell, right: Cell) -> Err:
    return _err(
        TYPE_ERROR,
        f"operator {op!r} got {type_name(left)} and {type_name(right)}",
    )


def _truncating_divide(left: int, right: int) -> int:
    """Integer division truncating toward zero (C/SQL style, not floor)."""

    quotient = abs(left) // abs(right)
    if (left < 0) != (right < 0):
        quotient = -quotient
    return quotient


def binop_cell(op: str, left: Cell, right: Cell) -> Cell:
    """Apply a binary operator to one row.

    Error precedence is fixed left-before-right, so every implementation
    (scalar, masked, any future execution order) reports the same error for
    a row where both operands fail.
    """

    if isinstance(left, Err):
        return left
    if isinstance(right, Err):
        return right
    if left is None or right is None:
        return None

    if op in ARITHMETIC_OPS:
        if not (_is_int(left) and _is_int(right)):
            return _type_error(op, left, right)
        left_i = int(left)
        right_i = int(right)
        if op == "+":
            return left_i + right_i
        if op == "-":
            return left_i - right_i
        if op == "*":
            return left_i * right_i
        if right_i == 0:
            return _err(DIVISION_BY_ZERO, "division by zero")
        return _truncating_divide(left_i, right_i)

    if op in COMPARISON_OPS:
        both_ints = _is_int(left) and _is_int(right)
        both_strs = isinstance(left, str) and isinstance(right, str)
        if not (both_ints or both_strs):
            return _type_error(op, left, right)
        if op == "==":
            return int(left == right)
        if op == "!=":
            return int(left != right)
        if op == "<":
            return int(left < right)
        if op == "<=":
            return int(left <= right)
        if op == ">":
            return int(left > right)
        return int(left >= right)

    return _err(TYPE_ERROR, f"unknown operator {op!r}")


def condition_truth(cell: Cell) -> tuple[str, Cell]:
    """Classify an ``if`` condition for one row.

    Returns ``("error", Err)``, ``("null", None)``, ``("true", 1)`` or
    ``("false", 0)``.  A null condition selects *neither* branch; strings and
    other non-integer conditions are row-local type errors.
    """

    if isinstance(cell, Err):
        return "error", cell
    if cell is None:
        return "null", None
    if _is_int(cell):
        return ("true", 1) if cell != 0 else ("false", 0)
    return (
        "error",
        _err(TYPE_ERROR, f"condition must be integer, got {type_name(cell)}"),
    )


def literal_cell(value: Value) -> Cell:
    return value
