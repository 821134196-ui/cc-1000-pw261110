"""Scalar reference interpreter.

This module is the executable specification: one row at a time, recursive
tree walk, no masks, no shortcuts.  Every result produced by
:mod:`columnar_expr.columnar` must be identical to the result produced here
for the same rows, including error kinds/messages and error precedence.

Missing columns are discovered lazily *per row*.  That is deliberate: a
column only referenced by a branch that a row never takes must not make the
row fail.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from . import semantics
from .nodes import BinOp, CastInt, Column, Expr, If, Literal
from .values import Cell


def eval_row(expr: Expr, row: Mapping[str, Cell]) -> Cell:
    """Evaluate ``expr`` for a single row mapping."""

    if isinstance(expr, Literal):
        return semantics.literal_cell(expr.value)
    if isinstance(expr, Column):
        if expr.name not in row:
            return semantics.missing_column_err(expr.name)
        return row[expr.name]
    if isinstance(expr, CastInt):
        return semantics.cast_int_cell(eval_row(expr.child, row))
    if isinstance(expr, BinOp):
        left = eval_row(expr.left, row)
        right = eval_row(expr.right, row)
        return semantics.binop_cell(expr.op, left, right)
    if isinstance(expr, If):
        kind, cond_cell = semantics.condition_truth(eval_row(expr.cond, row))
        if kind == "error":
            return cond_cell
        if kind == "null":
            return None
        if kind == "true":
            return eval_row(expr.then, row)
        return eval_row(expr.otherwise, row)
    raise TypeError(f"unknown expression node {type(expr).__name__}")


def evaluate_scalar(expr: Expr, rows: Sequence[Mapping[str, Cell]]) -> list[Cell]:
    """Evaluate ``expr`` over ``rows``, returning one cell per input row."""

    return [eval_row(expr, row) for row in rows]
