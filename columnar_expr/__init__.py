"""A small vectorized expression evaluator with row-local error semantics.

Public entry points:

* :func:`columnar_expr.evaluate_scalar` -- the reference interpreter.
* :func:`columnar_expr.evaluate_chunk` -- one column-major chunk.
* :func:`columnar_expr.evaluate_columnar` -- concatenated results over many
  chunks.
* :func:`columnar_expr.evaluate_chunks` -- per-chunk results.
"""

from .chunks import evaluate_chunks
from .columnar import Chunk, evaluate_chunk, evaluate_columnar
from .diagnostics import error_rows, error_rows_per_chunk, first_error
from .nodes import (
    BinOp,
    CastInt,
    Column,
    Expr,
    If,
    Literal,
    binop,
    col,
    if_,
    lit,
    to_int,
)
from .scalar import evaluate_scalar, eval_row
from .values import (
    DIVISION_BY_ZERO,
    INVALID_CAST,
    MISSING_COLUMN,
    TYPE_ERROR,
    Cell,
    Err,
    Value,
)

__all__ = [
    "BinOp",
    "CastInt",
    "Cell",
    "Chunk",
    "Column",
    "DIVISION_BY_ZERO",
    "Err",
    "Expr",
    "INVALID_CAST",
    "If",
    "Literal",
    "MISSING_COLUMN",
    "TYPE_ERROR",
    "Value",
    "binop",
    "col",
    "error_rows",
    "error_rows_per_chunk",
    "evaluate_chunk",
    "evaluate_chunks",
    "evaluate_columnar",
    "evaluate_scalar",
    "eval_row",
    "first_error",
    "if_",
    "lit",
    "to_int",
]
