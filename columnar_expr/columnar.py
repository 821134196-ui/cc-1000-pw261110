"""Vectorized (columnar) evaluator.

Input is a sequence of chunks.  A chunk is column-major -- ``{name: [cells]}``
-- and different chunks may hold different subsets/orderings of columns and
different numbers of rows.  Results are returned concatenated in chunk order.

The core of the module is ``_eval``: it evaluates an expression for a
*selection* of row positions and returns only those positions' results.  The
two constructs that need this are

* ``BinOp`` / ``CastInt``: plain elementwise mapping over the selection, and
* ``If``: the condition is evaluated over the selection, then the selection
  is split into true/false buckets and **each branch is evaluated only over
  its own bucket**.  The untaken branch is never touched for a row, so an
  illegal cast hiding there cannot fail that row (or the batch).  Condition
  errors and nulls produce row-local results and evaluate neither branch.

Errors are values: nothing in this module raises because a *row* is bad.
Structural problems (e.g. mismatched column lengths) are batch-construction
bugs and do raise ``ValueError``.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from . import semantics
from .nodes import BinOp, CastInt, Column, Expr, If, Literal
from .values import Cell

Chunk = Mapping[str, Sequence[Cell]]


def _chunk_length(chunk: Chunk) -> int:
    lengths = {len(values) for values in chunk.values()}
    if not lengths:
        return 0
    if len(lengths) > 1:
        raise ValueError(f"chunk columns disagree on row count: {sorted(lengths)}")
    return lengths.pop()


def _eval(expr: Expr, chunk: Chunk, sel: Sequence[int]) -> list[Cell]:
    """Evaluate ``expr`` at the positions in ``sel``.

    The returned list is aligned with ``sel`` positionally; results are never
    produced for rows outside the selection.
    """

    if isinstance(expr, Literal):
        return [semantics.literal_cell(expr.value) for _ in sel]
    if isinstance(expr, Column):
        values = chunk.get(expr.name)
        if values is None:
            return [semantics.missing_column_err(expr.name) for _ in sel]
        return [values[pos] for pos in sel]
    if isinstance(expr, CastInt):
        return [semantics.cast_int_cell(cell) for cell in _eval(expr.child, chunk, sel)]
    if isinstance(expr, BinOp):
        left = _eval(expr.left, chunk, sel)
        right = _eval(expr.right, chunk, sel)
        return [semantics.binop_cell(expr.op, l, r) for l, r in zip(left, right)]
    if isinstance(expr, If):
        conds = _eval(expr.cond, chunk, sel)
        out: list[Cell] = [None] * len(sel)
        then_slots: list[int] = []  # output indices needing the then branch
        then_rows: list[int] = []  # matching input positions
        else_slots: list[int] = []
        else_rows: list[int] = []
        for index, (pos, cond) in enumerate(zip(sel, conds)):
            kind, cond_cell = semantics.condition_truth(cond)
            if kind == "true":
                then_slots.append(index)
                then_rows.append(pos)
            elif kind == "false":
                else_slots.append(index)
                else_rows.append(pos)
            elif kind == "null":
                pass  # stays None: a null condition selects neither branch
            else:  # error
                out[index] = cond_cell
        then_vals = _eval(expr.then, chunk, then_rows)
        else_vals = _eval(expr.otherwise, chunk, else_rows)
        for slot, value in zip(then_slots, then_vals):
            out[slot] = value
        for slot, value in zip(else_slots, else_vals):
            out[slot] = value
        return out
    raise TypeError(f"unknown expression node {type(expr).__name__}")


def evaluate_chunk(expr: Expr, chunk: Chunk, num_rows: int | None = None) -> list[Cell]:
    """Evaluate ``expr`` over one column-major chunk.

    ``num_rows`` overrides the row count derived from the columns; it is
    useful for degenerate chunks (no columns) whose row count is carried
    out-of-band, and is required to agree with the columns otherwise.
    """

    derived = _chunk_length(chunk)
    if num_rows is None:
        n = derived
    else:
        if chunk and derived != num_rows:
            raise ValueError(
                f"num_rows={num_rows} disagrees with chunk row count {derived}"
            )
        n = num_rows
    return _eval(expr, chunk, range(n))


def evaluate_columnar(
    expr: Expr, chunks: Iterable[Chunk], num_rows_per_chunk: Iterable[int] | None = None
) -> list[Cell]:
    """Evaluate ``expr`` over several chunks, concatenating the results.

    ``num_rows_per_chunk`` supplies out-of-band row counts, needed only for
    chunks that have no columns (where the row count is not otherwise
    observable).
    """

    chunks = list(chunks)
    counts = (
        [None] * len(chunks)
        if num_rows_per_chunk is None
        else list(num_rows_per_chunk)
    )
    if len(counts) != len(chunks):
        raise ValueError("num_rows_per_chunk does not match the number of chunks")
    results: list[Cell] = []
    for chunk, n in zip(chunks, counts):
        results.extend(evaluate_chunk(expr, chunk, n))
    return results
