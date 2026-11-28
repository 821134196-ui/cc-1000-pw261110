"""Evaluate several chunks, returning one result list per chunk.

Kept separate from :func:`evaluate_columnar` so callers can locate an
error's chunk as well as its row within that chunk.
"""

from __future__ import annotations

from typing import Iterable

from .columnar import Chunk, evaluate_chunk
from .nodes import Expr
from .values import Cell


def evaluate_chunks(
    expr: Expr,
    chunks: Iterable[Chunk],
    num_rows_per_chunk: Iterable[int] | None = None,
) -> list[list[Cell]]:
    chunks = list(chunks)
    counts = (
        [None] * len(chunks)
        if num_rows_per_chunk is None
        else list(num_rows_per_chunk)
    )
    if len(counts) != len(chunks):
        raise ValueError("num_rows_per_chunk does not match the number of chunks")
    return [evaluate_chunk(expr, chunk, n) for chunk, n in zip(chunks, counts)]
