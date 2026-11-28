"""Diagnostics helpers for locating row-local errors in batch results."""

from __future__ import annotations

from typing import Iterable, Sequence

from .values import Cell, Err


def error_rows(cells: Sequence[Cell], offset: int = 0) -> list[tuple[int, Err]]:
    """Return ``(global_row_index, error)`` for every failed row.

    ``offset`` is the global index of ``cells[0]``; it lets a caller report
    errors from a chunk using the batch-wide row numbers.
    """

    return [
        (offset + index, cell)
        for index, cell in enumerate(cells)
        if isinstance(cell, Err)
    ]


def error_rows_per_chunk(
    chunk_results: Iterable[Sequence[Cell]]
) -> list[list[tuple[int, Err]]]:
    """Error locations for each chunk, using batch-wide row numbers."""

    reports: list[list[tuple[int, Err]]] = []
    offset = 0
    for cells in chunk_results:
        reports.append(error_rows(cells, offset))
        offset += len(cells)
    return reports


def first_error(cells: Sequence[Cell], offset: int = 0) -> tuple[int, Err] | None:
    """The earliest failed row, if any."""

    found = error_rows(cells, offset)
    return found[0] if found else None
