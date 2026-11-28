"""Value and error domain shared by the scalar and columnar evaluators.

A cell is either a *value* (``int``, ``str`` or ``None`` for SQL-style null)
or an :class:`Err`.  Errors are ordinary data: an evaluator never lets one
row's error abort the evaluation of a batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias, Union

Value: TypeAlias = Union[int, str, None]
Cell: TypeAlias = Union[int, str, None, "Err"]


@dataclass(frozen=True, slots=True)
class Err:
    """A row-local evaluation error.

    ``kind`` is a stable machine-readable category; ``message`` is meant for
    diagnostics and is identical between the scalar and columnar engines.
    """

    kind: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


# Stable error categories.
INVALID_CAST = "invalid_cast"
TYPE_ERROR = "type_error"
DIVISION_BY_ZERO = "division_by_zero"
MISSING_COLUMN = "missing_column"
