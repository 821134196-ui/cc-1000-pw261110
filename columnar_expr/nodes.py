"""Expression AST.

The AST is deliberately tiny.  The interesting constructs for this project
are:

* :class:`CastInt` -- a conversion that can fail on a per-row basis, and
* :class:`If` -- a conditional whose branches must only be evaluated for the
  rows that actually select them.

The evaluators pattern-match on these node types; the AST carries no
semantics of its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from .values import Value


@dataclass(frozen=True, slots=True)
class Literal:
    value: Value


@dataclass(frozen=True, slots=True)
class Column:
    name: str


@dataclass(frozen=True, slots=True)
class BinOp:
    """Arithmetic / comparison operator.

    Supported operators: ``+``, ``-``, ``*``, ``/`` (truncating integer
    division), ``==``, ``!=``, ``<``, ``<=``, ``>``, ``>=``.
    """

    op: str
    left: "Expr"
    right: "Expr"


@dataclass(frozen=True, slots=True)
class CastInt:
    child: "Expr"


@dataclass(frozen=True, slots=True)
class If:
    cond: "Expr"
    then: "Expr"
    otherwise: "Expr"


Expr = Union[Literal, Column, BinOp, CastInt, If]


# Small constructors so tests and callers do not have to spell out every
# dataclass.  They do not validate anything; evaluation reports ill-typed
# plans as per-row types errors.
def lit(value: Value) -> Literal:
    return Literal(value)


def col(name: str) -> Column:
    return Column(name)


def binop(op: str, left: Expr, right: Expr) -> BinOp:
    return BinOp(op, left, right)


def to_int(child: Expr) -> CastInt:
    return CastInt(child)


def if_(cond: Expr, then: Expr, otherwise: Expr) -> If:
    return If(cond, then, otherwise)
