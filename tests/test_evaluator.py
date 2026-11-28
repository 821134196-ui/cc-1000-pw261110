"""Tests for the columnar expression evaluator.

The scalar interpreter is the oracle: for every test that exercises the
columnar engine we assert exact equality against the scalar result, including
error identity (``Err`` is a frozen dataclass, so equality covers kind and
message).

Run with: ``python3 -m unittest discover -s tests -v``
"""

from __future__ import annotations

import random
import unittest
from unittest import mock

from columnar_expr import (
    CastInt,
    Column,
    DIVISION_BY_ZERO,
    Err,
    INVALID_CAST,
    MISSING_COLUMN,
    TYPE_ERROR,
    binop,
    col,
    error_rows,
    error_rows_per_chunk,
    evaluate_chunks,
    evaluate_columnar,
    evaluate_scalar,
    if_,
    lit,
    to_int,
)
from columnar_expr import columnar as columnar_module
from columnar_expr import semantics

ROWS = [
    {"a": "1", "b": "2", "c": "3"},
    {"a": "x", "b": "4", "c": None},
    {"a": None, "b": "0", "c": "7"},
    {"a": "-5", "b": "6", "c": "oops"},
]


def chunk_from_rows(rows, columns, order=None):
    """Build a column-major chunk from row maps, optionally reordering."""

    names = list(order) if order is not None else list(columns)
    return {name: [row.get(name) for row in rows] for name in names}


def assert_same(test, expr, rows, chunks, num_rows=None):
    expected = evaluate_scalar(expr, rows)
    actual = evaluate_columnar(expr, chunks, num_rows)
    test.assertEqual(expected, actual)


class BranchMaskingTests(unittest.TestCase):
    def test_invalid_cast_only_in_untaken_branch(self):
        # a > 0 selects the then branch; row 0's else branch is an invalid
        # cast, row 1's then branch is an invalid cast.  Neither may fire.
        expr = if_(binop(">", to_int(col("a")), lit(0)), to_int(col("b")), to_int(col("c")))
        rows = [
            {"a": "1", "b": "2", "c": "bad"},
            {"a": "-1", "b": "bad", "c": "3"},
        ]
        expected = evaluate_scalar(expr, rows)
        self.assertEqual(expected, [2, 3])
        actual = evaluate_columnar(
            expr,
            [{"a": ["1", "-1"], "b": ["2", "bad"], "c": ["bad", "3"]}],
        )
        self.assertEqual(actual, expected)

    def test_untaken_branch_cast_is_never_invoked(self):
        # Instrument the per-cell cast: the scalar reference visits both
        # branches lazily, the columnar engine must visit only the selected
        # rows of each branch.
        expr = if_(col("pick"), to_int(col("bad_then")), to_int(col("bad_else")))
        chunk = {
            "pick": [0, 1, 0, 1],
            "bad_then": ["oops", "3", "oops", "6"],
            "bad_else": ["5", "oops", "4", "oops"],
        }
        visited = []
        real_cast = semantics.cast_int_cell

        def spy(cell):
            visited.append(cell)
            return real_cast(cell)

        with mock.patch.object(columnar_module.semantics, "cast_int_cell", spy):
            result = columnar_module.evaluate_chunk(expr, chunk)

        self.assertEqual(result, [5, 3, 4, 6])
        # Exactly the four selected cells were cast; no illegal cell was
        # even looked at.
        self.assertEqual(sorted(visited), sorted(["5", "3", "4", "6"]))

    def test_missing_column_in_untaken_branch_is_safe(self):
        expr = if_(lit(1), lit(5), col("absent"))
        self.assertEqual(evaluate_scalar(expr, [{}]), [5])
        # The chunk has no columns at all; its row count is out-of-band.
        self.assertEqual(evaluate_columnar(expr, [{}], [1]), [5])

        expr = if_(lit(0), col("absent"), lit(6))
        self.assertEqual(evaluate_scalar(expr, [{}]), [6])
        self.assertEqual(evaluate_columnar(expr, [{}], [1]), [6])

    def test_nested_branches_mask_independently(self):
        # inner condition is only evaluated for rows that took the outer
        # then-branch; rows 2/3 must not let the inner bad cast or missing
        # column leak out.
        inner = if_(binop("==", to_int(col("b")), lit(9)), to_int(col("a")), lit(0))
        expr = if_(col("pick"), inner, lit(-1))
        rows = [
            {"pick": 1, "a": "8", "b": "9"},
            {"pick": 1, "a": "9", "b": "bad"},
            {"pick": 0, "a": "9oops", "b": "bad"},
            {"pick": 0, "a": "8", "b": "9"},
        ]
        chunk = {
            "pick": [row["pick"] for row in rows],
            "a": [row["a"] for row in rows],
            "b": [row["b"] for row in rows],
            # "missing" deliberately absent
        }
        expected = evaluate_scalar(expr, rows)
        self.assertEqual(
            expected,
            [8, Err(INVALID_CAST, "cannot convert 'bad' to integer"), -1, -1],
        )
        self.assertEqual(evaluate_columnar(expr, [chunk]), expected)

    def test_null_condition_selects_neither_branch(self):
        expr = if_(
            col("flag"),
            binop("/", lit(1), lit(0)),
            binop("/", lit(1), lit(0)),
        )
        rows = [{"flag": None}, {"flag": 0}, {"flag": 1}]
        expected = evaluate_scalar(expr, rows)
        self.assertEqual(expected, [None, Err(DIVISION_BY_ZERO, "division by zero"), Err(DIVISION_BY_ZERO, "division by zero")])
        chunk = {"flag": [None, 0, 1]}
        self.assertEqual(evaluate_columnar(expr, [chunk]), expected)

    def test_condition_error_is_row_local(self):
        expr = if_(to_int(col("cond")), lit(1), lit(2))
        rows = [{"cond": "1"}, {"cond": "nope"}, {"cond": None}, {"cond": "0"}]
        expected = evaluate_scalar(expr, rows)
        self.assertEqual(
            expected,
            [1, Err(INVALID_CAST, "cannot convert 'nope' to integer"), None, 2],
        )
        chunk = {"cond": ["1", "nope", None, "0"]}
        self.assertEqual(evaluate_columnar(expr, [chunk]), expected)

    def test_bad_rows_do_not_poison_the_batch(self):
        expr = binop("+", to_int(col("a")), to_int(col("b")))
        rows = [
            {"a": "1", "b": "2"},
            {"a": "bad", "b": "3"},
            {"a": "4", "b": "nope"},
            {"a": "5", "b": "6"},
        ]
        chunk = dict(chunk_from_rows(rows, ["a", "b"]))
        result = evaluate_columnar(expr, [chunk])
        self.assertEqual(result[0], 3)
        self.assertEqual(result[3], 11)
        self.assertIsInstance(result[1], Err)
        self.assertIsInstance(result[2], Err)
        self.assertEqual(result, evaluate_scalar(expr, rows))


class ErrorLocationTests(unittest.TestCase):
    def test_error_row_indices_are_batch_global(self):
        expr = binop("+", to_int(col("a")), to_int(col("b")))
        rows = [
            {"a": "1", "b": "2"},  # 0 ok
            {"a": "x", "b": "3"},  # 1 invalid cast
            {"a": "4", "b": "y"},  # 2 invalid cast
            {"a": "5", "b": "6"},  # 3 ok
            {"a": "7", "b": "0"},  # 4 ok
            {"a": "q", "b": "1"},  # 5 invalid cast
        ]
        chunks = [
            chunk_from_rows(rows[0:2], ["a", "b"]),
            chunk_from_rows(rows[2:4], ["b", "a"]),
            chunk_from_rows(rows[4:6], ["a", "b", "c"]),
        ]
        per_chunk = evaluate_chunks(expr, chunks)
        reports = error_rows_per_chunk(per_chunk)
        self.assertEqual(
            reports,
            [[(1, Err(INVALID_CAST, "cannot convert 'x' to integer"))],
             [(2, Err(INVALID_CAST, "cannot convert 'y' to integer"))],
             [(5, Err(INVALID_CAST, "cannot convert 'q' to integer"))]],
        )
        # Scalar oracle yields the same global positions.
        scalar_errors = error_rows(evaluate_scalar(expr, rows))
        self.assertEqual(scalar_errors, [r for rs in reports for r in rs])

    def test_error_locations_under_branch_masking(self):
        expr = if_(col("pick"), to_int(col("then_col")), to_int(col("else_col")))
        rows = [
            {"pick": 1, "then_col": "10", "else_col": "bad"},
            {"pick": 0, "then_col": "bad", "else_col": "20"},
            {"pick": 1, "then_col": "bad", "else_col": "bad"},  # error, masked else
            {"pick": None, "then_col": "bad", "else_col": "bad"},  # null
            {"pick": "x", "then_col": "1", "else_col": "1"},  # condition error
        ]
        chunks = [
            chunk_from_rows(rows[:2], ["pick", "then_col", "else_col"]),
            chunk_from_rows(rows[2:], ["else_col", "pick", "then_col"]),
        ]
        per_chunk = evaluate_chunks(expr, chunks)
        reports = error_rows_per_chunk(per_chunk)
        self.assertEqual(
            reports,
            [[], [(2, Err(INVALID_CAST, "cannot convert 'bad' to integer")),
                  (4, Err(TYPE_ERROR, "condition must be integer, got string"))]],
        )
        self.assertIsNone(per_chunk[1][1])  # null condition row
        self.assertEqual(per_chunk[0], [10, 20])

    def test_first_error_helper(self):
        expr = to_int(col("a"))
        rows = [{"a": "1"}, {"a": "no"}, {"a": "bad"}]
        chunk = chunk_from_rows(rows, ["a"])
        result = evaluate_chunks(expr, [chunk])[0]
        self.assertEqual(error_rows(result), [
            (1, Err(INVALID_CAST, "cannot convert 'no' to integer")),
            (2, Err(INVALID_CAST, "cannot convert 'bad' to integer")),
        ])
        from columnar_expr import first_error

        self.assertEqual(
            first_error(result),
            (1, Err(INVALID_CAST, "cannot convert 'no' to integer")),
        )
        self.assertIsNone(first_error([1, 2, 3]))


class BatchContractTests(unittest.TestCase):
    def test_mismatched_column_lengths_are_structural_errors(self):
        with self.assertRaises(ValueError):
            evaluate_columnar(binop("+", col("a"), col("b")), [{"a": [1, 2], "b": [3]}])

    def test_wrong_num_rows_for_chunk_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_columnar(binop("+", lit(1), lit(2)), [{"a": [1, 2]}], [3])

    def test_num_rows_count_must_match_chunks(self):
        with self.assertRaises(ValueError):
            evaluate_columnar(lit(0), [{}], [1, 2])


class LayoutInvarianceTests(unittest.TestCase):
    def test_column_order_and_extra_columns_do_not_change_results(self):
        expr = binop("+", to_int(col("a")), to_int(col("b")))
        rows = [
            {"a": "1", "b": "2", "c": "z"},
            {"a": "err", "b": "3", "c": "z"},
            {"a": "4", "b": "bad", "c": "z"},
            {"a": "5", "b": "6", "c": "z"},
        ]
        baseline = evaluate_scalar(expr, rows)
        layouts = [
            ([chunk_from_rows(rows, ["a", "b"])], None),
            ([chunk_from_rows(rows, ["b", "a"])], None),
            ([chunk_from_rows(rows, ["c", "b", "a"])], None),
            (
                [
                    chunk_from_rows(rows[:1], ["a", "b"]),
                    chunk_from_rows(rows[1:3], ["b", "c", "a"]),
                    chunk_from_rows(rows[3:], ["c", "a", "b"]),
                ],
                None,
            ),
            (
                [
                    chunk_from_rows(rows[:2], ["a", "b"]),
                    {},
                    chunk_from_rows(rows[2:], ["b", "a"]),
                ],
                [2, 0, 2],
            ),
        ]
        for chunks, num_rows in layouts:
            with self.subTest(chunks=chunks):
                self.assertEqual(
                    evaluate_columnar(expr, chunks, num_rows), baseline
                )

    def test_reordered_rows_within_chunks(self):
        expr = if_(binop(">", to_int(col("a")), lit(0)), to_int(col("b")), to_int(col("c")))
        rows = [
            {"a": "1", "b": "2", "c": "bad"},
            {"a": "-1", "b": "bad", "c": "3"},
            {"a": "0", "b": "bad", "c": "bad"},
            {"a": "2", "b": "9", "c": "bad"},
        ]
        baseline = evaluate_scalar(expr, rows)
        # Reverse row order inside one chunk, then compare against the
        # reversed baseline.
        reversed_chunk = chunk_from_rows(list(reversed(rows)), ["c", "b", "a"])
        self.assertEqual(
            evaluate_columnar(expr, [reversed_chunk]),
            list(reversed(baseline)),
        )

    def test_random_layouts_match_scalar(self):
        rng = random.Random(20261128)
        values = ["0", "1", "-2", " 3 ", "x", "1.5", "", None, 4, -7]
        expr = if_(
            binop(">", to_int(col("a")), lit(0)),
            binop("*", to_int(col("b")), lit(2)),
            binop("/", to_int(col("c")), lit(2)),
        )
        for trial in range(200):
            n = rng.randrange(0, 12)
            rows = [
                {
                    "a": rng.choice(values),
                    "b": rng.choice(values),
                    "c": rng.choice(values),
                    "extra": rng.choice(values),
                }
                for _ in range(n)
            ]
            baseline = evaluate_scalar(expr, rows)
            # Split into random chunk boundaries, each chunk with a random
            # column set/order (always including the columns the expression
            # may read so missing-column results are not in play here).
            cuts = sorted(rng.sample(range(n + 1), rng.randrange(0, min(n, 4) + 1)))
            bounds = [0, *cuts, n]
            chunks = []
            for lo, hi in zip(bounds, bounds[1:]):
                names = ["a", "b", "c", "extra"]
                rng.shuffle(names)
                chunks.append(chunk_from_rows(rows[lo:hi], names[: rng.randrange(1, 5)])
                              if hi > lo else chunk_from_rows([], names))
                # make sure needed columns exist even when subset was small
                for required in ("a", "b", "c"):
                    chunks[-1].setdefault(required, [row[required] for row in rows[lo:hi]])
            self.assertEqual(evaluate_columnar(expr, chunks), baseline, msg=f"trial {trial}")


class ErrorPrecedenceTests(unittest.TestCase):
    def test_left_error_wins_over_right_error(self):
        expr = binop("+", to_int(col("left")), to_int(col("right")))
        rows = [{"left": "bad", "right": "worse"}]
        expected = [Err(INVALID_CAST, "cannot convert 'bad' to integer")]
        self.assertEqual(evaluate_scalar(expr, rows), expected)
        self.assertEqual(
            evaluate_columnar(expr, [{"left": ["bad"], "right": ["worse"]}]),
            expected,
        )

    def test_missing_column_is_row_local_and_matches_scalar(self):
        expr = binop("+", col("present"), col("missing"))
        chunk = {"present": [1, 2]}
        expected = evaluate_scalar(
            expr, [{"present": 1}, {"present": 2}]
        )
        self.assertEqual(
            expected,
            [Err(MISSING_COLUMN, "no column named 'missing'")] * 2,
        )
        self.assertEqual(evaluate_columnar(expr, [chunk]), expected)

    def test_type_errors_and_division_by_zero(self):
        expr = binop("/", to_int(col("a")), to_int(col("b")))
        rows = [
            {"a": "6", "b": "2"},
            {"a": "-7", "b": "2"},
            {"a": "1", "b": "0"},
            {"a": "1", "b": "bad"},
        ]
        expected = evaluate_scalar(expr, rows)
        self.assertEqual(
            expected,
            [3, -3, Err(DIVISION_BY_ZERO, "division by zero"),
             Err(INVALID_CAST, "cannot convert 'bad' to integer")],
        )
        self.assertEqual(
            evaluate_columnar(
                expr, [{"a": ["6", "-7", "1", "1"], "b": ["2", "2", "0", "bad"]}]
            ),
            expected,
        )

    def test_generated_expressions_match_scalar(self):
        rng = random.Random(424242)

        def gen(depth):
            if depth == 0:
                if rng.random() < 0.25:
                    return lit(rng.choice([0, 1, -3, None, "9", "bad"]))
                return col(rng.choice("abc"))
            kind = rng.randrange(5)
            if kind == 0:
                return to_int(gen(depth - 1))
            if kind == 1:
                return binop(rng.choice(["+", "-", "*", "/"]), gen(depth - 1), gen(depth - 1))
            if kind == 2:
                return binop(rng.choice(["==", "!=", "<", "<=", ">", ">="]), gen(depth - 1), gen(depth - 1))
            if kind == 3:
                return if_(gen(depth - 1), gen(depth - 1), gen(depth - 1))
            return rng.choice([lit(0), lit(1)])

        cells = ["0", "1", "-7", " 12 ", "bad", "", None, 3, -1]
        for trial in range(400):
            rows = [{c: rng.choice(cells) for c in "abc"} for _ in range(rng.randrange(0, 10))]
            expr = gen(3)
            baseline = evaluate_scalar(expr, rows)
            chunk = chunk_from_rows(rows, ["c", "a", "b"])
            self.assertEqual(
                evaluate_columnar(expr, [chunk]), baseline, msg=f"trial {trial}: {expr}"
            )


if __name__ == "__main__":
    unittest.main()
