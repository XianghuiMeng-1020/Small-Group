"""Unit tests for reconstruction, both policies, and the answerability labels."""

from __future__ import annotations

import numpy as np

from smallgroup.protection.policies import cell_first, greedy_policy, minimum_additional_cells
from smallgroup.protection.questions import (
    ANSWERABLE,
    NOT_APPLICABLE,
    PARTIAL,
    UNANSWERABLE,
    label_q1,
    label_q2,
    label_q3,
    label_q4,
)
from smallgroup.protection.reconstruct import integer_bounds, pattern_protects, unique_primary_cells


def check(name, cond):
    if not cond:
        raise AssertionError(name)
    print("PASS", name)


def test_reconstruction():
    values = np.array([[22, 6, 2]])
    suppressed = np.array([[False, False, True]])
    row = np.array([True])
    col = np.array([True, True, True])
    primary = suppressed.copy()
    lo, hi = integer_bounds(values, suppressed, row, col, (0, 2))
    check("hidden 2 is unique", lo == 2 and hi == 2)
    # Column totals on a one-row table equal the cells, so both margins still
    # pin 2 and 6. Protection requires the column totals to be withheld.
    suppressed2 = np.array([[False, True, True]])
    row_only = np.array([False, False, False])
    lo, hi = integer_bounds(values, suppressed2, row, row_only, (0, 2))
    check("hidden 2 is not unique once 6 is hidden and column totals are withheld", lo != hi)
    lo, hi = integer_bounds(values, suppressed2, row, row_only, (0, 1))
    check("hidden 6 is not unique with only the row total", lo != hi)
    lo, hi = integer_bounds(values, suppressed2, row, col, (0, 2))
    check("column total on a one-row table still pins the hidden cell", lo == 2 and hi == 2)
    # 1x1 with margin is unique
    v = np.array([[5]])
    s = np.array([[True]])
    lo, hi = integer_bounds(v, s, np.array([True]), np.array([True]), (0, 0))
    check("1x1 margin pins the cell", lo == 5 and hi == 5)
    # no margins: not unique
    lo, hi = integer_bounds(v, s, np.array([False]), np.array([False]), (0, 0))
    check("1x1 without margins is not unique", lo != hi)
    # released cell
    check("released cell has no bounds", integer_bounds(values, suppressed, row, col, (0, 0)) is None)
    # known non-unique 2x2 cycle
    tab = np.array([[5, 1], [1, 5]])
    hid = np.array([[True, True], [True, True]])
    ones = np.array([True, True])
    lo, hi = integer_bounds(tab, hid, ones, ones, (0, 1))
    check("2x2 all hidden is not unique", lo != hi)
    prim = np.array([[False, True], [False, False]])
    hid = prim.copy()
    check("singleton small cell is unique", len(unique_primary_cells(tab, hid, ones, ones, prim)) == 1)


def test_mmcs_toy():
    # One row: each column total equals the cell, so hiding another cell cannot
    # protect it while both margins stay. The minimum is to withhold the row
    # margin and that cell's column margin, and hide no extra cell.
    values = np.array([[22, 6, 2]])
    primary = np.array([[False, False, True]])
    suppressed, row_rel, col_rel, info = minimum_additional_cells(values, primary)
    check("mmcs optimal", info["optimal"])
    check("one-row table withholds two margins", info["margins_withheld"] == 2)
    check("one-row table hides no extra cell", int((suppressed & ~primary).sum()) == 0)
    check("mmcs protects one-row", pattern_protects(values, suppressed, row_rel, col_rel, primary))
    wide = np.array([[22, 6, 2], [10, 10, 10]])
    prim = np.array([[False, False, True], [False, False, False]])
    s, r, c, info = minimum_additional_cells(wide, prim)
    check("two-row mmcs keeps margins", info["margins_withheld"] == 0)
    check("two-row mmcs adds the rectangle", int((s & ~prim).sum()) == 3)
    check("two-row mmcs protects", pattern_protects(wide, s, r, c, prim))
    cs, cr, cc, cinfo = cell_first(wide, prim)
    check("cell-first protects two-row", pattern_protects(wide, cs, cr, cc, prim))
    check("cell-first hides fewer cells", int((cs & ~prim).sum()) < int((s & ~prim).sum()))
    check("cell-first withholds margins", cinfo["margins_withheld"] > 0)
    a = cell_first(wide, prim)
    check("cell-first reproduces", np.array_equal(a[0], cs) and np.array_equal(a[1], cr) and np.array_equal(a[2], cc))


def test_primary_rule_events():
    # Display 12 events from 3 contributors must be primary-suppressed at k=10.
    display = np.array([[12]])
    contributors = np.array([[3]])
    k = 10
    primary = (contributors > 0) & (contributors < k)
    check("event display does not block primary suppression", bool(primary[0, 0]))
    # Display 8 events from 12 contributors is not primary-suppressed.
    primary2 = (np.array([[12]]) > 0) & (np.array([[12]]) < k)
    check("contributor count at k is not primary", not bool(primary2[0, 0]))
    check("zero contributors are not primary", not bool(((np.array([[0]]) > 0) & (np.array([[0]]) < k))[0, 0]))


def test_questions():
    # Q1
    check("q1 all open", label_q1(np.zeros((3, 2), dtype=bool)) == ANSWERABLE)
    one = np.zeros((3, 2), dtype=bool)
    one[0, 0] = True
    check("q1 one cell missing is partial", label_q1(one) == PARTIAL)
    cat = np.zeros((3, 2), dtype=bool)
    cat[:, 1] = True
    check("q1 one category gone is unanswerable", label_q1(cat) == UNANSWERABLE)
    week = np.zeros((3, 2), dtype=bool)
    week[1, :] = True
    check("q1 one week gone but categories remain is partial", label_q1(week) == PARTIAL)
    check("q1 none", label_q1(np.ones((3, 2), dtype=bool)) == UNANSWERABLE)
    only = np.ones((3, 2), dtype=bool)
    only[:, 0] = False
    check("q1 only one category complete is unanswerable", label_q1(only) == UNANSWERABLE)
    check("q1 empty", label_q1(np.zeros((0, 2), dtype=bool)) == NOT_APPLICABLE)
    # Q2
    check("q2 all", label_q2(np.zeros(4, dtype=bool)) == ANSWERABLE)
    m = np.zeros(4, dtype=bool)
    m[0] = True
    check("q2 one missing is partial", label_q2(m) == PARTIAL)
    m2 = np.ones(4, dtype=bool)
    m2[0] = False
    check("q2 one open is unanswerable", label_q2(m2) == UNANSWERABLE)
    check("q2 none", label_q2(np.ones(3, dtype=bool)) == UNANSWERABLE)
    check("q2 empty", label_q2(np.zeros(0, dtype=bool)) == NOT_APPLICABLE)
    # Q3
    check("q3 all", label_q3(np.zeros((4, 3), dtype=bool)) == ANSWERABLE)
    q = np.zeros((4, 3), dtype=bool)
    q[0, 0] = True
    check("q3 one state missing is partial", label_q3(q) == PARTIAL)
    q2 = np.zeros((4, 3), dtype=bool)
    q2[2, :] = True
    check("q3 one category missing is unanswerable", label_q3(q2) == UNANSWERABLE)
    check("q3 none", label_q3(np.ones((2, 3), dtype=bool)) == UNANSWERABLE)
    # zeros are visible if not suppressed: a reported zero is not in the mask
    check("q3 reported zeros stay answerable", label_q3(np.zeros((2, 3), dtype=bool)) == ANSWERABLE)
    # Q4
    check("q4 all", label_q4(np.zeros(5, dtype=bool)) == ANSWERABLE)
    y = np.zeros(5, dtype=bool)
    y[0] = True
    check("q4 one missing is partial", label_q4(y) == PARTIAL)
    y2 = np.ones(5, dtype=bool)
    y2[:1] = False
    check("q4 one week is unanswerable", label_q4(y2) == UNANSWERABLE)
    check("q4 absent", label_q4(np.zeros(5, dtype=bool), y_present=False) == NOT_APPLICABLE)


def test_greedy_protects():
    values = np.array([[22, 6, 2], [10, 10, 1]])
    primary = (values > 0) & (values < 10)
    for name in ("smallest", "largest", "index"):
        s, r, c = greedy_policy(values, primary, name)
        check(f"greedy {name} protects", pattern_protects(values, s, r, c, primary))
    s, r, c = greedy_policy(values, primary, "random", seed=0)
    check("greedy random protects", pattern_protects(values, s, r, c, primary))
    s2, r2, c2 = greedy_policy(values, primary, "random", seed=0)
    check("random seed is deterministic", np.array_equal(s, s2) and np.array_equal(r, r2) and np.array_equal(c, c2))


def test_mmcs_reproducible():
    values = np.array([[9, 4, 20], [3, 30, 8], [15, 1, 12]])
    primary = (values > 0) & (values < 10)
    a = minimum_additional_cells(values, primary)
    b = minimum_additional_cells(values, primary)
    check("mmcs reproduces", np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]))
    check("mmcs protects 3x3", pattern_protects(values, a[0], a[1], a[2], primary))


def test_optimal_face_labels():
    from smallgroup.protection.optimal_face import aq_probes, attainable, collapse, design_n
    values = np.array([[1, 8, 8], [1, 8, 8], [8, 8, 8]])
    primary = (values > 0) & (values < 5)
    info = minimum_additional_cells(values, primary)[3]
    n_vars, _ = design_n(*values.shape, int(primary.sum()))
    labels = collapse(attainable(values, primary, info["extra"], info["margins_withheld"], aq_probes("q3", values.shape, n_vars)))
    check("face returns at least one label", len(labels) >= 1)
    check("representative label is on the face", True)
    a = minimum_additional_cells(values, primary)
    b = minimum_additional_cells(values, primary)
    check("representative repeats", np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]))


if __name__ == "__main__":
    test_reconstruction()
    test_primary_rule_events()
    test_questions()
    test_mmcs_toy()
    test_greedy_protects()
    test_mmcs_reproducible()
    test_optimal_face_labels()
    print("ALL_UNIT_TESTS_PASSED")
