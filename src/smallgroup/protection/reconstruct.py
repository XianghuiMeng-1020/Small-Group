"""Integer reconstruction check for a two-way count table.

A hidden cell is uniquely reconstructable when every non-negative integer
filling of the hidden cells that matches the released cells and the released
margins assigns that cell the same value.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix


def _margin_system(values: np.ndarray, suppressed: np.ndarray, row_released: np.ndarray, col_released: np.ndarray):
    values = np.asarray(values, dtype=int)
    suppressed = np.asarray(suppressed, dtype=bool)
    rows, cols = values.shape
    positions = [(i, j) for i in range(rows) for j in range(cols) if suppressed[i, j]]
    index = {pos: k for k, pos in enumerate(positions)}
    equations = []
    rhs = []
    for i in range(rows):
        if not row_released[i]:
            continue
        coef = np.zeros(len(positions))
        for j in range(cols):
            if (i, j) in index:
                coef[index[(i, j)]] = 1.0
        released_sum = int(values[i, ~suppressed[i]].sum()) if (~suppressed[i]).any() else 0
        equations.append(coef)
        rhs.append(float(int(values[i].sum()) - released_sum))
    for j in range(cols):
        if not col_released[j]:
            continue
        coef = np.zeros(len(positions))
        for i in range(rows):
            if (i, j) in index:
                coef[index[(i, j)]] = 1.0
        released_sum = int(values[~suppressed[:, j], j].sum()) if (~suppressed[:, j]).any() else 0
        equations.append(coef)
        rhs.append(float(int(values[:, j].sum()) - released_sum))
    return positions, equations, rhs


def integer_bounds(values, suppressed, row_released, col_released, cell: tuple[int, int]) -> tuple[int, int] | None:
    """Return (min, max) feasible integer values for a hidden cell, or None if the cell is released."""
    values = np.asarray(values, dtype=int)
    suppressed = np.asarray(suppressed, dtype=bool)
    i, j = cell
    if not suppressed[i, j]:
        return None
    positions, equations, rhs = _margin_system(values, suppressed, row_released, col_released)
    n = len(positions)
    target = positions.index((i, j))
    # No equations: every integer >= 0 is feasible, so the cell is not unique.
    if not equations:
        return 0, int(values.sum()) + 1
    c_min = np.zeros(n)
    c_max = np.zeros(n)
    c_min[target] = 1.0
    c_max[target] = -1.0
    # A released row or column total caps every cell in that line by the table sum.
    # A cell whose row and column totals are both withheld is not capped; if the
    # solver sits on this guard value, the cell is treated as not unique.
    cap = int(values.sum()) + 1
    touched_open = (not row_released[i]) and (not col_released[j])
    if touched_open:
        cap = int(values.sum()) + 1000
    bounds = Bounds(0, np.full(n, cap))
    integrality = np.ones(n)
    constraints = None
    if equations:
        A = csr_matrix(np.vstack(equations))
        b = np.asarray(rhs, dtype=float)
        constraints = LinearConstraint(A, b, b)
    opt = {"disp": False, "time_limit": 60}
    lo = milp(c_min, integrality=integrality, bounds=bounds, constraints=constraints, options=opt)
    hi = milp(c_max, integrality=integrality, bounds=bounds, constraints=constraints, options=opt)
    if not lo.success or not hi.success:
        raise RuntimeError(f"reconstruction MILP failed at {cell}: {lo.message}; {hi.message}")
    lo_v = int(round(lo.fun))
    hi_v = int(round(-hi.fun))
    if hi_v >= cap:
        hi_v = lo_v + 1
    return lo_v, hi_v


def unique_primary_cells(values, suppressed, row_released, col_released, primary) -> list[tuple[int, int]]:
    values = np.asarray(values, dtype=int)
    suppressed = np.asarray(suppressed, dtype=bool)
    primary = np.asarray(primary, dtype=bool)
    found = []
    for i, j in zip(*np.where(primary)):
        if not suppressed[i, j]:
            found.append((int(i), int(j)))
            continue
        lo, hi = integer_bounds(values, suppressed, row_released, col_released, (int(i), int(j)))
        if lo == hi:
            found.append((int(i), int(j)))
    return found


def pattern_protects(values, suppressed, row_released, col_released, primary) -> bool:
    return len(unique_primary_cells(values, suppressed, row_released, col_released, primary)) == 0
