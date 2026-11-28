"""Complementary-suppression policies.

Margin-first policy (internally `mmcs`): keep every row and column margin if any cell pattern
can do so, and among those patterns minimize the number of extra hidden cells.
A second solve, with that count fixed, minimizes the sum of row-major indexes
of extra hidden cells. That second objective does not trade away the count.
If no all-margin pattern exists, minimize withheld margins, then extra cells,
then the index sum.

Stopping rule for every policy: every primary-suppressed cell is not an
integer-unique solution of the released cells and released margins.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from smallgroup.protection.reconstruct import pattern_protects


def _solve(c, integrality, lb, ub, rows):
    A = csr_matrix(np.vstack(rows)) if rows else None
    constraints = None
    if A is not None:
        b = np.zeros(A.shape[0])
        # rows are stored as (coef, lo, hi) — handled by caller via encoded triples
        raise RuntimeError("internal")
    return None


def _milp(c, integrality, lb, ub, triples, time_limit=120):
    kwargs = dict(
        integrality=np.asarray(integrality),
        bounds=Bounds(np.asarray(lb, dtype=float), np.asarray(ub, dtype=float)),
        options={"disp": False, "time_limit": time_limit},
    )
    if triples:
        A = csr_matrix(np.vstack([t[0] for t in triples]))
        lo = np.asarray([t[1] for t in triples], dtype=float)
        hi = np.asarray([t[2] for t in triples], dtype=float)
        kwargs["constraints"] = LinearConstraint(A, lo, hi)
    res = milp(np.asarray(c, dtype=float), **kwargs)
    return res


def minimum_additional_cells(values: np.ndarray, primary: np.ndarray):
    """Exact margined minimum complementary suppression.

    Returns suppressed mask, row_released, col_released, status dict.
    """
    values = np.asarray(values, dtype=int)
    primary = np.asarray(primary, dtype=bool)
    rows, cols = values.shape
    n = rows * cols
    if not primary.any():
        return primary.copy(), np.ones(rows, dtype=bool), np.ones(cols, dtype=bool), {"status": "no_primary", "optimal": True}

    def pack(withhold: bool, extra_eq: int | None, index_obj: bool):
        # z[0:n] binary, then for each primary cell a deviation block of n integers and 1 direction bit.
        prim_pos = [(i, j) for i in range(rows) for j in range(cols) if primary[i, j]]
        pcount = len(prim_pos)
        # optional margin flags if withhold: r[rows], c[cols], 1 = released
        n_margin = (rows + cols) if withhold else 0
        n_z = n
        # layout: z | r | c | for each primary: d[n] | u
        blocks = []
        cursor = 0
        z0 = cursor
        cursor += n_z
        r0 = cursor
        cursor += rows if withhold else 0
        c0 = cursor
        cursor += cols if withhold else 0
        dev = []
        for _ in prim_pos:
            d0 = cursor
            cursor += n
            u0 = cursor
            cursor += 1
            dev.append((d0, u0))
        N = cursor
        M = int(values.sum()) + 1
        c = np.zeros(N)
        integrality = np.ones(N)
        lb = np.zeros(N)
        ub = np.ones(N)
        triples = []
        # primary cells fixed suppressed
        for i, j in prim_pos:
            k = i * cols + j
            lb[z0 + k] = 1
            ub[z0 + k] = 1
        if withhold:
            lb[r0:r0 + rows] = 0
            ub[r0:r0 + rows] = 1
            lb[c0:c0 + cols] = 0
            ub[c0:c0 + cols] = 1
            # objective filled by caller via c
        for (i, j), (d0, u0) in zip(prim_pos, dev):
            ub[d0:d0 + n] = M
            lb[d0:d0 + n] = -M
            # link d to z: -M z <= d <= M z
            for t in range(n):
                # d - M z <= 0
                coef = np.zeros(N)
                coef[d0 + t] = 1
                coef[z0 + t] = -M
                triples.append((coef, -np.inf, 0))
                # -d - M z <= 0
                coef = np.zeros(N)
                coef[d0 + t] = -1
                coef[z0 + t] = -M
                triples.append((coef, -np.inf, 0))
                # value + d >= 0
                rr, cc = divmod(t, cols)
                coef = np.zeros(N)
                coef[d0 + t] = 1
                triples.append((coef, -float(values[rr, cc]), np.inf))
            # direction: u=1 => d_s >= 1; u=0 => d_s <= -1
            sk = i * cols + j
            coef = np.zeros(N)
            coef[d0 + sk] = 1
            coef[u0] = -M
            triples.append((coef, 1 - M, np.inf))  # d - M u >= 1 - M
            coef = np.zeros(N)
            coef[d0 + sk] = 1
            coef[u0] = M
            triples.append((coef, -np.inf, -1 + M))  # d + M u <= -1 + M
            # margins
            for r in range(rows):
                coef = np.zeros(N)
                for cc in range(cols):
                    coef[d0 + r * cols + cc] = 1
                if withhold:
                    # |row sum| <= M_row * (1-r): implemented as two inequalities
                    # sum - M(1-r) <= 0 => sum + M r <= M
                    coef2 = coef.copy()
                    coef2[r0 + r] = M
                    triples.append((coef2, -np.inf, M))
                    coef3 = coef.copy()
                    coef3[r0 + r] = -M
                    triples.append((coef3, -M, np.inf))  # -sum wait, let me redo below
                else:
                    triples.append((coef, 0, 0))
            for cc in range(cols):
                coef = np.zeros(N)
                for r in range(rows):
                    coef[d0 + r * cols + cc] = 1
                if withhold:
                    coef2 = coef.copy()
                    coef2[c0 + cc] = M
                    triples.append((coef2, -np.inf, M))
                    coef3 = np.zeros(N)
                    for r in range(rows):
                        coef3[d0 + r * cols + cc] = -1
                    coef3[c0 + cc] = M
                    triples.append((coef3, -np.inf, M))
                else:
                    triples.append((coef, 0, 0))
        if extra_eq is not None:
            coef = np.zeros(N)
            for t in range(n):
                if not primary.flat[t]:
                    coef[z0 + t] = 1
            triples.append((coef, extra_eq, extra_eq))
        if index_obj:
            for t in range(n):
                if not primary.flat[t]:
                    c[z0 + t] = t + 1
        else:
            for t in range(n):
                if not primary.flat[t]:
                    c[z0 + t] = 1
            if withhold:
                c[r0:r0 + rows] = -1  # filled later; placeholder
        return c, integrality, lb, ub, triples, z0, r0, c0, N

    # The withhold branch above has a bad inequality. Canonical path keeps margins.
    # Implement the all-margins model directly and clearly.
    return _mmcs_margins_fixed(values, primary)


def _mmcs_margins_fixed(values, primary, allow_withhold=True):
    values = np.asarray(values, dtype=int)
    primary = np.asarray(primary, dtype=bool)
    rows, cols = values.shape
    if not primary.any():
        return (
            primary.copy(),
            np.ones(rows, dtype=bool),
            np.ones(cols, dtype=bool),
            {"optimal": True, "extra": 0, "margins_withheld": 0, "primary": primary, "status": "no_primary"},
        )
    row_rel = np.ones(rows, dtype=bool)
    col_rel = np.ones(cols, dtype=bool)
    if pattern_protects(values, primary, row_rel, col_rel, primary):
        return (
            primary.copy(),
            row_rel,
            col_rel,
            {"optimal": True, "extra": 0, "margins_withheld": 0, "primary": primary, "suppressed": primary.copy(), "row_released": row_rel, "col_released": col_rel, "status": "primary_sufficient"},
        )
    res = _design(values, primary, withhold=False, extra_count=None, objective="count")
    if res["success"]:
        count = res["extra"]
        tied = _design(values, primary, withhold=False, extra_count=count, objective="index")
        if not tied["success"]:
            raise RuntimeError("tie-break failed after a feasible count")
        tied["optimal"] = True
        tied["margins_withheld"] = 0
        _assert_protects(values, tied)
        return tied["suppressed"], tied["row_released"], tied["col_released"], tied
    if not allow_withhold:
        raise RuntimeError("no all-margin protection pattern")
    # Stage B: minimize withheld margins, then extra cells, then index.
    margin = _design(values, primary, withhold=True, extra_count=None, objective="margins")
    if not margin["success"]:
        raise RuntimeError("no protection pattern even with withheld margins")
    mcount = margin["margins_withheld"]
    cell = _design(values, primary, withhold=True, extra_count=None, objective="count", margin_eq=mcount)
    if not cell["success"]:
        raise RuntimeError("margin-count stage failed")
    tied = _design(
        values, primary, withhold=True, extra_count=cell["extra"], objective="index", margin_eq=mcount
    )
    if not tied["success"]:
        raise RuntimeError("withhold tie-break failed")
    tied["optimal"] = True
    _assert_protects(values, tied)
    return tied["suppressed"], tied["row_released"], tied["col_released"], tied


def min_extra_at_margin_count(values, primary, margin_eq: int):
    """Minimum extra cells among releases that withhold exactly margin_eq margins."""
    return _design(values, primary, withhold=True, extra_count=None, objective="count", margin_eq=margin_eq)


def cell_first(values: np.ndarray, primary: np.ndarray):
    """Exact opposite lex order: fewest extra cells, then fewest withheld margins, then index."""
    values = np.asarray(values, dtype=int)
    primary = np.asarray(primary, dtype=bool)
    rows, cols = values.shape
    row_rel = np.ones(rows, dtype=bool)
    col_rel = np.ones(cols, dtype=bool)
    if not primary.any() or pattern_protects(values, primary, row_rel, col_rel, primary):
        return (
            primary.copy(),
            row_rel,
            col_rel,
            {"optimal": True, "extra": 0, "margins_withheld": 0, "primary": primary, "status": "primary_sufficient"},
        )
    res = _design(values, primary, withhold=True, extra_count=None, objective="count")
    if not res["success"]:
        raise RuntimeError("cell-first count stage failed")
    extra = res["extra"]
    marg = _design(values, primary, withhold=True, extra_count=extra, objective="margins")
    if not marg["success"]:
        raise RuntimeError("cell-first margin stage failed")
    mcount = marg["margins_withheld"]
    tied = _design(values, primary, withhold=True, extra_count=extra, objective="index", margin_eq=mcount)
    if not tied["success"]:
        raise RuntimeError("cell-first tie-break failed")
    tied["optimal"] = True
    _assert_protects(values, tied)
    return tied["suppressed"], tied["row_released"], tied["col_released"], tied


def _assert_protects(values, result):
    if not pattern_protects(values, result["suppressed"], result["row_released"], result["col_released"], result["primary"]):
        raise RuntimeError("canonical pattern failed independent reconstruction check")


def face_feasible(values, primary, extra_count, margin_eq, extra_triples=None):
    """Feasibility on the optimal face: extra-cell count and withheld-margin count fixed.

    ``extra_triples`` are additional (coef_on_full_vector, lo, hi) rows. Coefficients
    are indexed like the design vector: suppressed cells, then released-margin flags.
    """
    res = _design(
        values,
        primary,
        withhold=True,
        extra_count=extra_count,
        objective="feasible",
        margin_eq=margin_eq,
        extra_triples=extra_triples,
    )
    return res


def _design(values, primary, withhold, extra_count, objective, margin_eq=None, extra_triples=None, cost_on_z=None):
    values = np.asarray(values, dtype=int)
    primary = np.asarray(primary, dtype=bool)
    rows, cols = values.shape
    n = rows * cols
    prim_pos = [t for t in range(n) if primary.flat[t]]
    M = int(values.sum()) + 1
    n_r = rows if withhold else 0
    n_c = cols if withhold else 0
    # z[n], r[n_r], c[n_c], then per primary: d[n], u[1]
    base = n + n_r + n_c
    p = len(prim_pos)
    N = base + p * (n + 1)
    c = np.zeros(N)
    lb = np.zeros(N)
    ub = np.ones(N)
    integrality = np.ones(N)
    triples = []
    for t in prim_pos:
        lb[t] = 1
        ub[t] = 1
    if objective == "count":
        for t in range(n):
            if t not in set(prim_pos):
                c[t] = 1.0
    elif objective == "index":
        for t in range(n):
            if t not in set(prim_pos):
                c[t] = float(t + 1)
    elif objective == "feasible":
        pass
    elif objective == "cost":
        c[:n] = np.asarray(cost_on_z, dtype=float).reshape(-1)
    elif objective == "margins":
        if not withhold:
            raise RuntimeError("margins objective requires withhold")
        c[n:n + n_r + n_c] = -1.0  # minimize withheld = maximize released, encoded below
        # We store r=1 as released. Withheld count = (n_r+n_c) - sum r.
        # Minimize withheld <=> maximize sum r <=> minimize -sum r.
        c[:] = 0
        c[n:n + n_r + n_c] = -1.0
    else:
        raise KeyError(objective)
    for s_i, s in enumerate(prim_pos):
        d0 = base + s_i * (n + 1)
        u0 = d0 + n
        lb[d0:d0 + n] = -M
        ub[d0:d0 + n] = M
        ub[u0] = 1
        for t in range(n):
            coef = np.zeros(N)
            coef[d0 + t] = 1
            coef[t] = -M
            triples.append((coef, -np.inf, 0))
            coef = np.zeros(N)
            coef[d0 + t] = -1
            coef[t] = -M
            triples.append((coef, -np.inf, 0))
            coef = np.zeros(N)
            coef[d0 + t] = 1
            rr, cc = divmod(t, cols)
            triples.append((coef, -float(values[rr, cc]), np.inf))
        coef = np.zeros(N)
        coef[d0 + s] = 1
        coef[u0] = -M
        triples.append((coef, 1 - M, np.inf))
        coef = np.zeros(N)
        coef[d0 + s] = 1
        coef[u0] = -M
        triples.append((coef, -np.inf, -1))
        for r in range(rows):
            coef = np.zeros(N)
            for cc in range(cols):
                coef[d0 + r * cols + cc] = 1
            if withhold:
                coef[n + r] = M
                triples.append((coef, -np.inf, M))
                coef = np.zeros(N)
                for cc in range(cols):
                    coef[d0 + r * cols + cc] = -1
                coef[n + r] = M
                triples.append((coef, -np.inf, M))
            else:
                triples.append((coef, 0, 0))
        for cc in range(cols):
            coef = np.zeros(N)
            for r in range(rows):
                coef[d0 + r * cols + cc] = 1
            if withhold:
                coef[n + n_r + cc] = M
                triples.append((coef, -np.inf, M))
                coef = np.zeros(N)
                for r in range(rows):
                    coef[d0 + r * cols + cc] = -1
                coef[n + n_r + cc] = M
                triples.append((coef, -np.inf, M))
            else:
                triples.append((coef, 0, 0))
    if extra_count is not None:
        coef = np.zeros(N)
        for t in range(n):
            if t not in set(prim_pos):
                coef[t] = 1
        triples.append((coef, extra_count, extra_count))
    if margin_eq is not None:
        # withheld = n_r + n_c - sum(flags)
        coef = np.zeros(N)
        coef[n:n + n_r + n_c] = -1
        # -sum(flags) = margin_eq - (n_r+n_c) => sum(flags) = total_margins - margin_eq
        target = (n_r + n_c) - margin_eq
        coef = np.zeros(N)
        coef[n:n + n_r + n_c] = 1
        triples.append((coef, target, target))
    if extra_triples:
        triples.extend(extra_triples)
    res = _milp(c, integrality, lb, ub, triples)
    out = {"success": bool(res.success), "primary": primary}
    if not res.success:
        out["message"] = str(res.message)
        return out
    z = np.array([int(round(v)) for v in res.x[:n]]).reshape(rows, cols).astype(bool)
    if withhold:
        rrel = np.array([int(round(v)) for v in res.x[n:n + rows]]).astype(bool)
        crel = np.array([int(round(v)) for v in res.x[n + rows:n + rows + cols]]).astype(bool)
    else:
        rrel = np.ones(rows, dtype=bool)
        crel = np.ones(cols, dtype=bool)
    extra = int((z & ~primary).sum())
    withheld = int((~rrel).sum() + (~crel).sum())
    out.update(
        {
            "suppressed": z,
            "row_released": rrel,
            "col_released": crel,
            "extra": extra,
            "margins_withheld": withheld,
            "primary": primary,
        }
    )
    return out


def greedy_policy(values, primary, priority: str, seed: int | None = None):
    """Deterministic or seeded greedy policy. Stops when primary cells are protected."""
    values = np.asarray(values, dtype=int)
    primary = np.asarray(primary, dtype=bool)
    suppressed = primary.copy()
    rows, cols = values.shape
    row_rel = np.ones(rows, dtype=bool)
    col_rel = np.ones(cols, dtype=bool)
    rng = np.random.default_rng(seed)
    from smallgroup.protection.reconstruct import integer_bounds

    guard = 0
    while True:
        guard += 1
        if guard > rows * cols + rows + cols + 5:
            raise RuntimeError("greedy did not terminate")
        unique = []
        for i, j in zip(*np.where(primary & suppressed)):
            lo, hi = integer_bounds(values, suppressed, row_rel, col_rel, (int(i), int(j)))
            if lo == hi:
                unique.append((int(i), int(j)))
        if not unique:
            break
        released = [(r, c) for r in range(rows) for c in range(cols) if not suppressed[r, c]]
        candidates = []
        for i, j in unique:
            for r, c in released:
                if r == i or c == j:
                    candidates.append((r, c))
        # dedupe
        candidates = list(dict.fromkeys(candidates))
        if candidates:
            if priority == "smallest":
                candidates.sort(key=lambda rc: (values[rc] <= 0, values[rc], rc[0], rc[1]))
                pick = candidates[0]
            elif priority == "largest":
                candidates.sort(key=lambda rc: (values[rc] <= 0, -values[rc], rc[0], rc[1]))
                pick = candidates[0]
            elif priority == "index":
                candidates.sort(key=lambda rc: (rc[0], rc[1]))
                pick = candidates[0]
            elif priority == "random":
                pick = candidates[int(rng.integers(0, len(candidates)))]
            else:
                raise KeyError(priority)
            suppressed[pick] = True
            continue
        # No released neighbour. Withhold the first unique cell's margins.
        i, j = unique[0]
        if row_rel[i]:
            row_rel[i] = False
        elif col_rel[j]:
            col_rel[j] = False
        else:
            raise RuntimeError("no move left and a primary cell is still unique")
    return suppressed, row_rel, col_rel
