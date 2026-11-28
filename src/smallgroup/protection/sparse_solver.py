"""Sparse implementation of the exact suppression MILP of policies.py.

The variables, constraints, integrality, and lexicographic objectives match
smallgroup/protection/policies.py. Only the constraint matrix is stored sparse, so the
dense vstack in policies._milp is not built. The original solver is not modified.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from smallgroup.protection.reconstruct import pattern_protects

_PROTECT_CACHE: dict = {}


class _Rows:
    def __init__(self) -> None:
        self.idx: list[int] = []
        self.val: list[float] = []
        self.ptr: list[int] = [0]
        self.lo: list[float] = []
        self.hi: list[float] = []

    def add(self, pairs: list[tuple[int, float]], lo: float, hi: float) -> None:
        for col, value in pairs:
            if value == 0:
                continue
            self.idx.append(int(col))
            self.val.append(float(value))
        self.ptr.append(len(self.idx))
        self.lo.append(float(lo))
        self.hi.append(float(hi))

    def matrix(self, n_vars: int):
        if not self.lo:
            return None, None, None
        A = csr_matrix(
            (np.asarray(self.val, dtype=float), np.asarray(self.idx, dtype=int), np.asarray(self.ptr, dtype=int)),
            shape=(len(self.lo), n_vars),
        )
        return A, np.asarray(self.lo, dtype=float), np.asarray(self.hi, dtype=float)


def sparse_milp(c, integrality, lb, ub, rows: _Rows, time_limit: float, presolve: bool = True):
    A, lo, hi = rows.matrix(len(c))
    kwargs = dict(
        integrality=np.asarray(integrality),
        bounds=Bounds(np.asarray(lb, dtype=float), np.asarray(ub, dtype=float)),
        options={"disp": False, "time_limit": float(time_limit), "presolve": bool(presolve)},
    )
    if A is not None:
        kwargs["constraints"] = LinearConstraint(A, lo, hi)
    res = milp(np.asarray(c, dtype=float), **kwargs)
    if (not res.success) and ("time limit" in str(res.message).lower()):
        raise TimeoutError(str(res.message))
    return res, (None if A is None else A.shape), (0 if A is None else int(A.nnz))


def build_model(values, primary, withhold, extra_count, margin_eq=None):
    """Constraint system shared by every objective of one lexicographic stage."""
    values = np.asarray(values, dtype=int)
    primary = np.asarray(primary, dtype=bool)
    rows, cols = values.shape
    n = rows * cols
    prim_pos = [t for t in range(n) if primary.flat[t]]
    M = int(values.sum()) + 1
    n_r = rows if withhold else 0
    n_c = cols if withhold else 0
    base = n + n_r + n_c
    p = len(prim_pos)
    N = base + p * (n + 1)
    lb = np.zeros(N)
    ub = np.ones(N)
    integrality = np.ones(N)
    for t in prim_pos:
        lb[t] = 1
        ub[t] = 1
    prim_set = set(prim_pos)
    cons = _Rows()
    flat_values = values.reshape(-1)
    for s_i, s in enumerate(prim_pos):
        d0 = base + s_i * (n + 1)
        u0 = d0 + n
        lb[d0:d0 + n] = -M
        ub[d0:d0 + n] = M
        ub[u0] = 1
        for t in range(n):
            cons.add([(d0 + t, 1.0), (t, -M)], -np.inf, 0.0)
            cons.add([(d0 + t, -1.0), (t, -M)], -np.inf, 0.0)
            cons.add([(d0 + t, 1.0)], -float(flat_values[t]), np.inf)
        cons.add([(d0 + s, 1.0), (u0, -M)], 1 - M, np.inf)
        cons.add([(d0 + s, 1.0), (u0, -M)], -np.inf, -1.0)
        for r in range(rows):
            pairs = [(d0 + r * cols + cc, 1.0) for cc in range(cols)]
            if withhold:
                cons.add(pairs + [(n + r, M)], -np.inf, M)
                cons.add([(d0 + r * cols + cc, -1.0) for cc in range(cols)] + [(n + r, M)], -np.inf, M)
            else:
                cons.add(pairs, 0.0, 0.0)
        for cc in range(cols):
            pairs = [(d0 + r * cols + cc, 1.0) for r in range(rows)]
            if withhold:
                cons.add(pairs + [(n + n_r + cc, M)], -np.inf, M)
                cons.add([(d0 + r * cols + cc, -1.0) for r in range(rows)] + [(n + n_r + cc, M)], -np.inf, M)
            else:
                cons.add(pairs, 0.0, 0.0)
    if extra_count is not None:
        cons.add([(t, 1.0) for t in range(n) if t not in prim_set], float(extra_count), float(extra_count))
    if margin_eq is not None:
        target = (n_r + n_c) - int(margin_eq)
        cons.add([(n + j, 1.0) for j in range(n_r + n_c)], float(target), float(target))
    return {
        "rows": rows, "cols": cols, "n": n, "n_r": n_r, "n_c": n_c, "N": N,
        "prim_set": prim_set, "primary": primary, "withhold": withhold,
        "lb": lb, "ub": ub, "integrality": integrality, "cons": cons,
    }


def _objective(model, objective, cost_on_z=None):
    c = np.zeros(model["N"])
    n = model["n"]
    if objective == "count":
        for t in range(n):
            if t not in model["prim_set"]:
                c[t] = 1.0
    elif objective == "index":
        for t in range(n):
            if t not in model["prim_set"]:
                c[t] = float(t + 1)
    elif objective == "feasible":
        pass
    elif objective == "cost":
        c[:n] = np.asarray(cost_on_z, dtype=float).reshape(-1)
    elif objective == "margins":
        if not model["withhold"]:
            raise RuntimeError("margins objective requires withhold")
        c[n:n + model["n_r"] + model["n_c"]] = -1.0
    else:
        raise KeyError(objective)
    return c


def solve_built(model, objective, time_limit=120, cost_on_z=None, presolve: bool = True):
    c = _objective(model, objective, cost_on_z)
    res, shape, nnz = sparse_milp(
        c, model["integrality"], model["lb"], model["ub"], model["cons"], time_limit, presolve=presolve
    )
    primary = model["primary"]
    out = {"success": bool(res.success), "primary": primary, "matrix_shape": shape, "nnz": nnz}
    if not res.success:
        out["message"] = str(res.message)
        return out
    n = model["n"]
    rows, cols = model["rows"], model["cols"]
    z = np.array([int(round(v)) for v in res.x[:n]]).reshape(rows, cols).astype(bool)
    if model["withhold"]:
        rrel = np.array([int(round(v)) for v in res.x[n:n + rows]]).astype(bool)
        crel = np.array([int(round(v)) for v in res.x[n + rows:n + rows + cols]]).astype(bool)
    else:
        rrel = np.ones(rows, dtype=bool)
        crel = np.ones(cols, dtype=bool)
    out.update(
        {
            "suppressed": z,
            "row_released": rrel,
            "col_released": crel,
            "extra": int((z & ~primary).sum()),
            "margins_withheld": int((~rrel).sum() + (~crel).sum()),
            "primary": primary,
        }
    )
    return out


def sparse_design(values, primary, withhold, extra_count, objective, margin_eq=None, cost_on_z=None, time_limit=120, presolve: bool = True):
    """Same constraint list as policies._design, assembled as CSR."""
    model = build_model(values, primary, withhold, extra_count, margin_eq)
    return solve_built(model, objective, time_limit=time_limit, cost_on_z=cost_on_z, presolve=presolve)


def _stage(values, primary, withhold, extra_count, objective, margin_eq, time_limit):
    """Solve one stage. A HiGHS presolve false-infeasible is retried once with presolve off.

    The constraint system is unchanged. The retry exists because HiGHS presolve can
    report Status 8 on a model that is feasible when presolve is disabled.
    """
    res = sparse_design(
        values, primary, withhold, extra_count, objective, margin_eq=margin_eq, time_limit=time_limit, presolve=True
    )
    message = str(res.get("message", "")).lower()
    if (not res["success"]) and ("infeasible" in message):
        res = sparse_design(
            values, primary, withhold, extra_count, objective, margin_eq=margin_eq, time_limit=time_limit, presolve=False
        )
        res["presolve_retry"] = True
    return res


def _protects(values, suppressed, row_rel, col_rel, primary):
    key = (
        np.ascontiguousarray(values).tobytes(),
        np.ascontiguousarray(suppressed).tobytes(),
        np.ascontiguousarray(row_rel).tobytes(),
        np.ascontiguousarray(col_rel).tobytes(),
        np.ascontiguousarray(primary).tobytes(),
    )
    cached = _PROTECT_CACHE.get(key)
    if cached is None:
        cached = pattern_protects(values, suppressed, row_rel, col_rel, primary)
        _PROTECT_CACHE[key] = cached
    return cached


def _assert_protects(values, result):
    if not pattern_protects(values, result["suppressed"], result["row_released"], result["col_released"], result["primary"]):
        raise RuntimeError("canonical pattern failed independent reconstruction check")


def margin_first(values, primary, time_limit=120):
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
    if _protects(values, primary, row_rel, col_rel, primary):
        return (
            primary.copy(),
            row_rel,
            col_rel,
            {"optimal": True, "extra": 0, "margins_withheld": 0, "primary": primary, "suppressed": primary.copy(), "row_released": row_rel, "col_released": col_rel, "status": "primary_sufficient"},
        )
    res = _stage(values, primary, False, None, "count", None, time_limit)
    if res["success"]:
        tied = _stage(values, primary, False, res["extra"], "index", None, time_limit)
        if not tied["success"]:
            raise RuntimeError("tie-break failed after a feasible count: " + str(tied.get("message", "")))
        tied["optimal"] = True
        tied["margins_withheld"] = 0
        tied["status"] = "solved"
        _assert_protects(values, tied)
        return tied["suppressed"], tied["row_released"], tied["col_released"], tied
    margin = _stage(values, primary, True, None, "margins", None, time_limit)
    if not margin["success"]:
        raise RuntimeError("no protection pattern even with withheld margins: " + str(margin.get("message", "")))
    mcount = margin["margins_withheld"]
    cell = _stage(values, primary, True, None, "count", mcount, time_limit)
    if not cell["success"]:
        raise RuntimeError("margin-count stage failed: " + str(cell.get("message", "")))
    tied = _stage(values, primary, True, cell["extra"], "index", mcount, time_limit)
    if not tied["success"]:
        raise RuntimeError("withhold tie-break failed: " + str(tied.get("message", "")))
    tied["optimal"] = True
    tied["status"] = "solved"
    _assert_protects(values, tied)
    return tied["suppressed"], tied["row_released"], tied["col_released"], tied


def cell_first(values, primary, time_limit=120):
    values = np.asarray(values, dtype=int)
    primary = np.asarray(primary, dtype=bool)
    rows, cols = values.shape
    row_rel = np.ones(rows, dtype=bool)
    col_rel = np.ones(cols, dtype=bool)
    if not primary.any() or _protects(values, primary, row_rel, col_rel, primary):
        status = "no_primary" if not primary.any() else "primary_sufficient"
        # The authoritative cell_first labels the no-primary case primary_sufficient.
        if not primary.any():
            status = "primary_sufficient"
        return (
            primary.copy(),
            row_rel,
            col_rel,
            {"optimal": True, "extra": 0, "margins_withheld": 0, "primary": primary, "status": status},
        )
    res = sparse_design(values, primary, True, None, "count", time_limit=time_limit)
    if not res["success"]:
        raise RuntimeError("cell-first count stage failed")
    extra = res["extra"]
    marg = sparse_design(values, primary, True, extra, "margins", time_limit=time_limit)
    if not marg["success"]:
        raise RuntimeError("cell-first margin stage failed")
    mcount = marg["margins_withheld"]
    tied = sparse_design(values, primary, True, extra, "index", margin_eq=mcount, time_limit=time_limit)
    if not tied["success"]:
        raise RuntimeError("cell-first tie-break failed")
    tied["optimal"] = True
    tied["status"] = "solved"
    _assert_protects(values, tied)
    return tied["suppressed"], tied["row_released"], tied["col_released"], tied
