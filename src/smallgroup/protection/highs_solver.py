"""Direct HiGHS backend for the same sparse MILP used by smallgroup.protection.sparse_solver.

The constraint system, integrality, and lexicographic objectives are built by
build_model / _objective. This module only changes the solver call path:
scipy.optimize.milp is replaced by scipy.optimize._highspy._core._Highs.
"""
from __future__ import annotations

import numpy as np

from smallgroup.protection.sparse_solver import _objective, build_model


def _highs():
    from scipy.optimize._highspy import _core as hs
    return hs


def solve_highspy(model, objective, time_limit=120, cost_on_z=None, presolve=True, mip_start=None):
    hs = _highs()
    c = _objective(model, objective, cost_on_z)
    A, lo, hi = model["cons"].matrix(len(c))
    n = len(c)
    m = 0 if A is None else int(A.shape[0])
    lp = hs.HighsLp()
    lp.num_col_ = n
    lp.num_row_ = m
    lp.col_cost_ = np.asarray(c, dtype=float)
    lp.col_lower_ = np.asarray(model["lb"], dtype=float)
    lp.col_upper_ = np.asarray(model["ub"], dtype=float)
    lp.offset_ = 0.0
    lp.sense_ = hs.ObjSense.kMinimize
    lp.integrality_ = [
        hs.HighsVarType.kInteger if int(v) == 1 else hs.HighsVarType.kContinuous
        for v in np.asarray(model["integrality"]).reshape(-1)
    ]
    if A is not None:
        ac = A.tocsc()
        lp.row_lower_ = np.asarray(lo, dtype=float)
        lp.row_upper_ = np.asarray(hi, dtype=float)
        lp.a_matrix_.format_ = hs.MatrixFormat.kColwise
        lp.a_matrix_.num_col_ = n
        lp.a_matrix_.num_row_ = m
        lp.a_matrix_.start_ = np.asarray(ac.indptr, dtype=np.int32)
        lp.a_matrix_.index_ = np.asarray(ac.indices, dtype=np.int32)
        lp.a_matrix_.value_ = np.asarray(ac.data, dtype=float)
    else:
        lp.row_lower_ = np.zeros(0)
        lp.row_upper_ = np.zeros(0)
    hi = hs._Highs()
    hi.setOptionValue("output_flag", False)
    hi.setOptionValue("time_limit", float(time_limit))
    hi.setOptionValue("presolve", "on" if presolve else "off")
    status_code = hi.passModel(lp)
    if mip_start is not None:
        sol = hs.HighsSolution()
        sol.col_value = np.asarray(mip_start, dtype=float)
        hi.setSolution(sol)
    hi.run()
    model_status = hi.getModelStatus()
    info = hi.getInfo()
    success = model_status == hs.HighsModelStatus.kOptimal
    out = {
        "success": bool(success),
        "model_status": int(model_status),
        "model_status_name": hi.modelStatusToString(model_status),
        "pass_status": int(status_code),
        "objective_value": float(hi.getObjectiveValue()) if success else None,
        "runtime": float(info.mip_run_time if hasattr(info, "mip_run_time") else hi.getRunTime()),
        "matrix_shape": (None if A is None else tuple(int(x) for x in A.shape)),
        "nnz": 0 if A is None else int(A.nnz),
        "primary": model["primary"],
    }
    if model_status == hs.HighsModelStatus.kTimeLimit:
        out["message"] = "time limit"
        out["timed_out"] = True
        return out
    if not success:
        out["message"] = hi.modelStatusToString(model_status)
        return out
    x = np.asarray(hi.getSolution().col_value, dtype=float)
    rows, cols = model["rows"], model["cols"]
    nn = model["n"]
    z = np.array([int(round(v)) for v in x[:nn]]).reshape(rows, cols).astype(bool)
    if model["withhold"]:
        rrel = np.array([int(round(v)) for v in x[nn:nn + rows]]).astype(bool)
        crel = np.array([int(round(v)) for v in x[nn + rows:nn + rows + cols]]).astype(bool)
    else:
        rrel = np.ones(rows, dtype=bool)
        crel = np.ones(cols, dtype=bool)
    out.update(
        {
            "suppressed": z,
            "row_released": rrel,
            "col_released": crel,
            "extra": int((z & ~model["primary"]).sum()),
            "margins_withheld": int((~rrel).sum() + (~crel).sum()),
            "x": x,
        }
    )
    return out


def margin_first_highspy(values, primary, time_limit=120, mip_start=False):
    """Lexicographic margin-first on the identical model, solved by direct HiGHS."""
    from smallgroup.protection.sparse_solver import _protects
    from smallgroup.protection.reconstruct import pattern_protects

    values = np.asarray(values, dtype=int)
    primary = np.asarray(primary, dtype=bool)
    rows, cols = values.shape
    row_rel = np.ones(rows, dtype=bool)
    col_rel = np.ones(cols, dtype=bool)
    if not primary.any() or _protects(values, primary, row_rel, col_rel, primary):
        return {
            "success": True,
            "status": "no_primary" if not primary.any() else "primary_sufficient",
            "suppressed": primary.copy(),
            "row_released": row_rel,
            "col_released": col_rel,
            "extra": 0,
            "margins_withheld": 0,
            "primary": primary,
            "runtime": 0.0,
        }
    # HiGHS presolve can mark the withhold=False big-M equalities infeasible even
    # when every total is released and a protecting pattern exists. The identical
    # restriction is the withhold model with the released-total count fixed at
    # its maximum. Use that encoding when a zero-withheld pattern is feasible.
    hidden = np.ones(values.shape, dtype=bool)
    zero_withheld_feasible = bool(_protects(values, hidden, row_rel, col_rel, primary))
    if zero_withheld_feasible:
        count = solve_highspy(build_model(values, primary, True, None, margin_eq=0), "count", time_limit=time_limit)
    else:
        count = solve_highspy(build_model(values, primary, False, None), "count", time_limit=time_limit)
    if count.get("timed_out"):
        count["stage"] = "count_margins_released"
        return count
    if count["success"]:
        if not pattern_protects(values, count["suppressed"], count["row_released"], count["col_released"], primary):
            return {"success": False, "stage": "count_margins_released", "message": "count solution failed reconstruction"}
        if int(count["margins_withheld"]) != 0:
            return {"success": False, "stage": "count_margins_released", "message": "zero-withheld stage withheld totals"}
        tied_model = build_model(values, primary, True, count["extra"], margin_eq=0) if zero_withheld_feasible else build_model(values, primary, False, count["extra"])
        tied = solve_highspy(tied_model, "index", time_limit=time_limit)
        if not tied["success"]:
            tied["stage"] = "tie_break"
            tied["extra"] = count["extra"]
            tied["margins_withheld"] = 0
            tied["count_runtime"] = count.get("runtime")
            return tied
        if not pattern_protects(values, tied["suppressed"], tied["row_released"], tied["col_released"], primary):
            raise RuntimeError("highspy release failed reconstruction")
        tied["status"] = "solved"
        tied["margins_withheld"] = 0
        tied["stage"] = "complete"
        tied["count_runtime"] = count.get("runtime")
        return tied
    # Zero withheld totals is infeasible. Minimize withheld totals, then extra cells.
    margin_model = build_model(values, primary, True, None)
    margin = solve_highspy(margin_model, "margins", time_limit=time_limit)
    if not margin["success"]:
        margin["stage"] = "margins"
        return margin
    mcount = margin["margins_withheld"]
    cell_model = build_model(values, primary, True, None, margin_eq=mcount)
    cell = solve_highspy(cell_model, "count", time_limit=time_limit)
    if not cell["success"] and "Infeasible" in str(cell.get("model_status_name", "")):
        cell = solve_highspy(cell_model, "count", time_limit=time_limit, presolve=False)
    if not cell["success"]:
        cell["stage"] = "count_given_margins"
        cell["margins_withheld"] = mcount
        return cell
    tied_model = build_model(values, primary, True, cell["extra"], margin_eq=mcount)
    tied = solve_highspy(tied_model, "index", time_limit=time_limit)
    if not tied["success"] and "Infeasible" in str(tied.get("model_status_name", "")):
        tied = solve_highspy(tied_model, "index", time_limit=time_limit, presolve=False)
        tied["presolve_retry"] = True
    if not tied["success"]:
        tied["stage"] = "tie_break"
        tied["extra"] = cell["extra"]
        tied["margins_withheld"] = mcount
        return tied
    if not pattern_protects(values, tied["suppressed"], tied["row_released"], tied["col_released"], primary):
        raise RuntimeError("highspy release failed reconstruction")
    tied["status"] = "solved"
    tied["stage"] = "complete"
    return tied


def all_hidden_start(model):
    """Feasible-intent start: hide every interior cell and release every total.

    Deviation variables are left at 0. HiGHS may reject the start; callers
    should treat a failed start as optional.
    """
    x = np.zeros(model["N"], dtype=float)
    x[: model["n"]] = 1.0
    if model["withhold"]:
        x[model["n"]: model["n"] + model["n_r"] + model["n_c"]] = 1.0
    return x
