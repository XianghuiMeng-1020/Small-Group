"""Rerun OULAD T1/T2/T3 and AQ1–AQ4 from the live exact solver.

T1 is a stock table and is solved once per k. T2 and T3 are solved at grains 1, 2, and 4.
Definitions of S1, S2, S4, and AQ1–AQ4 are unchanged.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from smallgroup.paths import WORK as ROOT
from smallgroup.data import oulad_states as st
from smallgroup.protection import optimal_face as oface
from smallgroup.protection.policies import cell_first, minimum_additional_cells
from smallgroup.protection.questions import label_q1, label_q2, label_q3, label_q4
from smallgroup.protection.reconstruct import unique_primary_cells

OUT = ROOT / "solve" / "oulad_enriched"
OUT.mkdir(parents=True, exist_ok=True)
KS = (3, 5, 10, 15, 20)


def build_units():
    base, clicks, asmt, submitted = st.build()
    units = []
    for (module, pres), cohort in base.groupby(["code_module", "code_presentation"], sort=True):
        length = int(cohort["module_presentation_length"].iloc[0])
        n_weeks = int(np.ceil(length / 7))
        students = cohort["id_student"].to_numpy()
        reg_d = cohort["date_registration"].to_numpy()
        unreg = cohort["date_unregistration"].to_numpy()
        sub_clicks = clicks.loc[(clicks.code_module == module) & (clicks.code_presentation == pres)]
        wide = sub_clicks.pivot_table(index="id_student", columns="week", values="clicks", fill_value=0).reindex(index=students, fill_value=0)
        for w in range(n_weeks):
            if w not in wide.columns:
                wide[w] = 0
        wide = wide[list(range(n_weeks))].to_numpy()
        eligible_w = np.column_stack([st.eligible(reg_d, unreg, length, w) for w in range(n_weeks)])
        s1_week = np.zeros((len(cohort), n_weeks), dtype=bool)
        s1_week[:, 1:] = (wide[:, 1:] == 0) & (wide[:, :-1] == 0) & eligible_w[:, 1:] & eligible_w[:, :-1]
        s1_any = s1_week.any(axis=1)
        s4 = (cohort["date_unregistration"].notna() & (cohort["date_unregistration"] >= 0) & (cohort["date_unregistration"] < length)).to_numpy()
        pres_asmt = asmt.loc[(asmt.code_module == module) & (asmt.code_presentation == pres)]
        missed_week = np.zeros((len(cohort), n_weeks), dtype=int)
        s2_any = np.zeros(len(cohort), dtype=bool)
        if len(pres_asmt):
            due = pres_asmt.loc[(pres_asmt["date"] >= 0) & (pres_asmt["due_week"] < n_weeks), ["id_assessment", "date", "due_week"]]
            sub_here = submitted.loc[submitted["id_student"].isin(students), ["id_student", "id_assessment"]]
            if len(due):
                grid = pd.DataFrame({"id_student": np.repeat(students, len(due)), "row": np.repeat(np.arange(len(students)), len(due))})
                due_tiled = pd.DataFrame(np.tile(due.to_numpy(), (len(students), 1)), columns=due.columns)
                pair = pd.concat([grid.reset_index(drop=True), due_tiled], axis=1)
                pair = pair.merge(sub_here.assign(submitted=1), on=["id_student", "id_assessment"], how="left")
                reg_vals = reg_d[pair["row"].to_numpy()]
                unreg_vals = unreg[pair["row"].to_numpy()]
                due_vals = pair["date"].to_numpy()
                ok = (pd.isna(reg_vals) | (reg_vals <= due_vals)) & (pd.isna(unreg_vals) | (unreg_vals > due_vals))
                missed = ok & pair["submitted"].isna().to_numpy()
                if missed.any():
                    rr = pair.loc[missed, "row"].to_numpy()
                    ww = pair.loc[missed, "due_week"].to_numpy().astype(int)
                    np.add.at(missed_week, (rr, ww), 1)
                    s2_any[np.unique(rr)] = True
        groups = cohort[st.SUBGROUPS].reset_index(drop=True)
        units.append({
            "module": module,
            "pres": pres,
            "groups": groups,
            "s1_any": s1_any,
            "s2_any": s2_any,
            "s4": s4,
            "s1_week": s1_week,
            "missed_week": missed_week,
        })
        print("built", module, pres, flush=True)
    return units


def _stock_tables(unit):
    groups = unit["groups"]
    states = {"S1": unit["s1_any"], "S2": unit["s2_any"], "S4": unit["s4"]}
    built = []
    for subgroup in st.SUBGROUPS:
        cats = st.category_order(groups[subgroup])
        index = {c: i for i, c in enumerate(cats)}
        labels = groups[subgroup].astype(str).to_numpy()
        display = np.zeros((len(cats), 3), dtype=int)
        contributors = np.zeros_like(display)
        for j, name in enumerate(("S1", "S2", "S4")):
            for r, lab in enumerate(labels):
                if states[name][r]:
                    display[index[lab], j] += 1
                    contributors[index[lab], j] += 1
        built.append(("T1", f"T1_{subgroup}", "S1_S2_S4", display, contributors, subgroup, cats))
    return built


def _week_tables(unit, width):
    s1b = st.bin_bool(unit["s1_week"], width)
    s1_sum = st.bin_sum(unit["s1_week"].astype(int), width).astype(int)
    s2b = st.bin_bool(unit["missed_week"] > 0, width)
    evb = st.bin_sum(unit["missed_week"], width).astype(int)
    built = []
    t2d = np.column_stack([s1_sum.sum(axis=0), evb.sum(axis=0)]).astype(int)
    t2c = np.column_stack([s1b.sum(axis=0), s2b.sum(axis=0)]).astype(int)
    built.append(("T2", "T2", "S1_S2", t2d, t2c, "ALL", ["S1", "S2"]))
    groups = unit["groups"]
    for subgroup in ("disability", "age_band"):
        cats = st.category_order(groups[subgroup])
        index = {c: i for i, c in enumerate(cats)}
        labels = groups[subgroup].astype(str).to_numpy()
        for state_name, flag, counts in (("S1", s1b, s1_sum), ("S2", s2b, evb)):
            display = np.zeros((counts.shape[1], len(cats)), dtype=int)
            contributors = np.zeros_like(display)
            for r, lab in enumerate(labels):
                display[:, index[lab]] += counts[r]
                contributors[:, index[lab]] += flag[r].astype(int)
            built.append(("T3", f"T3_{subgroup}_{state_name}", state_name, display, contributors, subgroup, cats))
    return built


def _solve_one(display, contributors, k):
    primary = (contributors > 0) & (contributors < k)
    out = {}
    for policy, fn in (("margin_first", minimum_additional_cells), ("cell_first", cell_first)):
        t0 = time.perf_counter()
        try:
            suppressed, row_rel, col_rel, info = fn(display, primary)
        except Exception as exc:  # noqa: BLE001
            out[policy] = {"error": str(exc), "seconds": time.perf_counter() - t0}
            continue
        bad = unique_primary_cells(display, suppressed, row_rel, col_rel, primary)
        extra = int((np.asarray(suppressed) & ~primary).sum())
        margins = int((~np.asarray(row_rel)).sum() + (~np.asarray(col_rel)).sum())
        out[policy] = {
            "suppressed": np.asarray(suppressed, dtype=bool),
            "extra": extra,
            "margins": margins,
            "primary": primary,
            "n_primary": int(primary.sum()),
            "n_released": int((~np.asarray(suppressed)).sum()),
            "n_cells": int(display.size),
            "failures": len(bad),
            "status": info.get("status", "solved"),
            "optimal": bool(info.get("optimal", False)),
            "seconds": time.perf_counter() - t0,
        }
    return out


def _aq(name, suppressed, cats):
    if name.startswith("T1_"):
        return [("AQ3", name, label_q3(suppressed))]
    if name == "T2":
        return [("AQ2", "ALL", label_q2(suppressed[:, 1]))]
    if name.startswith("T3_") and name.endswith("_S1"):
        labels = [("AQ1", name, label_q1(suppressed))]
        if "disability" in name:
            present = "Y" in list(cats)
            col = suppressed[:, list(cats).index("Y")] if present else np.ones(suppressed.shape[0], dtype=bool)
            labels.append(("AQ4", "disability_Y", label_q4(col, present)))
        return labels
    return []


def _face_range(display, solved, kind, y_index=None):
    if "error" in solved:
        return "UNRESOLVED"
    n_vars, _ = oface.design_n(*display.shape, solved["n_primary"])
    probes = oface.aq_probes(kind, display.shape, n_vars, y_index)
    try:
        names = oface.attainable(display, solved["primary"], solved["extra"], solved["margins"], probes)
    except Exception as exc:  # noqa: BLE001
        return f"UNRESOLVED {exc}"
    if not names:
        return "UNRESOLVED"
    return "|".join(oface.collapse(names))


def solve_unit(unit):
    rows = []
    questions = []
    module, pres = unit["module"], unit["pres"]
    bundles = [(1, _stock_tables(unit) + _week_tables(unit, 1))]
    for width in (2, 4):
        bundles.append((width, _week_tables(unit, width)))
    for k in KS:
        for width, tables in bundles:
            solved_by_name = {}
            for family, name, state, display, contributors, subgroup, cats in tables:
                display = np.asarray(display, dtype=int)
                contributors = np.asarray(contributors, dtype=int)
                solved = _solve_one(display, contributors, k)
                solved_by_name[name] = (display, cats, solved)
                for policy, item in solved.items():
                    if "error" in item:
                        rows.append({
                            "code_module": module, "code_presentation": pres, "table_family": family, "table": name,
                            "k": k, "grain": width, "policy": policy, "solver_status": "UNRESOLVED_SOLVER_ERROR",
                            "solver_message": item["error"][:300],
                        })
                        continue
                    rows.append({
                        "code_module": module, "code_presentation": pres, "table_family": family, "table": name,
                        "state": state, "k": k, "grain": width, "policy": policy,
                        "solver_status": "SOLVED_VERIFIED" if item["failures"] == 0 and item["optimal"] else "VERIFICATION_FAILED",
                        "raw_status": item["status"],
                        "n_cells": item["n_cells"],
                        "n_primary": item["n_primary"],
                        "n_complementary": item["extra"],
                        "n_released": item["n_released"],
                        "n_totals_withheld": item["margins"],
                        "cell_visibility": item["n_released"] / item["n_cells"],
                        "reconstruction_failures": item["failures"],
                        "seconds": round(item["seconds"], 3),
                    })
                    for qname, qsub, label in _aq(name, item["suppressed"], cats):
                        kind = {"AQ1": "q1", "AQ2": "q2", "AQ3": "q3", "AQ4": "q4"}[qname]
                        y_index = None
                        if qname == "AQ4":
                            y_index = list(cats).index("Y") if "Y" in list(cats) else None
                        face = _face_range(display, item, kind, y_index) if qname != "AQ4" or y_index is not None else "NOT_APPLICABLE"
                        questions.append({
                            "code_module": module, "code_presentation": pres, "k": k, "grain": width, "policy": policy,
                            "question": qname, "subgroup": qsub, "selected_label": label, "face_labels": face,
                        })
    print("solved", module, pres, flush=True)
    return rows, questions


def main():
    units = build_units()
    all_rows, all_q = [], []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for rows, questions in pool.map(solve_unit, units):
            all_rows.extend(rows)
            all_q.extend(questions)
    pd.DataFrame(all_rows).to_csv(OUT / "OULAD_ENRICHED_RELEASES.csv", index=False)
    pd.DataFrame(all_q).to_csv(OUT / "OULAD_ENRICHED_AQ_LABELS.csv", index=False)
    print("wrote", len(all_rows), "releases", len(all_q), "questions", flush=True)


if __name__ == "__main__":
    main()
