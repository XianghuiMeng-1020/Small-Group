"""Compare the sparse MILP to stored dense releases. Stops on an objective mismatch."""

from __future__ import annotations


import numpy as np
import pandas as pd

from smallgroup.paths import WORK as ROOT

from smallgroup.pipeline.engine import _label, _tie_break
from smallgroup.protection.sparse_solver import cell_first, margin_first

SOLVED = {"SOLVED_VERIFIED", "PRIMARY_SUFFICIENT", "NO_PRIMARY"}


def _tables_for(keys):
    cells = pd.read_parquet(ROOT / "tables" / "CROSS_DATASET_TABLE_CELLS.parquet")
    out = {}
    for dataset, unit, grain in keys:
        part = cells[(cells.dataset == dataset) & (cells.reporting_unit == unit) & (cells.grain == grain)]
        bins = sorted(int(x) for x in part.time_bin_index.unique())
        cats = sorted(part.category.unique())
        bmap = {b: i for i, b in enumerate(bins)}
        cmap = {c: i for i, c in enumerate(cats)}
        values = np.zeros((len(bins), len(cats)), dtype=int)
        contributors = np.zeros_like(values)
        for row in part.itertuples(index=False):
            i = bmap[int(row.time_bin_index)]
            j = cmap[row.category]
            values[i, j] = int(row.display_value)
            contributors[i, j] = int(row.contributor_count)
        out[(dataset, unit, int(grain))] = (values, contributors, cats)
    return out


def _pick(releases: pd.DataFrame) -> pd.DataFrame:
    chosen = []
    for dataset, block in releases.groupby("dataset"):
        solved = block[block.solver_status.isin(SOLVED)].copy()
        picks = []

        def add(frame, reason, n=1):
            for rec in frame.head(n).itertuples(index=False):
                picks.append((rec.dataset, rec.reporting_unit, int(rec.grain), int(rec.k), rec.policy, reason))

        order = solved.sort_values(["n_cells", "reporting_unit", "grain", "k", "policy"])
        add(order, "smallest")
        add(order.iloc[[len(order) // 2]], "median")
        add(order.iloc[[-1]], "largest_dense_solved")
        add(solved[solved.solver_status == "NO_PRIMARY"].sort_values("n_cells"), "no_primary")
        add(solved[solved.solver_status == "PRIMARY_SUFFICIENT"].sort_values("n_cells"), "primary_sufficient")
        add(solved[solved.n_additional_hidden_cells.fillna(0) > 0].sort_values("n_cells"), "complementary")
        add(solved[solved.face_status == "ANALYTIC_FACE_MULTIPLE"].sort_values("n_cells"), "multiple_face")
        seen = set()
        for item in picks:
            seen.add(item[:5])
        rest = order[~order.apply(lambda r: (r.dataset, r.reporting_unit, int(r.grain), int(r.k), r.policy) in seen, axis=1)]
        for rec in rest.itertuples(index=False):
            key = (rec.dataset, rec.reporting_unit, int(rec.grain), int(rec.k), rec.policy)
            if key in seen:
                continue
            picks.append((*key, "span"))
            seen.add(key)
            if sum(1 for p in picks if p[0] == dataset) >= 30:
                break
        chosen.extend([p for p in picks if p[0] == dataset][:30])
    return pd.DataFrame(chosen, columns=["dataset", "reporting_unit", "grain", "k", "policy", "reason"])


def main():
    releases = pd.read_parquet(ROOT / "solve" / "COMMON_RELEASE_RESULTS.parquet")
    series = pd.read_parquet(
        ROOT / "solve" / "SERIES_ANSWERABILITY_SELECTED.parquet",
        columns=["dataset", "reporting_unit", "grain", "k", "policy", "category", "selected_release_label"],
    )
    pick = _pick(releases)
    tables = _tables_for(set(zip(pick.dataset, pick.reporting_unit, pick.grain)))
    stored = releases.set_index(["dataset", "reporting_unit", "grain", "k", "policy"])
    rows = []
    fail = 0
    for rec in pick.itertuples(index=False):
        key = (rec.dataset, rec.reporting_unit, int(rec.grain), int(rec.k), rec.policy)
        values, contributors, cats = tables[(rec.dataset, rec.reporting_unit, int(rec.grain))]
        primary = (contributors > 0) & (contributors < int(rec.k))
        fn = margin_first if rec.policy == "margin_first" else cell_first
        suppressed, row_rel, col_rel, info = fn(values, primary, time_limit=120)
        extra = int(info.get("extra", 0))
        margins = int(info.get("margins_withheld", 0))
        if rec.policy == "margin_first":
            obj1, obj2 = margins, extra
        else:
            obj1, obj2 = extra, margins
        tie = _tie_break(suppressed, primary)
        visibility = float((~suppressed).sum() / suppressed.size)
        base = stored.loc[key]
        labels = []
        mismatch_label = False
        stored_series = series[
            (series.dataset == rec.dataset)
            & (series.reporting_unit == rec.reporting_unit)
            & (series.grain == int(rec.grain))
            & (series.k == int(rec.k))
            & (series.policy == rec.policy)
        ]
        for j, cat in enumerate(cats):
            label = _label(suppressed.shape[0], int((~suppressed[:, j]).sum()))
            prev = stored_series.loc[stored_series.category == cat, "selected_release_label"]
            if len(prev) and prev.iloc[0] != label:
                mismatch_label = True
            labels.append(label)
        obj_mismatch = int(base.objective_1_value) != obj1 or int(base.objective_2_value) != obj2
        tie_mismatch = int(base.tie_break_value) != tie
        mask_same = (
            int(base.n_additional_hidden_cells) == extra
            and int(base.n_totals_withheld) == margins
            and abs(float(base.analytic_visibility) - visibility) < 1e-12
            and not mismatch_label
        )
        if obj_mismatch:
            verdict = "MODEL_EQUIVALENCE_FAIL"
            fail += 1
        elif tie_mismatch or not mask_same:
            verdict = "EQUIVALENT_OBJECTIVES_DIFFERENT_OPTIMUM" if not obj_mismatch else "MODEL_EQUIVALENCE_FAIL"
        else:
            verdict = "MATCH"
        rows.append({
            "dataset": rec.dataset,
            "reporting_unit": rec.reporting_unit,
            "grain": int(rec.grain),
            "k": int(rec.k),
            "policy": rec.policy,
            "reason": rec.reason,
            "n_cells": int(suppressed.size),
            "dense_obj1": int(base.objective_1_value),
            "sparse_obj1": obj1,
            "dense_obj2": int(base.objective_2_value),
            "sparse_obj2": obj2,
            "dense_tie": int(base.tie_break_value),
            "sparse_tie": tie,
            "dense_extra": int(base.n_additional_hidden_cells),
            "sparse_extra": extra,
            "dense_margins": int(base.n_totals_withheld),
            "sparse_margins": margins,
            "dense_visibility": float(base.analytic_visibility),
            "sparse_visibility": visibility,
            "label_mismatch": mismatch_label,
            "verdict": verdict,
        })
        print(verdict, rec.dataset, rec.reporting_unit, rec.policy, "k", rec.k, "g", rec.grain, flush=True)
        if fail:
            break
    out = pd.DataFrame(rows)
    dest = ROOT / "completion" / "SPARSE_EQUIVALENCE_RESULTS.csv"
    out.to_csv(dest, index=False)
    n_fail = int((out.verdict == "MODEL_EQUIVALENCE_FAIL").sum()) if len(out) else 0
    n_tie = int((out.verdict == "EQUIVALENT_OBJECTIVES_DIFFERENT_OPTIMUM").sum()) if len(out) else 0
    print("fail", n_fail, "tie_only", n_tie, "n", len(out))
    if n_fail:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
