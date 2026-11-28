"""Export checkpoint tables and the descriptive summaries.

Does not solve.
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from smallgroup.paths import WORK as ROOT
SOLVED = {"SOLVED_VERIFIED", "PRIMARY_SUFFICIENT", "NO_PRIMARY"}
LABELS = ["ANSWERABLE", "PARTIAL", "UNANSWERABLE"]


def _qstats(series: pd.Series) -> dict:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return {name: np.nan for name in ("n", "mean", "sd", "median", "q1", "q3", "min", "max")}
    return {
        "n": int(s.shape[0]),
        "mean": float(s.mean()),
        "sd": float(s.std(ddof=1)) if len(s) > 1 else np.nan,
        "median": float(s.median()),
        "q1": float(s.quantile(0.25)),
        "q3": float(s.quantile(0.75)),
        "min": float(s.min()),
        "max": float(s.max()),
    }


def _read(conn, name):
    return pd.read_sql(f"SELECT * FROM {name}", conn)


def export(directory: Path):
    conn = sqlite3.connect(directory / "checkpoint.sqlite")
    releases = _read(conn, "release_job")
    masks = _read(conn, "mask_cell")
    verify = _read(conn, "verify_cell")
    series = _read(conn, "series_label")
    skipped = _read(conn, "skipped_unit") if _table(conn, "skipped_unit") else pd.DataFrame()
    conn.close()
    directory.mkdir(parents=True, exist_ok=True)
    releases.to_parquet(directory / "COMMON_RELEASE_RESULTS.parquet", index=False)
    masks.to_parquet(directory / "COMMON_RELEASE_MASKS.parquet", index=False)
    verify.to_parquet(directory / "RECONSTRUCTION_VERIFICATION.parquet", index=False)
    series.to_parquet(directory / "SERIES_ANSWERABILITY_SELECTED.parquet", index=False)
    face_table = releases[[
        "dataset", "reporting_unit", "grain", "k", "policy", "solver_status", "face_status", "face_max_hamming",
        "objective_1_value", "objective_2_value", "tie_break_value",
    ]].copy()
    face_table.to_parquet(directory / "OPTIMAL_FACE_TABLE_STATUS.parquet", index=False)
    series.to_parquet(directory / "OPTIMAL_FACE_SERIES_BOUNDS.parquet", index=False)
    if len(skipped):
        skipped.to_csv(directory / "FULL_BIN_NOT_APPLICABLE.csv", index=False)

    unresolved = releases.loc[~releases.solver_status.isin(SOLVED), [
        "dataset", "reporting_unit", "grain", "k", "policy", "solver_status", "solver_message", "n_cells", "n_primary_cells",
    ]].copy()
    unresolved["stage"] = np.where(unresolved.solver_status.eq("VERIFICATION_FAILED"), "verification", "solve")
    unresolved["reason"] = unresolved.solver_message
    unresolved.to_csv(directory / "UNRESOLVED_JOBS.csv", index=False)

    ver_sum = releases.groupby(["dataset", "solver_status"], dropna=False)[["n_checked", "n_nonunique", "n_unique", "n_unresolved"]].sum().reset_index()
    ver_sum.to_csv(directory / "RECONSTRUCTION_VERIFICATION_SUMMARY.csv", index=False)

    solved = releases.loc[releases.solver_status.isin(SOLVED)].copy()
    unit = _unit_answerability(series, solved)
    unit.to_parquet(directory / "UNIT_ANSWERABILITY_SELECTED.parquet", index=False)
    contrasts = _contrasts(solved, series)
    contrasts.to_parquet(directory / "UNIT_POLICY_CONTRASTS.parquet", index=False)
    _divergence(contrasts).to_csv(directory / "VISIBILITY_ANSWERABILITY_DIVERGENCE.csv", index=False)
    _associations(contrasts).to_csv(directory / "DESCRIPTIVE_ASSOCIATIONS.csv", index=False)
    _transitions(series, solved).to_csv(directory / "ANSWERABILITY_TRANSITIONS.csv", index=False)
    _dataset_summaries(unit, contrasts).to_csv(directory / "DATASET_SUMMARIES.csv", index=False)
    _cases(contrasts).to_csv(directory / "ILLUSTRATIVE_CASE_CANDIDATES.csv", index=False)
    print(directory, "releases", len(releases), "unresolved", len(unresolved), "contrasts", len(contrasts))


def _table(conn, name):
    row = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
    return row is not None


def _unit_answerability(series, solved):
    if series.empty:
        return pd.DataFrame()
    ok = solved[["dataset", "reporting_unit", "grain", "k", "policy"]]
    part = series.merge(ok, on=["dataset", "reporting_unit", "grain", "k", "policy"])
    rows = []
    for key, g in part.groupby(["dataset", "reporting_unit", "grain", "k", "policy"], sort=False):
        n = len(g)
        counts = g.selected_release_label.value_counts()
        rows.append({
            "dataset": key[0], "reporting_unit": key[1], "grain": key[2], "k": key[3], "policy": key[4],
            "n_series": n,
            "n_answerable": int(counts.get("ANSWERABLE", 0)),
            "n_partial": int(counts.get("PARTIAL", 0)),
            "n_unanswerable": int(counts.get("UNANSWERABLE", 0)),
            "prop_answerable": counts.get("ANSWERABLE", 0) / n,
            "prop_partial": counts.get("PARTIAL", 0) / n,
            "prop_unanswerable": counts.get("UNANSWERABLE", 0) / n,
        })
    return pd.DataFrame(rows)


def _contrasts(solved, series):
    vis = solved[["dataset", "reporting_unit", "grain", "k", "policy", "analytic_visibility", "face_status", "n_cells"]]
    unit = _unit_answerability(series, solved)
    wide_v = vis.pivot_table(index=["dataset", "reporting_unit", "grain", "k"], columns="policy", values="analytic_visibility", aggfunc="first")
    wide_a = unit.pivot_table(index=["dataset", "reporting_unit", "grain", "k"], columns="policy", values=["prop_answerable", "prop_partial", "prop_unanswerable", "n_series"], aggfunc="first")
    if "margin_first" not in wide_v.columns or "cell_first" not in wide_v.columns:
        return pd.DataFrame()
    base = wide_v.dropna().reset_index()
    base = base.rename(columns={"margin_first": "V_margin", "cell_first": "V_cell"})
    flat = wide_a.copy()
    flat.columns = [f"{a}_{b}" for a, b in flat.columns]
    flat = flat.reset_index()
    out = base.merge(flat, on=["dataset", "reporting_unit", "grain", "k"], how="inner")
    out["delta_V"] = out["V_cell"] - out["V_margin"]
    out["A_margin"] = out["prop_answerable_margin_first"]
    out["A_cell"] = out["prop_answerable_cell_first"]
    out["P_margin"] = out["prop_partial_margin_first"]
    out["P_cell"] = out["prop_partial_cell_first"]
    out["U_margin"] = out["prop_unanswerable_margin_first"]
    out["U_cell"] = out["prop_unanswerable_cell_first"]
    out["delta_A"] = out["A_cell"] - out["A_margin"]
    out["delta_P"] = out["P_cell"] - out["P_margin"]
    out["delta_U"] = out["U_cell"] - out["U_margin"]
    changed = _label_changes(series, solved)
    out = out.merge(changed, on=["dataset", "reporting_unit", "grain", "k"], how="left")
    return out


def _label_changes(series, solved):
    ok = solved[["dataset", "reporting_unit", "grain", "k", "policy"]]
    part = series.merge(ok, on=["dataset", "reporting_unit", "grain", "k", "policy"])
    if part.empty:
        return pd.DataFrame(columns=["dataset", "reporting_unit", "grain", "k", "n_series_label_changed_between_selected_releases", "n_face_invariant_series_for_which_policy_changes_label"])
    m = part.loc[part.policy == "margin_first", ["dataset", "reporting_unit", "grain", "k", "category", "selected_release_label", "face_status"]]
    c = part.loc[part.policy == "cell_first", ["dataset", "reporting_unit", "grain", "k", "category", "selected_release_label", "face_status"]]
    both = m.merge(c, on=["dataset", "reporting_unit", "grain", "k", "category"], suffixes=("_m", "_c"))
    both["changed"] = both.selected_release_label_m != both.selected_release_label_c
    both["face_changed"] = (
        both.face_status_m.fillna("").str.startswith("INVARIANT_")
        & both.face_status_c.fillna("").str.startswith("INVARIANT_")
        & (both.face_status_m != both.face_status_c)
    )
    g = both.groupby(["dataset", "reporting_unit", "grain", "k"], as_index=False).agg(
        n_series_label_changed_between_selected_releases=("changed", "sum"),
        n_face_invariant_series_for_which_policy_changes_label=("face_changed", "sum"),
    )
    return g


def _divergence(contrasts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if contrasts.empty:
        return pd.DataFrame()
    for (dataset, k, grain), g in contrasts.groupby(["dataset", "k", "grain"]):
        n = len(g)
        near = g.delta_V.abs() <= 0.01
        substantial = g.delta_V.abs() >= 0.05
        any_change = g.n_series_label_changed_between_selected_releases > 0
        face_change = g.n_face_invariant_series_for_which_policy_changes_label > 0
        rows.append({
            "dataset": dataset, "k": k, "grain": grain, "n_units": n,
            "n_near_equal_visibility": int(near.sum()),
            "prop_near_equal_visibility": near.mean(),
            "n_near_equal_and_answerability_change": int((near & any_change).sum()),
            "prop_near_equal_and_answerability_change_among_near": (near & any_change).sum() / near.sum() if near.sum() else np.nan,
            "n_substantial_visibility_difference": int(substantial.sum()),
            "prop_substantial_visibility_difference": substantial.mean(),
            "n_substantial_and_no_answerability_change": int((substantial & ~any_change).sum()),
            "prop_substantial_and_no_answerability_change_among_substantial": (substantial & ~any_change).sum() / substantial.sum() if substantial.sum() else np.nan,
            "n_near_equal_and_face_invariant_label_change": int((near & face_change).sum()),
            "n_substantial_and_no_face_invariant_label_change": int((substantial & ~face_change).sum()),
        })
    return pd.DataFrame(rows)


def _associations(contrasts: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import spearmanr

    rows = []
    if contrasts.empty:
        return pd.DataFrame()
    pairs = [
        ("delta_V", "delta_A"),
        ("V_margin", "A_margin"),
        ("V_cell", "A_cell"),
    ]
    for (dataset, k, grain), g in contrasts.groupby(["dataset", "k", "grain"]):
        for xname, yname in pairs:
            x = g[xname].to_numpy(dtype=float)
            y = g[yname].to_numpy(dtype=float)
            if len(g) < 2 or np.unique(x).size < 2 or np.unique(y).size < 2:
                rho = np.nan
            else:
                rho = float(spearmanr(x, y).statistic)
            rows.append({
                "dataset": dataset, "k": int(k), "grain": int(grain),
                "x": xname, "y": yname, "rho": rho, "n_units": int(len(g)),
                "n_tied_x": int(len(x) - np.unique(x).size),
                "n_tied_y": int(len(y) - np.unique(y).size),
                "x_min": float(np.min(x)), "x_max": float(np.max(x)),
                "y_min": float(np.min(y)), "y_max": float(np.max(y)),
            })
    return pd.DataFrame(rows)


def _transitions(series, solved):
    ok = solved[["dataset", "reporting_unit", "grain", "k", "policy"]]
    part = series.merge(ok, on=["dataset", "reporting_unit", "grain", "k", "policy"])
    rows = []
    if part.empty:
        return pd.DataFrame()
    m = part.loc[part.policy == "margin_first"]
    c = part.loc[part.policy == "cell_first"]
    both = m.merge(c, on=["dataset", "reporting_unit", "grain", "k", "category"], suffixes=("_m", "_c"))
    both["face_both"] = both.face_status_m.fillna("").str.startswith("INVARIANT_") & both.face_status_c.fillna("").str.startswith("INVARIANT_")
    for (dataset, k, grain), g in both.groupby(["dataset", "k", "grain"]):
        for subset, name in ((g, "selected"), (g.loc[g.face_both], "face_invariant")):
            for src in LABELS:
                for dst in LABELS:
                    n = int(((subset.selected_release_label_m == src) & (subset.selected_release_label_c == dst)).sum()) if len(subset) else 0
                    rows.append({
                        "dataset": dataset, "k": int(k), "grain": int(grain), "subset": name,
                        "margin_first_label": src, "cell_first_label": dst, "n_series": n,
                    })
    return pd.DataFrame(rows)


def _dataset_summaries(unit, contrasts):
    rows = []
    metrics = {
        "analytic_visibility": None,
    }
    if not unit.empty:
        vis_map = None
    # visibility lives on contrasts' V_margin / V_cell and also needs per policy from unit joined... 
    # Recompute from unit props and pass visibility via contrasts only for deltas.
    # Per-policy visibility is not on `unit`. Caller passes contrasts which has V_margin and V_cell.
    if contrasts.empty:
        return pd.DataFrame()
    for (dataset, k, grain), g in contrasts.groupby(["dataset", "k", "grain"]):
        for policy, prefix in (("margin_first", "margin"), ("cell_first", "cell")):
            for metric, col in (
                ("analytic_visibility", f"V_{prefix}" if prefix == "margin" else "V_cell"),
                ("prop_answerable", f"A_{prefix}" if prefix == "margin" else "A_cell"),
                ("prop_partial", f"P_{prefix}" if prefix == "margin" else "P_cell"),
                ("prop_unanswerable", f"U_{prefix}" if prefix == "margin" else "U_cell"),
            ):
                if prefix == "margin" and metric == "analytic_visibility":
                    col = "V_margin"
                stats = _qstats(g[col])
                rows.append({"dataset": dataset, "k": int(k), "grain": int(grain), "policy": policy, "metric": metric, **stats})
        for metric, col in (("delta_V", "delta_V"), ("delta_A", "delta_A"), ("delta_P", "delta_P"), ("delta_U", "delta_U")):
            stats = _qstats(g[col])
            rows.append({"dataset": dataset, "k": int(k), "grain": int(grain), "policy": "contrast", "metric": metric, **stats})
    return pd.DataFrame(rows)


def _cases(contrasts: pd.DataFrame) -> pd.DataFrame:
    if contrasts.empty:
        return pd.DataFrame()
    primary = contrasts.loc[(contrasts.k == 10) & (contrasts.grain == 1)].copy()
    rows = []
    for dataset, g in primary.groupby("dataset"):
        g = g.copy()
        g["delta_v_percentile"] = g.delta_V.rank(pct=True)
        near_change = g.loc[(g.delta_V.abs() <= 0.01) & (g.n_series_label_changed_between_selected_releases > 0)]
        big_same = g.loc[(g.delta_V.abs() >= 0.05) & (g.n_series_label_changed_between_selected_releases == 0)]
        for kind, block in (("near_equal_visibility_with_answerability_change", near_change), ("substantial_visibility_difference_with_no_answerability_change", big_same)):
            if block.empty:
                continue
            face = block.loc[block.n_face_invariant_series_for_which_policy_changes_label > 0] if "change" in kind and "no_answerability" not in kind else block
            pool = face if len(face) else block
            # one unit nearest the median |ΔV| inside the class
            target = pool.delta_V.abs().median()
            pick = pool.iloc[(pool.delta_V.abs() - target).abs().argmin()]
            rows.append({
                "case_class": kind,
                "dataset": dataset,
                "reporting_unit": pick.reporting_unit,
                "grain": 1,
                "k": 10,
                "delta_V": pick.delta_V,
                "delta_A": pick.delta_A,
                "delta_v_percentile_within_dataset": pick.delta_v_percentile,
                "n_series_label_changed": pick.n_series_label_changed_between_selected_releases,
                "n_face_invariant_label_changes": pick.n_face_invariant_series_for_which_policy_changes_label,
                "face_invariant_difference": bool(pick.n_face_invariant_series_for_which_policy_changes_label > 0),
                "condition": "primary k=10 grain=1",
                "why_representative": "median |ΔV| inside this prespecified result class at the primary condition",
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=ROOT / "solve")
    args = parser.parse_args()
    export(args.dir)


if __name__ == "__main__":
    main()
