"""Rebuild common-core summaries from the initial releases plus sparse completions.

Solved-subset means are never labeled as a 22-presentation OULAD result.
Pending face rows stay unresolved.
"""

from __future__ import annotations


import numpy as np
import pandas as pd

from smallgroup.paths import WORK as ROOT
from smallgroup.pipeline.export_results import (
    _associations,
    _contrasts,
    _dataset_summaries,
    _divergence,
    _qstats,
    _transitions,
    _unit_answerability,
)

OUT = ROOT / "completion"
SOLVED = {"SOLVED_VERIFIED", "PRIMARY_SUFFICIENT", "NO_PRIMARY", "SOLVED_VERIFIED_120", "SOLVED_VERIFIED_600"}
LABELS = ["ANSWERABLE", "PARTIAL", "UNANSWERABLE"]


def _solved_flag(status: str) -> bool:
    return status in SOLVED


def merge_releases() -> pd.DataFrame:
    base = pd.read_parquet(ROOT / "solve" / "COMMON_RELEASE_RESULTS.parquet")
    base["provenance"] = "initial_solve"
    base["completion_status"] = base["solver_status"]
    path = OUT / "RELEASE_COMPLETION_RESULTS.parquet"
    csv_path = OUT / "release_completion_checkpoint.csv"
    if path.exists():
        done = pd.read_parquet(path)
    elif csv_path.exists():
        done = pd.read_csv(csv_path)
    else:
        return base
    keys = ["dataset", "reporting_unit", "grain", "k", "policy"]
    done["reporting_unit"] = done.reporting_unit.astype(str)
    base["reporting_unit"] = base.reporting_unit.astype(str)
    done["grain"] = done.grain.astype(int)
    done["k"] = done.k.astype(int)
    base["grain"] = base.grain.astype(int)
    base["k"] = base.k.astype(int)
    keep = base.merge(done[keys].assign(_hit=1), on=keys, how="left")
    untouched = keep[keep._hit.isna()].drop(columns="_hit")
    rows = []
    for rec in done.itertuples(index=False):
        status = rec.status
        mapped = "SOLVED_VERIFIED" if status in {"SOLVED_VERIFIED_120", "SOLVED_VERIFIED_600"} else status
        rows.append({
            "dataset": rec.dataset,
            "reporting_unit": str(rec.reporting_unit),
            "grain": int(rec.grain),
            "k": int(rec.k),
            "policy": rec.policy,
            "n_cells": getattr(rec, "n_cells", np.nan),
            "n_primary_cells": getattr(rec, "n_primary", np.nan),
            "n_additional_hidden_cells": getattr(rec, "n_extra_hidden", np.nan),
            "n_totals_withheld": getattr(rec, "n_totals_withheld", np.nan),
            "analytic_visibility": getattr(rec, "analytic_visibility", np.nan),
            "objective_1_value": getattr(rec, "objective_1_value", np.nan),
            "objective_2_value": getattr(rec, "objective_2_value", np.nan),
            "tie_break_value": getattr(rec, "tie_break_value", np.nan),
            "solver_status": mapped,
            "completion_status": status,
            "runtime_seconds": getattr(rec, "runtime_seconds", np.nan),
            "provenance": "sparse_completion",
            "face_status": "ANALYTIC_MASK_FIXED_PRIMARY_ONLY" if getattr(rec, "n_extra_hidden", None) == 0 and _solved_flag(status) else None,
        })
    fresh = pd.DataFrame(rows)
    return pd.concat([untouched, fresh], ignore_index=True, sort=False)


def merge_series(releases: pd.DataFrame) -> pd.DataFrame:
    base = pd.read_parquet(ROOT / "solve" / "SERIES_ANSWERABILITY_SELECTED.parquet")
    base["reporting_unit"] = base.reporting_unit.astype(str)
    base["provenance"] = "initial_solve"
    path = OUT / "RELEASE_COMPLETION_SERIES.parquet"
    if path.exists():
        done = pd.read_parquet(path)
    else:
        return base
    done["reporting_unit"] = done.reporting_unit.astype(str)
    keys = ["dataset", "reporting_unit", "grain", "k", "policy"]
    hit = done[keys].drop_duplicates().assign(_hit=1)
    keep = base.merge(hit, on=keys, how="left")
    untouched = keep[keep._hit.isna()].drop(columns="_hit")
    extra = releases.set_index(keys)["n_additional_hidden_cells"]
    rows = []
    for rec in done.itertuples(index=False):
        key = (rec.dataset, str(rec.reporting_unit), int(rec.grain), int(rec.k), rec.policy)
        n_extra = extra.get(key, np.nan)
        label = rec.selected_release_label
        if pd.notna(n_extra) and int(n_extra) == 0:
            face = f"INVARIANT_{label}" if label != "NOT_APPLICABLE" else "NOT_APPLICABLE"
        else:
            face = "UNRESOLVED"
        rows.append({
            "dataset": rec.dataset,
            "reporting_unit": str(rec.reporting_unit),
            "grain": int(rec.grain),
            "k": int(rec.k),
            "policy": rec.policy,
            "category": rec.category,
            "n_required_cells": int(rec.n_required_cells),
            "n_printed_required_cells": int(rec.n_printed_required_cells),
            "selected_release_label": label,
            "face_status": face,
            "provenance": "sparse_completion",
        })
    return pd.concat([untouched, pd.DataFrame(rows)], ignore_index=True, sort=False)


def oulad_primary(releases: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    index = pd.read_csv(ROOT / "tables" / "CROSS_DATASET_TABLE_INDEX.csv")
    units = index[(index.dataset == "OULAD") & (index.grain == 1) & (index.eligible_for_analysis)]
    rows = []
    part = releases[(releases.dataset == "OULAD") & (releases.k == 10) & (releases.grain == 1)]
    ser = series[(series.dataset == "OULAD") & (series.k == 10) & (series.grain == 1)]
    for unit in units.reporting_unit.astype(str):
        row = {"presentation": unit}
        for policy, name in (("margin_first", "margin"), ("cell_first", "cell")):
            hit = part[(part.reporting_unit == unit) & (part.policy == policy)]
            if hit.empty:
                row[f"{name}_status"] = "MISSING"
                row[f"visibility_{name}"] = np.nan
                row[f"answerability_{name}"] = ""
                row[f"verification_{name}"] = "MISSING"
                continue
            rec = hit.iloc[0]
            status = rec.completion_status if "completion_status" in hit.columns else rec.solver_status
            row[f"{name}_status"] = status
            row[f"visibility_{name}"] = rec.analytic_visibility
            row["n_cells"] = rec.n_cells
            row["n_primary"] = rec.n_primary_cells
            labels = ser[(ser.reporting_unit == unit) & (ser.policy == policy)]
            if labels.empty or status not in SOLVED:
                row[f"answerability_{name}"] = ""
                row[f"verification_{name}"] = "UNRESOLVED"
            else:
                counts = labels.selected_release_label.value_counts()
                row[f"answerability_{name}"] = ",".join(f"{lab}:{int(counts.get(lab, 0))}" for lab in LABELS)
                row[f"verification_{name}"] = "VERIFIED"
        row["both_solved_verified"] = int(row.get("verification_margin") == "VERIFIED" and row.get("verification_cell") == "VERIFIED")
        rows.append(row)
    return pd.DataFrame(rows)


def retention(series: pd.DataFrame, releases: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    solved = releases.loc[releases.solver_status.isin(SOLVED), ["dataset", "reporting_unit", "grain", "k", "policy", "analytic_visibility"]]
    part = series.merge(solved, on=["dataset", "reporting_unit", "grain", "k", "policy"])
    part["required_cell_retention"] = part.n_printed_required_cells / part.n_required_cells
    m = part[part.policy == "margin_first"]
    c = part[part.policy == "cell_first"]
    both = m.merge(
        c,
        on=["dataset", "reporting_unit", "grain", "k", "category"],
        suffixes=("_margin", "_cell"),
    )
    both["delta_R"] = both.required_cell_retention_cell - both.required_cell_retention_margin
    both["same_label"] = both.selected_release_label_margin == both.selected_release_label_cell
    both["label_pair"] = both.selected_release_label_margin + "→" + both.selected_release_label_cell
    unit = (
        part.groupby(["dataset", "reporting_unit", "grain", "k", "policy"], as_index=False)
        .agg(mean_required_cell_retention=("required_cell_retention", "mean"), analytic_visibility=("analytic_visibility", "first"), n_series=("category", "size"))
    )
    rows = []
    for (dataset, k, grain, policy), g in part.groupby(["dataset", "k", "grain", "policy"]):
        stats = _qstats(g.required_cell_retention)
        rows.append({"level": "retention_by_policy", "dataset": dataset, "k": int(k), "grain": int(grain), "policy": policy, "subset": "all_series", **stats})
    paired = both.copy()
    for (dataset, k, grain), g in paired.groupby(["dataset", "k", "grain"]):
        stats = _qstats(g.delta_R)
        rows.append({"level": "delta_R", "dataset": dataset, "k": int(k), "grain": int(grain), "policy": "contrast", "subset": "all_paired_series", **stats})
        same = g[g.same_label]
        stats = _qstats(same.delta_R)
        rows.append({"level": "delta_R_same_label", "dataset": dataset, "k": int(k), "grain": int(grain), "policy": "contrast", "subset": "same_label", **stats})
        for lab in LABELS:
            sub = g[(g.selected_release_label_margin == lab) & (g.selected_release_label_cell == lab)]
            stats = _qstats(sub.delta_R)
            rows.append({"level": "delta_R_same_class", "dataset": dataset, "k": int(k), "grain": int(grain), "policy": "contrast", "subset": f"{lab}→{lab}", **stats})
    # ASSISTments primary substantial-gap, same classification
    contrasts = _contrasts(releases.loc[releases.solver_status.isin(SOLVED)].copy(), series)
    if not contrasts.empty:
        block = contrasts[(contrasts.dataset == "ASSISTments2012_2013") & (contrasts.k == 10) & (contrasts.grain == 1)]
        substantial = block.delta_V.abs() >= 0.05
        same_unit = block.n_series_label_changed_between_selected_releases.fillna(0) == 0
        keys = block.loc[substantial & same_unit, ["dataset", "reporting_unit"]]
        sub = paired.merge(keys, on=["dataset", "reporting_unit"])
        sub = sub[(sub.k == 10) & (sub.grain == 1)]
        stats = _qstats(sub.delta_R)
        rows.append({
            "level": "assistments_substantial_same_label",
            "dataset": "ASSISTments2012_2013", "k": 10, "grain": 1, "policy": "contrast",
            "subset": "substantial_visibility_same_classification",
            **stats,
            "prop_delta_R_eq_0": float((sub.delta_R == 0).mean()) if len(sub) else np.nan,
            "prop_delta_R_gt_0": float((sub.delta_R > 0).mean()) if len(sub) else np.nan,
            "n_units": int(keys.reporting_unit.nunique()) if len(keys) else 0,
        })
    summary = pd.DataFrame(rows)
    return both, unit, summary


def main():
    releases = merge_releases()
    series = merge_series(releases)
    releases.to_parquet(OUT / "WORKING_MERGED_RELEASES.parquet", index=False)
    series.to_parquet(OUT / "WORKING_MERGED_SERIES.parquet", index=False)
    solved = releases.loc[releases.solver_status.isin(SOLVED)].copy()
    covered = series[["dataset", "reporting_unit", "grain", "k", "policy"]].drop_duplicates()
    solved = solved.merge(covered, on=["dataset", "reporting_unit", "grain", "k", "policy"])
    unit = _unit_answerability(series, solved)
    contrasts = _contrasts(solved, series)
    unit.to_parquet(OUT / "UNIT_ANSWERABILITY_SELECTED.parquet", index=False)
    contrasts.to_parquet(OUT / "UNIT_POLICY_CONTRASTS.parquet", index=False)
    _divergence(contrasts).to_parquet(OUT / "VISIBILITY_ANSWERABILITY_DIVERGENCE.parquet", index=False)
    _associations(contrasts).to_csv(OUT / "DESCRIPTIVE_ASSOCIATIONS.csv", index=False)
    _transitions(series, solved).to_csv(OUT / "ANSWERABILITY_TRANSITIONS.csv", index=False)
    _dataset_summaries(unit, contrasts).to_csv(OUT / "WORKING_DATASET_SUMMARIES.csv", index=False)
    primary = oulad_primary(releases, series)
    primary.to_csv(OUT / "OULAD_PRIMARY_22_PRESENTATIONS.csv", index=False)
    series_r, unit_r, summary = retention(series, releases)
    series_r.to_parquet(OUT / "SERIES_REQUIRED_CELL_RETENTION.parquet", index=False)
    unit_r.to_parquet(OUT / "UNIT_REQUIRED_CELL_RETENTION.parquet", index=False)
    summary.to_csv(OUT / "RETENTION_DIAGNOSTIC_SUMMARY.csv", index=False)
    print("oulad both", int(primary.both_solved_verified.sum()), "of", len(primary))
    print(releases.loc[releases.provenance == "sparse_completion", "completion_status"].value_counts().to_dict())
    print("contrasts primary", contrasts[(contrasts.k == 10) & (contrasts.grain == 1)].groupby("dataset").size().to_dict() if len(contrasts) else {})


if __name__ == "__main__":
    main()
