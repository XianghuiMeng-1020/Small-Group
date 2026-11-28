"""Aggregate solved releases into the headline result tables.

Reads the solved releases under WORK/solve and WORK/completion and writes five
CSV tables plus a SHA-256 manifest. No new suppression problem is solved here.
Incomplete OULAD common-core pairs are not reported as a 22-presentation mean.

Run: python -m smallgroup.pipeline.aggregate_results [--out DIR]
"""
from __future__ import annotations

import hashlib
import sqlite3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from smallgroup.paths import WORK as ROOT
OUT = ROOT / "final_evidence"
G3 = ROOT / "solve"
G3B = ROOT / "completion"
KEYS = ["dataset", "reporting_unit", "grain", "k", "policy"]
SOLVED = {
    "SOLVED_VERIFIED",
    "PRIMARY_SUFFICIENT",
    "NO_PRIMARY",
    "SOLVED_VERIFIED_120",
    "SOLVED_VERIFIED_600",
    "SOLVED_VERIFIED_REPAIR",
    "SOLVED_VERIFIED_1800",
}
POSTHOC = (
    "Secondary post-hoc diagnostic added after inspection of the primary results."
)


def _norm_release(frame: pd.DataFrame, status_col: str, provenance: str) -> pd.DataFrame:
    out = frame.copy()
    out["reporting_unit"] = out.reporting_unit.astype(str)
    out["grain"] = out.grain.astype(int)
    out["k"] = out.k.astype(int)
    out["solver_status"] = out[status_col].astype(str)
    if "n_primary_cells" not in out.columns and "n_primary" in out.columns:
        out["n_primary_cells"] = out["n_primary"]
    if "n_additional_hidden_cells" not in out.columns and "n_extra_hidden" in out.columns:
        out["n_additional_hidden_cells"] = out["n_extra_hidden"]
    out["provenance"] = provenance
    keep = KEYS + [
        "solver_status", "analytic_visibility", "n_cells", "n_primary_cells",
        "n_additional_hidden_cells", "n_totals_withheld", "provenance",
    ]
    for col in keep:
        if col not in out.columns:
            out[col] = np.nan
    return out[keep]


def _overlay(base: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    if extra is None or extra.empty:
        return base
    hit = extra[KEYS].drop_duplicates().assign(_hit=1)
    kept = base.merge(hit, on=KEYS, how="left")
    kept = kept[kept._hit.isna()].drop(columns="_hit")
    return pd.concat([kept, extra], ignore_index=True, sort=False)


def load_releases() -> pd.DataFrame:
    base = _norm_release(pd.read_parquet(G3 / "COMMON_RELEASE_RESULTS.parquet"), "solver_status", "initial_solve")
    comp = _norm_release(pd.read_parquet(G3B / "RELEASE_COMPLETION_RESULTS.parquet"), "status", "completion")
    # Provenance distinguishes the two completion time limits without changing status.
    status = pd.read_parquet(G3B / "RELEASE_COMPLETION_RESULTS.parquet", columns=KEYS + ["status"])
    status["reporting_unit"] = status.reporting_unit.astype(str)
    comp = comp.drop(columns="provenance").merge(status[KEYS + ["status"]], on=KEYS, how="left")
    comp["provenance"] = np.where(comp["status"].eq("SOLVED_VERIFIED_120"), "completion_120", np.where(comp["status"].eq("SOLVED_VERIFIED_600"), "completion_600", "completion"))
    comp = comp.drop(columns="status")
    merged = _overlay(base, comp)
    repair = G3B / "ASSIST_REPAIR_RELEASES.parquet"
    if repair.exists():
        rep = _norm_release(pd.read_parquet(repair), "status", "exact_shortcut")
        merged = _overlay(merged, rep)
    for path in sorted(G3B.glob("PRIMARY_OULAD_1800_s*.parquet")):
        if "SERIES" in path.name or "MASK" in path.name or "VERIFY" in path.name:
            continue
        prim = _norm_release(pd.read_parquet(path), "status", "highs_1800")
        merged = _overlay(merged, prim)
    merged = merged.drop_duplicates(KEYS, keep="last")
    return merged


def _norm_series(frame: pd.DataFrame, provenance: str) -> pd.DataFrame:
    out = frame.copy()
    out["reporting_unit"] = out.reporting_unit.astype(str)
    out["grain"] = out.grain.astype(int)
    out["k"] = out.k.astype(int)
    out["provenance"] = provenance
    if "face_status" not in out.columns:
        out["face_status"] = np.nan
    keep = KEYS + ["category", "n_required_cells", "n_printed_required_cells", "selected_release_label", "face_status", "provenance"]
    return out[keep]


def load_series() -> pd.DataFrame:
    base = _norm_series(pd.read_parquet(G3 / "SERIES_ANSWERABILITY_SELECTED.parquet"), "initial_solve")
    comp_path = G3B / "RELEASE_COMPLETION_SERIES.parquet"
    merged = base
    if comp_path.exists():
        merged = _overlay(merged, _norm_series(pd.read_parquet(comp_path), "completion"))
    repair = G3B / "ASSIST_REPAIR_SERIES.parquet"
    if repair.exists():
        merged = _overlay(merged, _norm_series(pd.read_parquet(repair), "exact_shortcut"))
    for path in sorted(G3B.glob("PRIMARY_OULAD_1800_SERIES_s*.parquet")):
        merged = _overlay(merged, _norm_series(pd.read_parquet(path), "highs_1800"))
    face_db = G3B / "face_v2.sqlite"
    if face_db.exists():
        conn = sqlite3.connect(face_db)
        face = pd.read_sql("SELECT dataset, reporting_unit, grain, k, policy, category, series_status FROM face_series", conn)
        conn.close()
        if len(face):
            face["reporting_unit"] = face.reporting_unit.astype(str)
            face["grain"] = face.grain.astype(int)
            face["k"] = face.k.astype(int)
            merged = merged.merge(face, on=KEYS + ["category"], how="left")
            merged["face_status"] = np.where(merged.series_status.notna(), merged.series_status, merged.face_status)
            merged = merged.drop(columns="series_status")
    return merged.drop_duplicates(KEYS + ["category"], keep="last")


def eligible() -> pd.DataFrame:
    idx = pd.read_csv(ROOT / "tables" / "CROSS_DATASET_TABLE_INDEX.csv")
    idx = idx[idx.eligible_for_analysis].copy()
    idx["reporting_unit"] = idx.reporting_unit.astype(str)
    idx["grain"] = idx.grain.astype(int)
    return idx


def paired(releases: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    solved = releases[releases.solver_status.isin(SOLVED) & releases.analytic_visibility.notna()].copy()
    have = series[KEYS].drop_duplicates()
    solved = solved.merge(have, on=KEYS)
    vis = solved.pivot_table(index=["dataset", "reporting_unit", "grain", "k"], columns="policy", values="analytic_visibility", aggfunc="first")
    if "margin_first" not in vis.columns or "cell_first" not in vis.columns:
        return pd.DataFrame()
    vis = vis.dropna().reset_index().rename(columns={"margin_first": "V_margin", "cell_first": "V_cell"})
    rows = []
    part = series.merge(solved[KEYS], on=KEYS)
    for key, g in part.groupby(["dataset", "reporting_unit", "grain", "k", "policy"], sort=False):
        n = len(g)
        counts = g.selected_release_label.value_counts()
        rows.append({
            "dataset": key[0], "reporting_unit": key[1], "grain": int(key[2]), "k": int(key[3]), "policy": key[4],
            "prop_answerable": counts.get("ANSWERABLE", 0) / n,
            "prop_partial": counts.get("PARTIAL", 0) / n,
            "prop_unanswerable": counts.get("UNANSWERABLE", 0) / n,
            "n_series": n,
        })
    unit = pd.DataFrame(rows)
    wide = unit.pivot_table(index=["dataset", "reporting_unit", "grain", "k"], columns="policy", values="prop_answerable", aggfunc="first")
    wide = wide.rename(columns={"margin_first": "A_margin", "cell_first": "A_cell"}).reset_index()
    partial = unit.pivot_table(index=["dataset", "reporting_unit", "grain", "k"], columns="policy", values="prop_partial", aggfunc="first")
    partial = partial.rename(columns={"margin_first": "P_margin", "cell_first": "P_cell"}).reset_index()
    unans = unit.pivot_table(index=["dataset", "reporting_unit", "grain", "k"], columns="policy", values="prop_unanswerable", aggfunc="first")
    unans = unans.rename(columns={"margin_first": "U_margin", "cell_first": "U_cell"}).reset_index()
    out = vis.merge(wide, on=["dataset", "reporting_unit", "grain", "k"]).merge(partial, on=["dataset", "reporting_unit", "grain", "k"]).merge(unans, on=["dataset", "reporting_unit", "grain", "k"])
    m = part[part.policy == "margin_first"][["dataset", "reporting_unit", "grain", "k", "category", "selected_release_label", "face_status"]]
    c = part[part.policy == "cell_first"][["dataset", "reporting_unit", "grain", "k", "category", "selected_release_label", "face_status"]]
    both = m.merge(c, on=["dataset", "reporting_unit", "grain", "k", "category"], suffixes=("_m", "_c"))
    both["changed"] = both.selected_release_label_m != both.selected_release_label_c
    both["both_invariant"] = both.face_status_m.fillna("").str.startswith("INVARIANT_") & both.face_status_c.fillna("").str.startswith("INVARIANT_")
    both["face_label_m"] = both.face_status_m.fillna("").str.replace("INVARIANT_", "", regex=False)
    both["face_label_c"] = both.face_status_c.fillna("").str.replace("INVARIANT_", "", regex=False)
    both["face_changed"] = both.both_invariant & (both.face_label_m != both.face_label_c)
    both["face_same"] = both.both_invariant & (both.face_label_m == both.face_label_c)
    g = both.groupby(["dataset", "reporting_unit", "grain", "k"], as_index=False).agg(
        n_label_changed=("changed", "sum"),
        n_series_paired=("changed", "size"),
        n_face_changed=("face_changed", "sum"),
        n_face_same=("face_same", "sum"),
        n_not_both_invariant=("both_invariant", lambda s: int((~s).sum())),
    )
    out = out.merge(g, on=["dataset", "reporting_unit", "grain", "k"], how="left")
    out["delta_V"] = out.V_cell - out.V_margin
    out["delta_A"] = out.A_cell - out.A_margin
    return out


def _mean(series):
    series = pd.to_numeric(series, errors="coerce").dropna()
    if series.empty:
        return np.nan
    return float(series.mean())


def _median(series):
    series = pd.to_numeric(series, errors="coerce").dropna()
    if series.empty:
        return np.nan
    return float(series.median())


def config_row(contrasts, dataset, k, grain, eligible_n, hide_incomplete_oulad_primary=False):
    g = contrasts[(contrasts.dataset == dataset) & (contrasts.k == k) & (contrasts.grain == grain)]
    paired_n = int(len(g))
    unresolved = int(eligible_n - paired_n)
    complete = paired_n == eligible_n and eligible_n > 0
    row = {
        "dataset": dataset, "k": k, "grain": grain,
        "eligible_n": eligible_n, "paired_solved_n": paired_n, "unresolved_n": unresolved,
        "dataset_level_mean_reported": complete,
    }
    metrics = {
        "mean_V_margin": _mean(g.V_margin), "median_V_margin": _median(g.V_margin),
        "mean_V_cell": _mean(g.V_cell), "median_V_cell": _median(g.V_cell),
        "mean_A_margin": _mean(g.A_margin), "median_A_margin": _median(g.A_margin),
        "mean_A_cell": _mean(g.A_cell), "median_A_cell": _median(g.A_cell),
        "mean_P_margin": _mean(g.P_margin), "mean_P_cell": _mean(g.P_cell),
        "mean_U_margin": _mean(g.U_margin), "mean_U_cell": _mean(g.U_cell),
        "mean_delta_V": _mean(g.delta_V), "median_delta_V": _median(g.delta_V),
        "mean_delta_A": _mean(g.delta_A), "median_delta_A": _median(g.delta_A),
        "units_any_categorical_change": int((g.n_label_changed > 0).sum()) if len(g) else 0,
    }
    if hide_incomplete_oulad_primary and dataset == "OULAD" and k == 10 and grain == 1 and not complete:
        for key in metrics:
            if key != "units_any_categorical_change":
                metrics[key] = np.nan
        metrics["units_any_categorical_change"] = np.nan
        row["note"] = "OULAD common-core primary is computationally incomplete. Solved-pair means are not reported as the 22-presentation estimate."
    else:
        row["note"] = "" if complete else "Statistics describe solved pairs only. Denominators are eligible_n and paired_solved_n."
        row.update(metrics)
        return row
    row.update(metrics)
    return row


def retention_tables(series, contrasts):
    solved_pairs = contrasts[["dataset", "reporting_unit", "grain", "k"]].drop_duplicates()
    part = series.merge(solved_pairs, on=["dataset", "reporting_unit", "grain", "k"])
    part = part[part.selected_release_label.isin(["ANSWERABLE", "PARTIAL", "UNANSWERABLE"])]
    part["R"] = part.n_printed_required_cells / part.n_required_cells
    m = part[part.policy == "margin_first"]
    c = part[part.policy == "cell_first"]
    both = m.merge(c, on=["dataset", "reporting_unit", "grain", "k", "category"], suffixes=("_m", "_c"))
    both["delta_R"] = both.R_c - both.R_m
    both["same_label"] = both.selected_release_label_m == both.selected_release_label_c
    both["label_pair"] = both.selected_release_label_m + "→" + both.selected_release_label_c
    primary = both[(both.k == 10) & (both.grain == 1)]
    rows = []

    def add(dataset, subset, frame):
        if frame.empty:
            rows.append({"dataset": dataset, "subset": subset, "n_series": 0, "note": POSTHOC})
            return
        d = frame.delta_R
        rows.append({
            "dataset": dataset, "subset": subset, "n_series": int(len(frame)),
            "mean_delta_R": float(d.mean()), "median_delta_R": float(d.median()),
            "q1_delta_R": float(d.quantile(0.25)), "q3_delta_R": float(d.quantile(0.75)),
            "prop_delta_R_eq_0": float((d == 0).mean()), "prop_delta_R_gt_0": float((d > 0).mean()),
            "note": POSTHOC + (" Solved OULAD pairs only; not a 22-presentation mean." if dataset == "OULAD" else ""),
        })

    for dataset, g in primary.groupby("dataset"):
        add(dataset, "k10_grain1_paired_series", g)
        same = g[g.same_label]
        add(dataset, "k10_grain1_same_selected_label", same)
        for lab in ("ANSWERABLE", "PARTIAL", "UNANSWERABLE"):
            add(dataset, f"k10_grain1_{lab}_to_{lab}", g[g.label_pair == f"{lab}→{lab}"])
    assist = contrasts[(contrasts.dataset == "ASSISTments2012_2013") & (contrasts.k == 10) & (contrasts.grain == 1)]
    substantial = assist[assist.delta_V.abs() >= 0.05]
    same_units = substantial[substantial.n_label_changed.fillna(0) == 0][["reporting_unit"]]
    sub = primary[(primary.dataset == "ASSISTments2012_2013")].merge(same_units, on="reporting_unit")
    add("ASSISTments2012_2013", "k10_grain1_substantial_gap_same_selected_label", sub[sub.same_label])
    for lab in ("ANSWERABLE", "PARTIAL", "UNANSWERABLE"):
        add("ASSISTments2012_2013", f"substantial_gap_same_label_{lab}_to_{lab}", sub[sub.label_pair == f"{lab}→{lab}"])
    face_same = int(((substantial.n_label_changed.fillna(0) == 0) & (substantial.n_not_both_invariant.fillna(1) == 0) & (substantial.n_face_changed.fillna(1) == 0)).sum()) if len(substantial) else 0
    summary = {
        "substantial_units": int(len(substantial)),
        "same_selected_label_units": int((substantial.n_label_changed.fillna(0) == 0).sum()) if len(substantial) else 0,
        "face_invariant_same_label_units": face_same,
        "same_label_units_with_unresolved_face": int(((substantial.n_label_changed.fillna(0) == 0) & (substantial.n_not_both_invariant.fillna(1) > 0)).sum()) if len(substantial) else 0,
    }
    return pd.DataFrame(rows), summary, primary


def kdd_boundary(releases, series):
    cells = pd.read_parquet(ROOT / "tables" / "CROSS_DATASET_TABLE_CELLS.parquet")
    part = cells[(cells.dataset == "KDD2015") & (cells.grain == 1)]
    primary = (part.contributor_count > 0) & (part.contributor_count < 10)
    by_unit = part.assign(primary=primary).groupby("reporting_unit").primary.sum()
    rel = releases[(releases.dataset == "KDD2015") & (releases.k == 10) & (releases.grain == 1) & releases.solver_status.isin(SOLVED)]
    ser = series[(series.dataset == "KDD2015") & (series.k == 10) & (series.grain == 1)]
    return {
        "total_cells": int(len(part)),
        "primary_suppressed_cells": int(primary.sum()),
        "primary_suppressed_share": float(primary.mean()),
        "tables_with_zero_primary": int((by_unit == 0).sum()),
        "tables_with_at_least_one_primary": int((by_unit > 0).sum()),
        "complementary_hidden_margin": float(rel.loc[rel.policy == "margin_first", "n_additional_hidden_cells"].sum()),
        "complementary_hidden_cell": float(rel.loc[rel.policy == "cell_first", "n_additional_hidden_cells"].sum()),
        "margin_visibility_mean": _mean(rel.loc[rel.policy == "margin_first", "analytic_visibility"]),
        "cell_visibility_mean": _mean(rel.loc[rel.policy == "cell_first", "analytic_visibility"]),
        "series_n": int(ser.drop_duplicates(["reporting_unit", "policy", "category"]).shape[0] / 2 if len(ser) else 0),
    }


def enriched():
    rel = pd.read_csv(G3 / "oulad_enriched" / "OULAD_ENRICHED_RELEASES.csv")
    aq = pd.read_csv(G3 / "oulad_enriched" / "OULAD_ENRICHED_AQ_LABELS.csv")
    sub = rel[(rel.k == 10) & (rel.grain == 1)]
    rows = []
    for family in ("T1", "T2", "T3"):
        for policy in ("margin_first", "cell_first"):
            g = sub[(sub.table_family == family) & (sub.policy == policy)]
            rows.append({
                "block": "visibility", "family": family, "question": "", "policy": policy,
                "n": int(len(g)), "mean_visibility": float(g.cell_visibility.mean()),
                "answerable": np.nan, "partial": np.nan, "unanswerable": np.nan,
                "face_note": "",
            })
    a = aq[(aq.k == 10) & (aq.grain == 1)]
    for question in ("AQ1", "AQ2", "AQ3", "AQ4"):
        for policy in ("margin_first", "cell_first"):
            g = a[(a.question == question) & (a.policy == policy)]
            counts = g.selected_label.value_counts()
            variable = int(g.face_labels.astype(str).str.contains(r"\|").sum())
            rows.append({
                "block": "question", "family": "", "question": question, "policy": policy,
                "n": int(len(g)), "mean_visibility": np.nan,
                "answerable": int(counts.get("ANSWERABLE", 0)),
                "partial": int(counts.get("PARTIALLY ANSWERABLE", 0)),
                "unanswerable": int(counts.get("UNANSWERABLE", 0)),
                "face_note": "face_invariant" if variable == 0 else f"variable_faces={variable}",
            })
    # T2 gap on the two AQ2 label changes
    wide = a[a.policy == "margin_first"].merge(
        a[a.policy == "cell_first"],
        on=["code_module", "code_presentation", "question", "subgroup"],
        suffixes=("_m", "_c"),
    )
    changed = wide[(wide.question == "AQ2") & (wide.selected_label_m != wide.selected_label_c)]
    t2 = sub[sub.table == "T2"]
    t2w = t2[t2.policy == "margin_first"].merge(
        t2[t2.policy == "cell_first"],
        on=["code_module", "code_presentation"],
        suffixes=("_m", "_c"),
    )
    t2w["delta_V"] = t2w.cell_visibility_c - t2w.cell_visibility_m
    hit = changed.merge(t2w, on=["code_module", "code_presentation"], how="left")
    return pd.DataFrame(rows), hit


def hashes(paths):
    lines = []
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.name}")
    return "\n".join(lines) + "\n"


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    OUT = parser.parse_args().out
    OUT.mkdir(parents=True, exist_ok=True)
    releases = load_releases()
    series = load_series()
    idx = eligible()
    contrasts = paired(releases, series)
    elig = idx.groupby(["dataset", "grain"]).size().to_dict()
    primary_rows = []
    for dataset in ("ASSISTments2012_2013", "KDD2015", "OULAD"):
        primary_rows.append(config_row(contrasts, dataset, 10, 1, int(elig[(dataset, 1)]), hide_incomplete_oulad_primary=True))
    primary = pd.DataFrame(primary_rows)
    ret, face_summary, _ = retention_tables(series, contrasts)
    kdd = kdd_boundary(releases, series)
    kdd_c = contrasts[(contrasts.dataset == "KDD2015") & (contrasts.k == 10) & (contrasts.grain == 1)]
    kdd["selected_answerability_change_units"] = int((kdd_c.n_label_changed > 0).sum()) if len(kdd_c) else 0
    kdd["face_invariant_answerability_change_units"] = int((kdd_c.n_face_changed > 0).sum()) if len(kdd_c) else 0
    kdd["paired_units"] = int(len(kdd_c))
    assist_row = primary[primary.dataset == "ASSISTments2012_2013"].iloc[0]
    assist_face = {
        "eligible_n": int(assist_row.eligible_n),
        "paired_solved_n": int(assist_row.paired_solved_n),
        **face_summary,
    }
    # sensitivity
    thresh_rows = []
    grain_rows = []
    for dataset in ("ASSISTments2012_2013", "KDD2015", "OULAD"):
        for k in (3, 5, 10, 15, 20):
            thresh_rows.append(config_row(contrasts, dataset, k, 1, int(elig[(dataset, 1)])))
        for grain in (1, 2, 4):
            grain_rows.append(config_row(contrasts, dataset, 10, grain, int(elig[(dataset, grain)])))
    thresh = pd.DataFrame(thresh_rows)
    grains = pd.DataFrame(grain_rows)
    enr, aq2_hits = enriched()
    # unresolved inventory from release statuses at grain/k that are not solved
    rel_status = releases.copy()
    unresolved = rel_status[~rel_status.solver_status.isin(SOLVED)]
    oulad_primary_unresolved = unresolved[(unresolved.dataset == "OULAD") & (unresolved.k == 10) & (unresolved.grain == 1) & (unresolved.policy == "margin_first")]
    # write tables
    evid_rows = []
    for rec in primary.itertuples(index=False):
        evid_rows.append(rec._asdict())
    evid = pd.DataFrame(evid_rows)
    evid["block"] = "common_core_k10_grain1"
    evid["assist_face_substantial_units"] = np.nan
    evid["assist_face_same_selected_units"] = np.nan
    evid["assist_face_invariant_same_units"] = np.nan
    evid["assist_face_same_label_unresolved_units"] = np.nan
    evid.loc[evid.dataset == "ASSISTments2012_2013", "assist_face_substantial_units"] = assist_face["substantial_units"]
    evid.loc[evid.dataset == "ASSISTments2012_2013", "assist_face_same_selected_units"] = assist_face["same_selected_label_units"]
    evid.loc[evid.dataset == "ASSISTments2012_2013", "assist_face_invariant_same_units"] = assist_face["face_invariant_same_label_units"]
    evid.loc[evid.dataset == "ASSISTments2012_2013", "assist_face_same_label_unresolved_units"] = assist_face["same_label_units_with_unresolved_face"]
    for key, value in kdd.items():
        evid[f"kdd_{key}"] = np.nan
        evid.loc[evid.dataset == "KDD2015", f"kdd_{key}"] = value
    evid.to_csv(OUT / "PRIMARY_EVIDENCE.csv", index=False)
    thresh.to_csv(OUT / "THRESHOLD_SENSITIVITY.csv", index=False)
    grains.to_csv(OUT / "TIME_GRAIN_SENSITIVITY.csv", index=False)
    ret.to_csv(OUT / "REQUIRED_CELL_RETENTION.csv", index=False)
    enr.to_csv(OUT / "OULAD_ENRICHED_EVIDENCE.csv", index=False)
    files = [
        OUT / "PRIMARY_EVIDENCE.csv",
        OUT / "THRESHOLD_SENSITIVITY.csv",
        OUT / "TIME_GRAIN_SENSITIVITY.csv",
        OUT / "REQUIRED_CELL_RETENTION.csv",
        OUT / "OULAD_ENRICHED_EVIDENCE.csv",
    ]
    (OUT / "EVIDENCE_HASHES.txt").write_text(hashes(files))
    print(primary.to_string(index=False))
    print("ASSIST FACE", assist_face)
    print("KDD", kdd)
    print("OULAD unresolved margin k10 g1", oulad_primary_unresolved.reporting_unit.tolist())


if __name__ == "__main__":
    main()
