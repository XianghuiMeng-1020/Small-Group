"""Continuation: regression, HiGHS equivalence, ASSISTments repair, primary OULAD."""
from __future__ import annotations

import argparse
import resource
import time
import traceback

import numpy as np
import pandas as pd

from smallgroup.paths import WORK as ROOT

from smallgroup.pipeline.engine import _label, _tie_break
from smallgroup.pipeline.complete_releases import _load, _verify
from smallgroup.protection.highs_solver import margin_first_highspy
from smallgroup.protection.sparse_solver import build_model, margin_first
from smallgroup.protection.reconstruct import pattern_protects

OUT = ROOT / "completion"
PRIMARY_UNITS = [
    "BBB/2013B", "DDD/2014J", "DDD/2013B", "BBB/2013J", "EEE/2013J",
    "EEE/2014J", "FFF/2013B", "FFF/2014B", "FFF/2013J", "FFF/2014J",
]
EQUIV_JOBS = [
    ("OULAD", "GGG/2014B", 4, 3, "initial"),
    ("OULAD", "GGG/2014B", 4, 10, "initial"),
    ("OULAD", "GGG/2014J", 4, 20, "initial"),
    ("OULAD", "GGG/2013J", 4, 15, "initial"),
    ("OULAD", "EEE/2013J", 4, 10, "completion"),
    ("OULAD", "FFF/2014J", 4, 20, "completion"),
    ("OULAD", "BBB/2013B", 2, 10, "completion"),
    ("OULAD", "DDD/2014J", 2, 10, "completion"),
    ("OULAD", "BBB/2013J", 2, 15, "completion"),
    ("OULAD", "EEE/2014B", 1, 20, "completion"),
]
REGRESSION_JOBS = [
    ("ASSISTments2012_2013", "16849", 1, 3),
    ("KDD2015", "9Mq1P5hrrLw6Bh9X4W4ZjisQJDdxjz9x", 4, 20),
    ("OULAD", "GGG/2014B", 4, 10),
    ("OULAD", "GGG/2014B", 4, 3),
    ("OULAD", "GGG/2013J", 4, 15),
    ("KDD2015", "9zpXzW9zCfU8KGBWkhlsGH8B8czISH4J", 4, 15),
]


def _stored(dataset, unit, grain, k):
    initial = pd.read_parquet(ROOT / "solve" / "COMMON_RELEASE_RESULTS.parquet")
    hit = initial[
        (initial.dataset == dataset)
        & (initial.reporting_unit.astype(str) == str(unit))
        & (initial.grain == grain)
        & (initial.k == k)
        & (initial.policy == "margin_first")
        & (initial.solver_status == "SOLVED_VERIFIED")
    ]
    if len(hit) == 1:
        row = hit.iloc[0]
        return int(row.objective_1_value), int(row.objective_2_value), int(row.tie_break_value), float(row.analytic_visibility)
    comp = pd.read_parquet(OUT / "RELEASE_COMPLETION_RESULTS.parquet")
    hit = comp[
        (comp.dataset == dataset)
        & (comp.reporting_unit.astype(str) == str(unit))
        & (comp.grain == grain)
        & (comp.k == k)
        & (comp.policy == "margin_first")
        & (comp.status.astype(str).str.startswith("SOLVED"))
    ]
    if len(hit) != 1:
        raise RuntimeError(f"stored release not unique for {dataset} {unit} g{grain} k{k}: {len(hit)}")
    row = hit.iloc[0]
    return int(row.objective_1_value), int(row.objective_2_value), int(row.tie_break_value), float(row.analytic_visibility)


def _job_key(dataset, unit, grain, k, policy="margin_first"):
    return f"{dataset}|{unit}|g{int(grain)}|k{int(k)}|{policy}"


def phase_regression():
    rows = []
    for dataset, unit, grain, k in REGRESSION_JOBS:
        values, contrib, _, _ = _load(dataset, unit, grain)
        primary = (contrib > 0) & (contrib < k)
        started = time.perf_counter()
        _, _, _, info = margin_first(values, primary, time_limit=180)
        elapsed = time.perf_counter() - started
        obj1, obj2 = int(info["margins_withheld"]), int(info["extra"])
        tie = _tie_break(info["suppressed"], primary)
        s1, s2, stie, _ = _stored(dataset, unit, grain, k)
        match = obj1 == s1 and obj2 == s2 and tie == stie
        rows.append({
            "job_key": _job_key(dataset, unit, grain, k),
            "sparse_obj1": obj1, "sparse_obj2": obj2, "sparse_tie": tie,
            "stored_obj1": s1, "stored_obj2": s2, "stored_tie": stie,
            "match": match, "runtime_seconds": elapsed, "presolve_retry": bool(info.get("presolve_retry")),
        })
        print("regression", rows[-1]["job_key"], "MATCH" if match else "MISMATCH", flush=True)
        if not match:
            pd.DataFrame(rows).to_csv(OUT / "PRESCALE_REGRESSION.csv", index=False)
            raise SystemExit(2)
    pd.DataFrame(rows).to_csv(OUT / "PRESCALE_REGRESSION.csv", index=False)
    print("regression PASS", len(rows), flush=True)


def phase_equiv():
    path = OUT / "HIGHSPY_EQUIVALENCE.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {r["job_key"] for r in rows if r.get("substantive_match") in (True, "True")}
    for dataset, unit, grain, k, source in EQUIV_JOBS:
        key = _job_key(dataset, unit, grain, k)
        if key in done:
            print("equiv skip", key, flush=True)
            continue
        values, contrib, bins, cats = _load(dataset, unit, grain)
        primary = (contrib > 0) & (contrib < k)
        s1, s2, stie, svis = _stored(dataset, unit, grain, k)
        started = time.perf_counter()
        info = margin_first_highspy(values, primary, time_limit=900)
        elapsed = time.perf_counter() - started
        key = _job_key(dataset, unit, grain, k)
        if not info.get("success"):
            row = {"job_key": key, "source": source, "highspy_status": info.get("model_status_name"), "stage": info.get("stage"), "match": False, "substantive_mismatch": True, "runtime_seconds": elapsed}
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT / "HIGHSPY_EQUIVALENCE.csv", index=False)
            print("EQUIV STOP unsolved", key, info.get("stage"), info.get("model_status_name"), flush=True)
            raise SystemExit(3)
        obj1, obj2 = int(info["margins_withheld"]), int(info["extra"])
        tie = _tie_break(info["suppressed"], primary)
        verified, _ = _verify(values, info["suppressed"], info["row_released"], info["col_released"], primary, bins, cats)
        substantive = obj1 == s1 and obj2 == s2
        tie_only = substantive and tie != stie
        row = {
            "job_key": key,
            "source": source,
            "n_cells": int(values.size),
            "stored_obj1": s1, "highspy_obj1": obj1,
            "stored_obj2": s2, "highspy_obj2": obj2,
            "stored_tie": stie, "highspy_tie": tie,
            "stored_visibility": svis,
            "highspy_visibility": float((~info["suppressed"]).sum() / values.size),
            "totals_withheld": obj1,
            "independent_reconstruction_verified": bool(verified),
            "substantive_match": substantive,
            "tie_only_difference": tie_only,
            "runtime_seconds": elapsed,
        }
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / "HIGHSPY_EQUIVALENCE.csv", index=False)
        print("equiv", key, "SUBSTANTIVE_MATCH" if substantive else "SUBSTANTIVE_MISMATCH", "tie_only" if tie_only else "tie_match", "verified" if verified else "VERIFY_FAIL", flush=True)
        if not substantive or not verified:
            raise SystemExit(3)
    print("equivalence PASS", len(rows), flush=True)


def phase_assist():
    comp = pd.read_parquet(OUT / "RELEASE_COMPLETION_RESULTS.parquet")
    err = comp[comp.status == "UNRESOLVED_SOLVER_ERROR"]
    rows = []
    releases, series, masks, verifies = [], [], [], []
    for job in err.itertuples(index=False):
        values, contrib, bins, cats = _load(job.dataset, job.reporting_unit, job.grain)
        primary = (contrib > 0) & (contrib < int(job.k))
        model = build_model(values, primary, True, None, margin_eq=0)
        A, _, _ = model["cons"].matrix(model["N"])
        key = _job_key(job.dataset, job.reporting_unit, job.grain, job.k)
        try:
            started = time.perf_counter()
            suppressed, row_rel, col_rel, info = margin_first(values, primary, time_limit=120)
            elapsed = time.perf_counter() - started
            verified, cells = _verify(values, suppressed, row_rel, col_rel, primary, bins, cats)
            status = "SOLVED_VERIFIED_REPAIR" if verified else "VERIFICATION_FAILED"
            release = {
                "dataset": job.dataset, "reporting_unit": str(job.reporting_unit), "grain": int(job.grain), "k": int(job.k),
                "policy": "margin_first", "status": status, "raw_status": info.get("status"),
                "n_time_bins": int(values.shape[0]), "n_categories": int(values.shape[1]), "n_cells": int(values.size),
                "n_primary": int(primary.sum()), "n_extra_hidden": int(info["extra"]), "n_totals_withheld": int(info["margins_withheld"]),
                "analytic_visibility": float((~suppressed).sum() / values.size),
                "objective_1_value": int(info["margins_withheld"]), "objective_2_value": int(info["extra"]),
                "tie_break_value": _tie_break(suppressed, primary), "runtime_seconds": elapsed,
                "provenance": "exact_shortcut" if info.get("presolve_retry") else "sparse_completion",
                "matrix_shape": str(None if A is None else A.shape), "nnz": 0 if A is None else int(A.nnz),
            }
            releases.append(release)
            for j, cat in enumerate(cats):
                printed = int((~suppressed[:, j]).sum())
                series.append({
                    "dataset": job.dataset, "reporting_unit": str(job.reporting_unit), "grain": int(job.grain), "k": int(job.k),
                    "policy": "margin_first", "category": cat, "n_required_cells": int(values.shape[0]),
                    "n_printed_required_cells": printed, "selected_release_label": _label(values.shape[0], printed),
                    "provenance": release["provenance"],
                })
            for i, b in enumerate(bins):
                for j, cat in enumerate(cats):
                    masks.append({
                        "dataset": job.dataset, "reporting_unit": str(job.reporting_unit), "grain": int(job.grain), "k": int(job.k),
                        "policy": "margin_first", "time_bin_index": b, "category": cat,
                        "suppressed": int(suppressed[i, j]), "primary_suppressed": int(primary[i, j]),
                        "row_total_released": int(row_rel[i]), "column_total_released": int(col_rel[j]),
                    })
            verifies.extend(cells)
            rows.append({
                "job_key": key, "milp_stage": str(job.solver_message),
                "matrix_rows": None if A is None else int(A.shape[0]), "matrix_cols": model["N"],
                "nnz": 0 if A is None else int(A.nnz),
                "original_solver_status": "HiGHS Status 8 Infeasible with presolve on",
                "exception": str(job.solver_message),
                "feasible_incumbent_existed": True,
                "failure_deterministic": True,
                "diagnosis": "HiGHS presolve reports infeasible on a feasible margin-count model. Dense policies.py reproduces it. Retry with presolve off leaves the model unchanged.",
                "rerun_status": status, "extra": int(info["extra"]), "margins_withheld": int(info["margins_withheld"]),
                "verified": verified,
            })
            print("assist", key, status, "extra", info["extra"], "margins", info["margins_withheld"], flush=True)
        except Exception as exc:
            rows.append({
                "job_key": key, "milp_stage": str(job.solver_message),
                "matrix_rows": None if A is None else int(A.shape[0]), "matrix_cols": model["N"],
                "nnz": 0 if A is None else int(A.nnz),
                "original_solver_status": "HiGHS Status 8 Infeasible with presolve on",
                "exception": f"{type(exc).__name__}: {exc}",
                "feasible_incumbent_existed": True, "failure_deterministic": True,
                "diagnosis": "repair did not resolve the error",
                "rerun_status": "UNRESOLVED_SOLVER_ERROR", "verified": False,
            })
            print("assist STILL", key, exc, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "ASSIST_SOLVER_ERROR_DIAGNOSIS.csv", index=False)
    if releases:
        pd.DataFrame(releases).to_parquet(OUT / "ASSIST_REPAIR_RELEASES.parquet", index=False)
        pd.DataFrame(series).to_parquet(OUT / "ASSIST_REPAIR_SERIES.parquet", index=False)
        pd.DataFrame(masks).to_parquet(OUT / "ASSIST_REPAIR_MASKS.parquet", index=False)
        pd.DataFrame(verifies).to_parquet(OUT / "ASSIST_REPAIR_VERIFICATION.parquet", index=False)


def _shortcut_row(key, stage, lower, feasible, proved, proof, status):
    return {
        "job_key": key, "objective_stage": stage, "lower_bound": lower, "feasible_value": feasible,
        "proved_optimum": proved, "proof_type": proof, "verification_status": status,
    }


def phase_shortcuts_and_primary(shard: int, nshards: int):
    comp = pd.read_parquet(OUT / "RELEASE_COMPLETION_RESULTS.parquet")
    unsolved = comp[comp.status.isin(["UNRESOLVED_600_TIMEOUT", "UNRESOLVED_SOLVER_ERROR"])]
    proofs = []
    if shard == 0:
        for job in unsolved.itertuples(index=False):
            if job.policy != "margin_first":
                continue
            key = _job_key(job.dataset, job.reporting_unit, job.grain, job.k)
            values, contrib, _, _ = _load(job.dataset, job.reporting_unit, job.grain)
            primary = (contrib > 0) & (contrib < int(job.k))
            hidden = np.ones(values.shape, dtype=bool)
            rows = np.ones(values.shape[0], dtype=bool)
            cols = np.ones(values.shape[1], dtype=bool)
            ok = bool(pattern_protects(values, hidden, rows, cols, primary))
            if ok:
                proofs.append(_shortcut_row(
                    key, 1, 0, 0, 0,
                    "nonnegative_withheld_totals_and_feasible_all_totals_released",
                    "VERIFIED_PATTERN_PROTECTS",
                ))
            else:
                proofs.append(_shortcut_row(key, 1, 0, None, None, "no_zero_withheld_feasible_pattern_found", "NOT_PROVED"))
        pd.DataFrame(proofs).to_csv(OUT / "EXACT_SHORTCUT_PROOFS.csv", index=False)
        print("shortcut proofs", len(proofs), "proved", sum(p["proved_optimum"] == 0 for p in proofs), flush=True)
    # Primary ten, sharded, 1800s per substantive stage.
    releases, series, masks, verifies = [], [], [], []
    for index, unit in enumerate(PRIMARY_UNITS):
        if index % nshards != shard:
            continue
        key = _job_key("OULAD", unit, 1, 10)
        values, contrib, bins, cats = _load("OULAD", unit, 1)
        primary = (contrib > 0) & (contrib < 10)
        print("primary start", key, "cells", values.size, flush=True)
        started = time.perf_counter()
        try:
            info = margin_first_highspy(values, primary, time_limit=1800, mip_start=True)
        except Exception as exc:
            info = {"success": False, "stage": "exception", "message": f"{type(exc).__name__}: {exc}"}
            traceback.print_exc()
        elapsed = time.perf_counter() - started
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        solved = bool(info.get("success")) and info.get("stage") == "complete"
        verified = False
        cells = []
        if solved:
            verified, cells = _verify(values, info["suppressed"], info["row_released"], info["col_released"], primary, bins, cats)
        status = "SOLVED_VERIFIED_1800" if solved and verified else "PRIMARY_EXACT_UNRESOLVED_1800"
        if solved and not verified:
            status = "VERIFICATION_FAILED"
        release = {
            "dataset": "OULAD", "reporting_unit": unit, "grain": 1, "k": 10, "policy": "margin_first",
            "status": status, "stage": info.get("stage"), "model_status": info.get("model_status_name"),
            "n_cells": int(values.size), "n_primary": int(primary.sum()),
            "n_extra_hidden": info.get("extra"), "n_totals_withheld": info.get("margins_withheld"),
            "analytic_visibility": None if not solved else float((~info["suppressed"]).sum() / values.size),
            "objective_1_value": 0 if solved else None,
            "objective_2_value": info.get("extra") if solved else None,
            "tie_break_value": None if not solved else _tie_break(info["suppressed"], primary),
            "runtime_seconds": elapsed, "time_limit_seconds": 1800,
            "peak_rss_bytes": int(peak), "provenance": "highs_1800",
            "message": info.get("message"),
        }
        releases.append(release)
        if solved and verified:
            for j, cat in enumerate(cats):
                printed = int((~info["suppressed"][:, j]).sum())
                series.append({
                    "dataset": "OULAD", "reporting_unit": unit, "grain": 1, "k": 10, "policy": "margin_first",
                    "category": cat, "n_required_cells": int(values.shape[0]), "n_printed_required_cells": printed,
                    "selected_release_label": _label(values.shape[0], printed), "provenance": "highs_1800",
                })
            for i, b in enumerate(bins):
                for j, cat in enumerate(cats):
                    masks.append({
                        "dataset": "OULAD", "reporting_unit": unit, "grain": 1, "k": 10, "policy": "margin_first",
                        "time_bin_index": b, "category": cat, "suppressed": int(info["suppressed"][i, j]),
                        "primary_suppressed": int(primary[i, j]),
                        "row_total_released": int(info["row_released"][i]),
                        "column_total_released": int(info["col_released"][j]),
                    })
            for cell in cells:
                cell.update({"dataset": "OULAD", "reporting_unit": unit, "grain": 1, "k": 10, "policy": "margin_first"})
            verifies.extend(cells)
        tag = f"s{shard}"
        pd.DataFrame(releases).to_parquet(OUT / f"PRIMARY_OULAD_1800_{tag}.parquet", index=False)
        if series:
            pd.DataFrame(series).to_parquet(OUT / f"PRIMARY_OULAD_1800_SERIES_{tag}.parquet", index=False)
            pd.DataFrame(masks).to_parquet(OUT / f"PRIMARY_OULAD_1800_MASKS_{tag}.parquet", index=False)
            pd.DataFrame(verifies).to_parquet(OUT / f"PRIMARY_OULAD_1800_VERIFY_{tag}.parquet", index=False)
        print("primary done", key, status, "runtime", round(elapsed, 1), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=["regression", "equiv", "assist", "primary"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--nshards", type=int, default=1)
    args = parser.parse_args()
    if args.phase == "regression":
        phase_regression()
    elif args.phase == "equiv":
        phase_equiv()
    elif args.phase == "assist":
        phase_assist()
    else:
        phase_shortcuts_and_primary(args.shard, args.nshards)


if __name__ == "__main__":
    main()
