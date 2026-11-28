"""Re-attempt every unresolved release with the sparse exact model.

First pass 120 seconds. One uniform second pass at 600 seconds for jobs that
time out. No other time limit. One process, so large models are not stacked.
"""

from __future__ import annotations

import resource
import sqlite3
import time
import traceback

import numpy as np
import pandas as pd

from smallgroup.paths import WORK as ROOT

from smallgroup.pipeline.engine import _label, _tie_break
from smallgroup.protection.sparse_solver import cell_first, margin_first
from smallgroup.protection.reconstruct import integer_bounds

OUT = ROOT / "completion"
CELLS = ROOT / "tables" / "CROSS_DATASET_TABLE_CELLS.parquet"
_CELL_CACHE = None


def _load(dataset, unit, grain):
    global _CELL_CACHE
    if _CELL_CACHE is None:
        _CELL_CACHE = pd.read_parquet(CELLS)
    cells = _CELL_CACHE
    part = cells[(cells.dataset == dataset) & (cells.reporting_unit == str(unit)) & (cells.grain == int(grain))]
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
    return values, contributors, bins, cats


def _verify(values, suppressed, row_rel, col_rel, primary, bins, cats):
    rows = []
    unique = 0
    for i, j in zip(*np.where(primary)):
        lo, hi = integer_bounds(values, suppressed, row_rel, col_rel, (int(i), int(j)))
        status = "UNIQUE" if lo == hi else "NONUNIQUE"
        unique += int(lo == hi)
        rows.append({
            "time_bin_index": bins[i],
            "category": cats[j],
            "min_value": lo,
            "max_value": hi,
            "cell_status": status,
        })
    return unique == 0, rows


def _one(job, time_limit):
    values, contributors, bins, cats = _load(job.dataset, job.reporting_unit, job.grain)
    primary = (contributors > 0) & (contributors < int(job.k))
    fn = margin_first if job.policy == "margin_first" else cell_first
    started = time.perf_counter()
    suppressed, row_rel, col_rel, info = fn(values, primary, time_limit=time_limit)
    elapsed = time.perf_counter() - started
    extra = int(info.get("extra", 0))
    margins = int(info.get("margins_withheld", 0))
    raw = str(info.get("status", "solved"))
    verified, cells = _verify(values, suppressed, row_rel, col_rel, primary, bins, cats) if raw != "no_primary" else (True, [])
    if raw == "no_primary":
        status = "SOLVED_VERIFIED_120" if time_limit == 120 else "SOLVED_VERIFIED_600"
    elif not verified:
        status = "VERIFICATION_FAILED"
    else:
        status = "SOLVED_VERIFIED_120" if time_limit == 120 else "SOLVED_VERIFIED_600"
    if job.policy == "margin_first":
        obj1, obj2 = margins, extra
    else:
        obj1, obj2 = extra, margins
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    release = {
        "dataset": job.dataset,
        "reporting_unit": str(job.reporting_unit),
        "grain": int(job.grain),
        "k": int(job.k),
        "policy": job.policy,
        "status": status,
        "raw_status": raw,
        "n_time_bins": int(values.shape[0]),
        "n_categories": int(values.shape[1]),
        "n_cells": int(values.size),
        "n_primary": int(primary.sum()),
        "n_extra_hidden": extra,
        "n_totals_withheld": margins,
        "analytic_visibility": float((~suppressed).sum() / values.size),
        "objective_1_value": obj1,
        "objective_2_value": obj2,
        "tie_break_value": _tie_break(suppressed, primary),
        "runtime_seconds": elapsed,
        "time_limit_seconds": time_limit,
        "matrix_shape": str(info.get("matrix_shape")),
        "nnz": info.get("nnz"),
        "peak_rss_bytes": int(peak),
        "provenance": "sparse_completion",
    }
    series = []
    for j, cat in enumerate(cats):
        printed = int((~suppressed[:, j]).sum())
        series.append({
            "dataset": job.dataset,
            "reporting_unit": str(job.reporting_unit),
            "grain": int(job.grain),
            "k": int(job.k),
            "policy": job.policy,
            "category": cat,
            "n_required_cells": int(values.shape[0]),
            "n_printed_required_cells": printed,
            "selected_release_label": _label(values.shape[0], printed),
            "provenance": "sparse_completion",
        })
    mask = []
    for i, b in enumerate(bins):
        for j, cat in enumerate(cats):
            mask.append({
                "dataset": job.dataset,
                "reporting_unit": str(job.reporting_unit),
                "grain": int(job.grain),
                "k": int(job.k),
                "policy": job.policy,
                "time_bin_index": b,
                "category": cat,
                "suppressed": int(suppressed[i, j]),
                "primary_suppressed": int(primary[i, j]),
                "row_total_released": int(row_rel[i]),
                "column_total_released": int(col_rel[j]),
            })
    for cell in cells:
        cell.update({
            "dataset": job.dataset,
            "reporting_unit": str(job.reporting_unit),
            "grain": int(job.grain),
            "k": int(job.k),
            "policy": job.policy,
        })
    return release, series, mask, cells


def _priority(frame: pd.DataFrame) -> pd.DataFrame:
    def rank(row):
        if row.dataset == "OULAD" and int(row.k) == 10 and int(row.grain) == 1:
            return 0
        if row.dataset == "OULAD":
            return 1
        if row.dataset == "ASSISTments2012_2013":
            return 2
        return 3
    out = frame.copy()
    out["rank"] = out.apply(rank, axis=1)
    return out.sort_values(["rank", "n_cells", "reporting_unit", "k", "policy"])


def _open_store(shard=0, nshards=1):
    name = "release_completion.sqlite" if nshards == 1 else f"release_completion_s{shard}.sqlite"
    conn = sqlite3.connect(OUT / name)
    conn.execute("""CREATE TABLE IF NOT EXISTS release_row (
        dataset TEXT, reporting_unit TEXT, grain INT, k INT, policy TEXT,
        status TEXT, payload TEXT,
        PRIMARY KEY (dataset, reporting_unit, grain, k, policy))""")
    for name in ("series_row", "mask_row", "verify_row"):
        conn.execute(f"CREATE TABLE IF NOT EXISTS {name} (payload TEXT)")
    conn.commit()
    return conn


def _persist(conn, release, series, mask, cells):
    import json
    conn.execute(
        "INSERT OR REPLACE INTO release_row VALUES (?,?,?,?,?,?,?)",
        (release["dataset"], str(release["reporting_unit"]), int(release["grain"]), int(release["k"]), release["policy"], release["status"], json.dumps(release, default=str)),
    )
    for row in series:
        conn.execute("INSERT INTO series_row VALUES (?)", (json.dumps(row, default=str),))
    for row in mask:
        conn.execute("INSERT INTO mask_row VALUES (?)", (json.dumps(row, default=str),))
    for row in cells:
        conn.execute("INSERT INTO verify_row VALUES (?)", (json.dumps(row, default=str),))
    conn.commit()


def _export(conn):
    import json
    releases = [json.loads(r[0]) for r in conn.execute("SELECT payload FROM release_row")]
    # Keep the pre-restart summary rows that have no sqlite payload yet.
    csv_path = OUT / "release_completion_checkpoint.csv"
    if csv_path.exists():
        prev = pd.read_csv(csv_path)
        have = {(r["dataset"], str(r["reporting_unit"]), int(r["grain"]), int(r["k"]), r["policy"]) for r in releases}
        for rec in prev.to_dict("records"):
            key = (rec["dataset"], str(rec["reporting_unit"]), int(rec["grain"]), int(rec["k"]), rec["policy"])
            if key not in have:
                releases.append(rec)
    pd.DataFrame(releases).to_parquet(OUT / "RELEASE_COMPLETION_RESULTS.parquet", index=False)
    pd.DataFrame(releases).to_csv(csv_path, index=False)
    for table, dest in (
        ("verify_row", "RELEASE_COMPLETION_VERIFICATION.parquet"),
        ("series_row", "RELEASE_COMPLETION_SERIES.parquet"),
        ("mask_row", "RELEASE_COMPLETION_MASKS.parquet"),
    ):
        rows = [json.loads(r[0]) for r in conn.execute(f"SELECT payload FROM {table}")]
        pd.DataFrame(rows).to_parquet(OUT / dest, index=False)
    print(pd.DataFrame(releases).status.value_counts().to_dict() if releases else {}, flush=True)


def _done_keys():
    done = set()
    csv_path = OUT / "release_completion_checkpoint.csv"
    if csv_path.exists():
        prev = pd.read_csv(csv_path)
        done |= set(zip(prev.dataset, prev.reporting_unit.astype(str), prev.grain.astype(int), prev.k.astype(int), prev.policy))
    for path in OUT.glob("release_completion*.sqlite"):
        conn = sqlite3.connect(path)
        try:
            done |= {tuple(r) for r in conn.execute("SELECT dataset, reporting_unit, grain, k, policy FROM release_row")}
        except sqlite3.OperationalError:
            pass
        conn.close()
    return done


def main():
    import os
    shard = int(os.environ.get("SMALLGROUP_SHARD", "0"))
    nshards = int(os.environ.get("SMALLGROUP_NSHARDS", "1"))
    registry = pd.read_csv(OUT / "INCOMPLETE_JOB_REGISTRY.csv")
    jobs = _priority(registry[registry.stage == "release_solve"].copy()).reset_index(drop=True)
    done = _done_keys()
    pending_index = [i for i, job in enumerate(jobs.itertuples(index=False)) if (job.dataset, str(job.reporting_unit), int(job.grain), int(job.k), job.policy) not in done]
    mine = [i for pos, i in enumerate(pending_index) if pos % nshards == shard]
    conn = _open_store(shard, nshards)
    jobs_by_pos = jobs.iloc[mine]
    print("shard", shard, "of", nshards, "pending", len(mine), "already", len(done), "threads", os.environ.get("SMALLGROUP_THREADS", "4"), flush=True)
    for job in jobs_by_pos.itertuples(index=False):
        for limit in (120, 600):
            try:
                release, series, mask, cells = _one(job, limit)
            except TimeoutError as exc:
                if limit == 120:
                    print("timeout 120", job.dataset, job.reporting_unit, job.policy, job.k, job.grain, flush=True)
                    continue
                release = {
                    "dataset": job.dataset, "reporting_unit": str(job.reporting_unit), "grain": int(job.grain),
                    "k": int(job.k), "policy": job.policy, "status": "UNRESOLVED_600_TIMEOUT",
                    "raw_status": "timeout", "n_cells": job.n_cells, "n_primary": job.n_primary,
                    "runtime_seconds": 600, "time_limit_seconds": 600, "solver_message": str(exc)[:300],
                    "provenance": "sparse_completion",
                }
                series, mask, cells = [], [], []
            except Exception as exc:  # noqa: BLE001
                release = {
                    "dataset": job.dataset, "reporting_unit": str(job.reporting_unit), "grain": int(job.grain),
                    "k": int(job.k), "policy": job.policy, "status": "UNRESOLVED_SOLVER_ERROR",
                    "raw_status": "error", "n_cells": job.n_cells, "n_primary": job.n_primary,
                    "runtime_seconds": None, "time_limit_seconds": limit,
                    "solver_message": f"{type(exc).__name__}: {exc}"[:300],
                    "provenance": "sparse_completion",
                }
                series, mask, cells = [], [], []
                traceback.print_exc()
            _persist(conn, release, series, mask, cells)
            print(release["status"], "shard", shard, job.dataset, job.reporting_unit, job.policy, "k", job.k, "g", job.grain, "cells", job.n_cells, flush=True)
            break
    if nshards == 1:
        _export(conn)
    else:
        print("shard", shard, "stored", conn.execute("SELECT COUNT(*) FROM release_row").fetchone()[0], flush=True)


if __name__ == "__main__":
    main()
