"""Headline optimal-face audit: ASSISTments k=10 grain=1, including repaired releases."""
from __future__ import annotations

import sqlite3
import time

import pandas as pd

from smallgroup.paths import WORK as ROOT

from smallgroup.pipeline.completion_face import align, bound_series, db, load_mask, load_values, screen

OUT = ROOT / "completion"
CK = sqlite3.connect(ROOT / "solve" / "checkpoint.sqlite")


def pending_tables():
    ser = pd.read_parquet(ROOT / "solve" / "SERIES_ANSWERABILITY_SELECTED.parquet")
    rel = pd.read_parquet(ROOT / "solve" / "COMMON_RELEASE_RESULTS.parquet")
    p = ser[
        (ser.dataset == "ASSISTments2012_2013")
        & (ser.k == 10)
        & (ser.grain == 1)
        & (ser.face_status.isin(["PENDING_SERIES_BOUNDS", "UNRESOLVED_TIME_LIMIT"]))
    ]
    keys = ["dataset", "reporting_unit", "grain", "k", "policy"]
    tables = p[keys].drop_duplicates()
    facts = rel[keys + ["n_additional_hidden_cells", "n_totals_withheld", "face_status"]]
    return tables.merge(facts, on=keys, how="left")


def repaired_tables():
    path = OUT / "ASSIST_REPAIR_RELEASES.parquet"
    if not path.exists():
        return []
    rel = pd.read_parquet(path)
    masks = pd.read_parquet(OUT / "ASSIST_REPAIR_MASKS.parquet")
    jobs = []
    for row in rel.itertuples(index=False):
        if int(row.k) != 10 or int(row.grain) != 1:
            continue
        part = masks[
            (masks.reporting_unit.astype(str) == str(row.reporting_unit))
            & (masks.k == row.k)
            & (masks.grain == row.grain)
            & (masks.policy == row.policy)
        ]
        jobs.append((row, part))
    return jobs


def main():
    conn = db()
    jobs = pending_tables()
    print("headline pending tables", len(jobs), flush=True)
    done = {tuple(r) for r in conn.execute("SELECT dataset, reporting_unit, grain, k, policy FROM face_table")}
    for job in jobs.itertuples(index=False):
        key = (job.dataset, str(job.reporting_unit), int(job.grain), int(job.k), job.policy)
        if key in done:
            continue
        extra = int(job.n_additional_hidden_cells or 0)
        margins = int(job.n_totals_withheld or 0)
        values, contributors, bins, cats = load_values(job.dataset, job.reporting_unit, job.grain)
        primary = (contributors > 0) & (contributors < int(job.k))
        mask = load_mask(*key)
        if not mask:
            print("missing mask", key, flush=True)
            continue
        suppressed = align(values.shape, bins, cats, mask)
        started = time.perf_counter()
        status, hamming, message = screen(values, primary, suppressed, extra, margins, 120)
        runtime = time.perf_counter() - started
        conn.execute(
            "INSERT OR REPLACE INTO face_table VALUES (?,?,?,?,?,?,?,?,?,?)",
            (*key, status, hamming, message, runtime, 120),
        )
        if status in ("ANALYTIC_FACE_MULTIPLE", "ANALYTIC_FACE_SINGLETON", "ANALYTIC_MASK_FIXED_PRIMARY_ONLY"):
            series = bound_series(values, primary, suppressed, extra, margins, cats, 0 if hamming is None else hamming, 120)
            for cat, lo, hi, series_status, reason in series:
                conn.execute(
                    "INSERT OR REPLACE INTO face_series VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (*key, cat, lo, hi, series_status, reason),
                )
        conn.commit()
        print("face", key[1], status, "H", hamming, "sec", round(runtime, 1), flush=True)
    for row, part in repaired_tables():
        key = ("ASSISTments2012_2013", str(row.reporting_unit), int(row.grain), int(row.k), row.policy)
        if key in done:
            continue
        values, contributors, bins, cats = load_values(*key[:3])
        primary = (contributors > 0) & (contributors < int(row.k))
        suppressed = align(
            values.shape, bins, cats,
            [(r.time_bin_index, r.category, r.suppressed) for r in part.itertuples(index=False)],
        )
        extra = int(row.n_extra_hidden)
        margins = int(row.n_totals_withheld)
        started = time.perf_counter()
        status, hamming, message = screen(values, primary, suppressed, extra, margins, 120)
        runtime = time.perf_counter() - started
        conn.execute(
            "INSERT OR REPLACE INTO face_table VALUES (?,?,?,?,?,?,?,?,?,?)",
            (*key, status, hamming, message, runtime, 120),
        )
        if status in ("ANALYTIC_FACE_MULTIPLE", "ANALYTIC_FACE_SINGLETON", "ANALYTIC_MASK_FIXED_PRIMARY_ONLY"):
            series = bound_series(values, primary, suppressed, extra, margins, cats, 0 if hamming is None else hamming, 120)
            for cat, lo, hi, series_status, reason in series:
                conn.execute(
                    "INSERT OR REPLACE INTO face_series VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (*key, cat, lo, hi, series_status, reason),
                )
        conn.commit()
        print("repair face", key[1], status, "H", hamming, flush=True)
    print("headline face pass done", flush=True)


if __name__ == "__main__":
    main()
