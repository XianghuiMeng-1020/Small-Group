"""Per-series printed-cell bounds for releases whose analytic face is not a singleton."""

from __future__ import annotations

import argparse
import sqlite3
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd


from smallgroup.pipeline.engine import _series_bounds, load_eligible

TABLES: dict = {}
SRC: str = ""


def _init(src: str, full_bin: bool):
    global TABLES, SRC
    SRC = src
    tables, _ = load_eligible(full_bin_only=full_bin)
    TABLES = {(t["dataset"], t["reporting_unit"], int(t["grain"])): t for t in tables}


def _one(job):
    dataset, unit, grain, k, policy, extra, margins = job
    table = TABLES[(dataset, unit, int(grain))]
    conn = sqlite3.connect(f"file:{SRC}?mode=ro", uri=True)
    rows = conn.execute(
        """
        SELECT time_bin_index, category, suppressed, primary_suppressed
        FROM mask_cell
        WHERE dataset=? AND reporting_unit=? AND grain=? AND k=? AND policy=?
        """,
        (dataset, unit, int(grain), int(k), policy),
    ).fetchall()
    conn.close()
    bins = table["bins"]
    cats = table["categories"]
    bmap = {b: i for i, b in enumerate(bins)}
    cmap = {c: i for i, c in enumerate(cats)}
    suppressed = np.zeros((len(bins), len(cats)), dtype=bool)
    primary = np.zeros_like(suppressed)
    for time_bin, category, hidden, is_primary in rows:
        suppressed[bmap[int(time_bin)], cmap[category]] = bool(hidden)
        primary[bmap[int(time_bin)], cmap[category]] = bool(is_primary)
    bounds = _series_bounds(table["values"], primary, suppressed, int(extra), int(margins), cats)
    return dataset, unit, int(grain), int(k), policy, bounds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--faces", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--full-bin", action="store_true")
    args = parser.parse_args()
    faces = sqlite3.connect(f"file:{args.faces}?mode=ro", uri=True)
    faces.execute("ATTACH DATABASE ? AS src", (f"file:{args.src}?mode=ro",))
    jobs = pd.read_sql(
        """
        SELECT f.dataset, f.reporting_unit, f.grain, f.k, f.policy,
               r.n_additional_hidden_cells, r.n_totals_withheld
        FROM face_recompute f
        JOIN src.release_job r
          ON r.dataset=f.dataset AND r.reporting_unit=f.reporting_unit
         AND r.grain=f.grain AND r.k=f.k AND r.policy=f.policy
        WHERE f.face_status='ANALYTIC_FACE_MULTIPLE'
        """,
        faces,
    )
    faces.close()
    out = sqlite3.connect(args.out)
    out.execute(
        """
        CREATE TABLE IF NOT EXISTS series_bounds (
            dataset TEXT, reporting_unit TEXT, grain INT, k INT, policy TEXT, category TEXT,
            face_status TEXT, min_printed_required INT, max_printed_required INT, message TEXT,
            PRIMARY KEY (dataset, reporting_unit, grain, k, policy, category)
        )
        """
    )
    done = {tuple(r) for r in out.execute("SELECT DISTINCT dataset, reporting_unit, grain, k, policy FROM series_bounds")}
    pending = []
    for rec in jobs.itertuples(index=False):
        key = (rec.dataset, rec.reporting_unit, int(rec.grain), int(rec.k), rec.policy)
        if key in done:
            continue
        pending.append((rec.dataset, rec.reporting_unit, int(rec.grain), int(rec.k), rec.policy, int(rec.n_additional_hidden_cells), int(rec.n_totals_withheld)))
    print("series jobs", len(pending), flush=True)
    if not pending:
        return
    ctx = get_context("spawn")
    pool = ctx.Pool(args.workers, initializer=_init, initargs=(str(args.src), args.full_bin))
    finished = 0
    try:
        for dataset, unit, grain, k, policy, bounds in pool.imap_unordered(_one, pending, chunksize=1):
            for row in bounds:
                out.execute(
                    "INSERT OR REPLACE INTO series_bounds VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (dataset, unit, grain, k, policy, row["category"], row["series_status"], row["min_printed_required"], row["max_printed_required"], row.get("message", "")),
                )
            finished += 1
            if finished % 25 == 0:
                out.commit()
                print("series", finished, "/", len(pending), unit, bounds[0]["series_status"] if bounds else "", flush=True)
    finally:
        out.commit()
        pool.close()
        pool.join()
    print("series bounds done", finished, flush=True)


if __name__ == "__main__":
    main()
