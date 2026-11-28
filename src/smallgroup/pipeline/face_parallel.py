"""Recompute analytic-face Hamming on stored exact releases.

Uses the margin encoding that matches the release: withhold=False when no
totals were withheld. Does not change a release mask. Writes a side table
so the release checkpoint can keep being filled by the solver.
"""

from __future__ import annotations

import argparse
import sqlite3
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd


from smallgroup.pipeline.engine import _face, _series_bounds, load_eligible

TABLES: dict = {}
SRC: str = ""


def _init(src: str, full_bin: bool):
    global TABLES, SRC
    SRC = src
    tables, _ = load_eligible(full_bin_only=full_bin)
    TABLES = {(t["dataset"], t["reporting_unit"], int(t["grain"])): t for t in tables}


def _mask(dataset, unit, grain, k, policy):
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
    return rows


def _one(job):
    dataset, unit, grain, k, policy, extra, margins = job
    table = TABLES[(dataset, unit, int(grain))]
    rows = _mask(dataset, unit, grain, k, policy)
    bins = table["bins"]
    cats = table["categories"]
    bmap = {b: i for i, b in enumerate(bins)}
    cmap = {c: i for i, c in enumerate(cats)}
    suppressed = np.zeros((len(bins), len(cats)), dtype=bool)
    primary = np.zeros_like(suppressed)
    for time_bin, category, hidden, is_primary in rows:
        suppressed[bmap[int(time_bin)], cmap[category]] = bool(hidden)
        primary[bmap[int(time_bin)], cmap[category]] = bool(is_primary)
    face = _face(table["values"], primary, suppressed, int(extra), int(margins))
    series = []
    if face["table_status"] != "ANALYTIC_FACE_MULTIPLE":
        series = _series_bounds(table["values"], primary, suppressed, 0, int(margins), cats)
    return {
        "dataset": dataset,
        "reporting_unit": unit,
        "grain": int(grain),
        "k": int(k),
        "policy": policy,
        "face_status": face["table_status"],
        "face_max_hamming": face["max_hamming"],
        "message": face.get("message", ""),
        "series": series,
    }


def _ensure(conn):
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS face_recompute (
            dataset TEXT, reporting_unit TEXT, grain INT, k INT, policy TEXT,
            face_status TEXT, face_max_hamming INT, message TEXT,
            PRIMARY KEY (dataset, reporting_unit, grain, k, policy)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS series_recompute (
            dataset TEXT, reporting_unit TEXT, grain INT, k INT, policy TEXT, category TEXT,
            face_status TEXT, min_printed_required INT, max_printed_required INT, message TEXT,
            PRIMARY KEY (dataset, reporting_unit, grain, k, policy, category)
        )
        """
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--full-bin", action="store_true")
    parser.add_argument("--max-cells", type=int, default=10**9)
    parser.add_argument("--k", type=int, action="append")
    parser.add_argument("--grain", type=int, action="append")
    args = parser.parse_args()
    src = sqlite3.connect(f"file:{args.src}?mode=ro", uri=True)
    jobs = pd.read_sql(
        """
        SELECT dataset, reporting_unit, grain, k, policy, n_additional_hidden_cells, n_totals_withheld, n_cells
        FROM release_job
        WHERE solver_status IN ('SOLVED_VERIFIED','PRIMARY_SUFFICIENT','NO_PRIMARY')
          AND COALESCE(n_additional_hidden_cells, 0) > 0
        """,
        src,
    )
    src.close()
    if args.k:
        jobs = jobs.loc[jobs.k.isin(args.k)]
    if args.grain:
        jobs = jobs.loc[jobs.grain.isin(args.grain)]
    jobs = jobs.loc[jobs.n_cells <= args.max_cells].sort_values("n_cells")
    out = sqlite3.connect(args.out)
    _ensure(out)
    done = {
        tuple(r)
        for r in out.execute("SELECT dataset, reporting_unit, grain, k, policy FROM face_recompute")
    }
    pending = []
    for rec in jobs.itertuples(index=False):
        key = (rec.dataset, rec.reporting_unit, int(rec.grain), int(rec.k), rec.policy)
        if key in done:
            continue
        pending.append((rec.dataset, rec.reporting_unit, int(rec.grain), int(rec.k), rec.policy, int(rec.n_additional_hidden_cells), int(rec.n_totals_withheld)))
    print("face jobs", len(pending), "already", len(done), flush=True)
    if not pending:
        return
    ctx = get_context("spawn")
    pool = ctx.Pool(args.workers, initializer=_init, initargs=(str(args.src), args.full_bin))
    finished = 0
    try:
        for result in pool.imap_unordered(_one, pending, chunksize=1):
            out.execute(
                "INSERT OR REPLACE INTO face_recompute VALUES (?,?,?,?,?,?,?,?)",
                (
                    result["dataset"], result["reporting_unit"], result["grain"], result["k"], result["policy"],
                    result["face_status"], result["face_max_hamming"], result["message"],
                ),
            )
            for row in result["series"]:
                out.execute(
                    "INSERT OR REPLACE INTO series_recompute VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        result["dataset"], result["reporting_unit"], result["grain"], result["k"], result["policy"],
                        row["category"], row["series_status"], row["min_printed_required"], row["max_printed_required"],
                        row.get("message", ""),
                    ),
                )
            finished += 1
            if finished % 50 == 0:
                out.commit()
                print("face", finished, "/", len(pending), result["face_status"], result["reporting_unit"], flush=True)
    finally:
        out.commit()
        pool.close()
        pool.join()
    print("face parallel done", finished, flush=True)


if __name__ == "__main__":
    main()
