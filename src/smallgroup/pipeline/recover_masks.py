"""Regenerate masks and verification for solves whose details were lost on interrupt.

Uses the same time limit that already produced the solved status. One attempt.
Does not change the model.
"""

from __future__ import annotations

import os
import sqlite3
import traceback

import pandas as pd

from smallgroup.pipeline.complete_releases import OUT, _one, _persist


def _missing():
    have = set()
    for path in OUT.glob("release_completion*.sqlite"):
        conn = sqlite3.connect(path)
        try:
            have |= {tuple(r) for r in conn.execute("SELECT dataset, reporting_unit, grain, k, policy FROM release_row")}
        except sqlite3.OperationalError:
            pass
        conn.close()
    prev = pd.read_csv(OUT / "release_completion_checkpoint.csv")
    rows = []
    for rec in prev.itertuples(index=False):
        key = (rec.dataset, str(rec.reporting_unit), int(rec.grain), int(rec.k), rec.policy)
        if key in have:
            continue
        if str(rec.status).startswith("SOLVED_VERIFIED"):
            rows.append(rec)
    return rows


def main():
    shard = int(os.environ.get("SMALLGROUP_SHARD", "0"))
    nshards = int(os.environ.get("SMALLGROUP_NSHARDS", "1"))
    jobs = [rec for i, rec in enumerate(_missing()) if i % nshards == shard]
    conn = sqlite3.connect(OUT / f"release_completion_recover_s{shard}.sqlite")
    conn.execute("""CREATE TABLE IF NOT EXISTS release_row (
        dataset TEXT, reporting_unit TEXT, grain INT, k INT, policy TEXT,
        status TEXT, payload TEXT,
        PRIMARY KEY (dataset, reporting_unit, grain, k, policy))""")
    for name in ("series_row", "mask_row", "verify_row"):
        conn.execute(f"CREATE TABLE IF NOT EXISTS {name} (payload TEXT)")
    conn.commit()
    print("recover shard", shard, "jobs", len(jobs), flush=True)
    for rec in jobs:
        limit = int(float(rec.time_limit_seconds)) if pd.notna(rec.time_limit_seconds) else 600
        try:
            release, series, mask, cells = _one(rec, limit)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            release = {
                "dataset": rec.dataset, "reporting_unit": str(rec.reporting_unit),
                "grain": int(rec.grain), "k": int(rec.k), "policy": rec.policy,
                "status": "UNRESOLVED_SOLVER_ERROR", "n_cells": rec.n_cells, "n_primary": rec.n_primary,
                "time_limit_seconds": limit, "solver_message": f"{type(exc).__name__}: {exc}"[:300],
                "provenance": "sparse_completion",
            }
            series, mask, cells = [], [], []
        _persist(conn, release, series, mask, cells)
        print(release["status"], rec.reporting_unit, rec.policy, "k", rec.k, "g", rec.grain, "limit", limit, flush=True)
    print("recover shard", shard, "done", conn.execute("SELECT COUNT(*) FROM release_row").fetchone()[0], flush=True)


if __name__ == "__main__":
    main()
