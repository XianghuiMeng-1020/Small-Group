"""Recompute analytic-face status with the margin encoding that matches the release.

Runs after releases are stored. Does not change a release mask.
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from smallgroup.paths import WORK as ROOT

from smallgroup.pipeline.engine import _face, _label, _series_bounds, load_eligible


def main():
    directory = ROOT / "solve"
    conn = sqlite3.connect(directory / "checkpoint.sqlite")
    releases = pd.read_sql(
        """
        SELECT dataset, reporting_unit, grain, k, policy, n_additional_hidden_cells, n_totals_withheld, solver_status
        FROM release_job
        WHERE solver_status IN ('SOLVED_VERIFIED','PRIMARY_SUFFICIENT','NO_PRIMARY')
          AND COALESCE(n_additional_hidden_cells, 0) > 0
        """,
        conn,
    )
    tables, _ = load_eligible(full_bin_only=False)
    index = {(t["dataset"], t["reporting_unit"], t["grain"]): t for t in tables}
    print("face pass", len(releases), flush=True)
    done = 0
    for rec in releases.itertuples(index=False):
        table = index[(rec.dataset, rec.reporting_unit, int(rec.grain))]
        mask = pd.read_sql(
            """
            SELECT time_bin_index, category, suppressed, primary_suppressed
            FROM mask_cell
            WHERE dataset=? AND reporting_unit=? AND grain=? AND k=? AND policy=?
            """,
            conn,
            params=(rec.dataset, rec.reporting_unit, int(rec.grain), int(rec.k), rec.policy),
        )
        bins = table["bins"]
        cats = table["categories"]
        bmap = {b: i for i, b in enumerate(bins)}
        cmap = {c: i for i, c in enumerate(cats)}
        suppressed = np.zeros((len(bins), len(cats)), dtype=bool)
        primary = np.zeros_like(suppressed)
        for row in mask.itertuples(index=False):
            suppressed[bmap[int(row.time_bin_index)], cmap[row.category]] = bool(row.suppressed)
            primary[bmap[int(row.time_bin_index)], cmap[row.category]] = bool(row.primary_suppressed)
        face = _face(table["values"], primary, suppressed, int(rec.n_additional_hidden_cells), int(rec.n_totals_withheld))
        if face["table_status"] == "ANALYTIC_FACE_MULTIPLE":
            bounds = _series_bounds(
                table["values"], primary, suppressed,
                int(rec.n_additional_hidden_cells), int(rec.n_totals_withheld), cats,
            )
        else:
            bounds = []
            rows_n = len(bins)
            for j, cat in enumerate(cats):
                printed = int((~suppressed[:, j]).sum())
                label = _label(rows_n, printed)
                bounds.append({
                    "category": cat,
                    "min_printed_required": printed,
                    "max_printed_required": printed,
                    "series_status": f"INVARIANT_{label}",
                    "message": face.get("message", ""),
                })
        conn.execute(
            "UPDATE release_job SET face_status=?, face_max_hamming=? WHERE dataset=? AND reporting_unit=? AND grain=? AND k=? AND policy=?",
            (face["table_status"], face["max_hamming"], rec.dataset, rec.reporting_unit, int(rec.grain), int(rec.k), rec.policy),
        )
        for row in bounds:
            conn.execute(
                """
                UPDATE series_label
                SET face_status=?, min_printed_required=?, max_printed_required=?
                WHERE dataset=? AND reporting_unit=? AND grain=? AND k=? AND policy=? AND category=?
                """,
                (
                    row["series_status"], row["min_printed_required"], row["max_printed_required"],
                    rec.dataset, rec.reporting_unit, int(rec.grain), int(rec.k), rec.policy, row["category"],
                ),
            )
        done += 1
        if done % 100 == 0:
            conn.commit()
            print("face", done, "/", len(releases), face["table_status"], flush=True)
    conn.commit()
    print("face pass done", done, flush=True)


if __name__ == "__main__":
    main()
