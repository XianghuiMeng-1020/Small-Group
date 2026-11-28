"""Copy corrected face statuses onto the release checkpoint. Does not solve."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from smallgroup.paths import WORK as ROOT
SOLVE = ROOT / "solve"


def apply(checkpoint: Path, faces: Path, series: Path):
    conn = sqlite3.connect(checkpoint)
    conn.execute("ATTACH DATABASE ? AS faces", (str(faces),))
    conn.execute("ATTACH DATABASE ? AS bounds", (str(series),))
    n_face = conn.execute(
        """
        UPDATE release_job
        SET face_status = (
                SELECT f.face_status FROM faces.face_recompute f
                WHERE f.dataset=release_job.dataset AND f.reporting_unit=release_job.reporting_unit
                  AND f.grain=release_job.grain AND f.k=release_job.k AND f.policy=release_job.policy
            ),
            face_max_hamming = (
                SELECT f.face_max_hamming FROM faces.face_recompute f
                WHERE f.dataset=release_job.dataset AND f.reporting_unit=release_job.reporting_unit
                  AND f.grain=release_job.grain AND f.k=release_job.k AND f.policy=release_job.policy
            )
        WHERE EXISTS (
            SELECT 1 FROM faces.face_recompute f
            WHERE f.dataset=release_job.dataset AND f.reporting_unit=release_job.reporting_unit
              AND f.grain=release_job.grain AND f.k=release_job.k AND f.policy=release_job.policy
        )
        """
    ).rowcount
    n_fixed = conn.execute(
        """
        UPDATE series_label
        SET face_status = (
                SELECT s.face_status FROM faces.series_recompute s
                WHERE s.dataset=series_label.dataset AND s.reporting_unit=series_label.reporting_unit
                  AND s.grain=series_label.grain AND s.k=series_label.k AND s.policy=series_label.policy
                  AND s.category=series_label.category
            ),
            min_printed_required = (
                SELECT s.min_printed_required FROM faces.series_recompute s
                WHERE s.dataset=series_label.dataset AND s.reporting_unit=series_label.reporting_unit
                  AND s.grain=series_label.grain AND s.k=series_label.k AND s.policy=series_label.policy
                  AND s.category=series_label.category
            ),
            max_printed_required = (
                SELECT s.max_printed_required FROM faces.series_recompute s
                WHERE s.dataset=series_label.dataset AND s.reporting_unit=series_label.reporting_unit
                  AND s.grain=series_label.grain AND s.k=series_label.k AND s.policy=series_label.policy
                  AND s.category=series_label.category
            )
        WHERE EXISTS (
            SELECT 1 FROM faces.series_recompute s
            WHERE s.dataset=series_label.dataset AND s.reporting_unit=series_label.reporting_unit
              AND s.grain=series_label.grain AND s.k=series_label.k AND s.policy=series_label.policy
              AND s.category=series_label.category
        )
        """
    ).rowcount
    n_bounds = conn.execute(
        """
        UPDATE series_label
        SET face_status = (
                SELECT b.face_status FROM bounds.series_bounds b
                WHERE b.dataset=series_label.dataset AND b.reporting_unit=series_label.reporting_unit
                  AND b.grain=series_label.grain AND b.k=series_label.k AND b.policy=series_label.policy
                  AND b.category=series_label.category
            ),
            min_printed_required = (
                SELECT b.min_printed_required FROM bounds.series_bounds b
                WHERE b.dataset=series_label.dataset AND b.reporting_unit=series_label.reporting_unit
                  AND b.grain=series_label.grain AND b.k=series_label.k AND b.policy=series_label.policy
                  AND b.category=series_label.category
            ),
            max_printed_required = (
                SELECT b.max_printed_required FROM bounds.series_bounds b
                WHERE b.dataset=series_label.dataset AND b.reporting_unit=series_label.reporting_unit
                  AND b.grain=series_label.grain AND b.k=series_label.k AND b.policy=series_label.policy
                  AND b.category=series_label.category
            )
        WHERE EXISTS (
            SELECT 1 FROM bounds.series_bounds b
            WHERE b.dataset=series_label.dataset AND b.reporting_unit=series_label.reporting_unit
              AND b.grain=series_label.grain AND b.k=series_label.k AND b.policy=series_label.policy
              AND b.category=series_label.category
        )
        """
    ).rowcount
    conn.commit()
    print("updated faces", n_face, "fixed series", n_fixed, "bounded series", n_bounds)


if __name__ == "__main__":
    apply(SOLVE / "checkpoint.sqlite", SOLVE / "face_recompute.sqlite", SOLVE / "series_bounds.sqlite")
