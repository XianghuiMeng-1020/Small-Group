"""Build the job registry that drives the completion stages.

After the initial exact run and the analytic-face passes, four kinds of work remain.
  release_solve      releases that timed out, failed, or were not launched
  face_table_screen  solved releases whose table-level face status is unresolved
  corrected_hamming  solved releases with extra hidden cells that the parallel face pass skipped
  face_series_bounds series whose answerability face is still pending

Reads WORK/solve/checkpoint.sqlite and writes WORK/completion/INCOMPLETE_JOB_REGISTRY.csv.

Run: python -m smallgroup.pipeline.build_registry
"""

from __future__ import annotations

import sqlite3

import pandas as pd

from smallgroup.paths import WORK

KEYS = ["dataset", "reporting_unit", "grain", "k", "policy"]
SOLVED = ("SOLVED_VERIFIED", "PRIMARY_SUFFICIENT", "NO_PRIMARY")
COLUMNS = KEYS + [
    "stage", "n_time_bins", "n_categories", "n_cells", "n_primary", "n_extra_hidden",
    "previous_status", "previous_runtime", "previous_memory_estimate", "previous_failure_reason", "category",
]


def _frame(source: pd.DataFrame, stage: str, status, reason, category=None) -> pd.DataFrame:
    out = pd.DataFrame({
        **{key: source[key].to_numpy() for key in KEYS},
        "stage": stage,
        "n_time_bins": source["n_time_bins"].to_numpy(),
        "n_categories": source["n_categories"].to_numpy(),
        "n_cells": source["n_cells"].to_numpy(),
        "n_primary": source["n_primary_cells"].to_numpy(),
        "n_extra_hidden": source["n_additional_hidden_cells"].to_numpy(),
        "previous_status": status,
        "previous_runtime": source["runtime_seconds"].to_numpy(),
        "previous_memory_estimate": float("nan"),
        "previous_failure_reason": reason,
        "category": category if category is not None else float("nan"),
    })
    return out[COLUMNS]


def build(checkpoint_path=None, face_path=None) -> pd.DataFrame:
    checkpoint_path = checkpoint_path or WORK / "solve" / "checkpoint.sqlite"
    face_path = face_path or WORK / "solve" / "face_recompute.sqlite"
    conn = sqlite3.connect(checkpoint_path)
    releases = pd.read_sql("SELECT * FROM release_job", conn)
    series = pd.read_sql(
        "SELECT dataset, reporting_unit, grain, k, policy, category, face_status FROM series_label", conn
    )
    conn.close()
    for frame in (releases, series):
        frame["reporting_unit"] = frame["reporting_unit"].astype(str)
    faces = sqlite3.connect(face_path)
    recomputed = pd.read_sql("SELECT dataset, reporting_unit, grain, k, policy FROM face_recompute", faces)
    faces.close()
    recomputed["reporting_unit"] = recomputed["reporting_unit"].astype(str)
    recomputed["_seen"] = 1

    unresolved = releases[~releases.solver_status.isin(SOLVED)]
    solved = releases[releases.solver_status.isin(SOLVED)]
    screen = solved[solved.face_status.eq("FACE_UNRESOLVED")]
    extra = solved[solved.n_additional_hidden_cells.fillna(0) > 0].merge(recomputed, on=KEYS, how="left")
    hamming = extra[extra["_seen"].isna()].drop(columns="_seen")
    pending = series[series.face_status.eq("PENDING_SERIES_BOUNDS")].merge(releases, on=KEYS, how="left", suffixes=("", "_release"))

    parts = [
        _frame(unresolved, "release_solve", unresolved.solver_status.to_numpy(), unresolved.solver_message.fillna("").to_numpy()),
        _frame(
            screen, "face_table_screen", "FACE_UNRESOLVED",
            ("solved; face FACE_UNRESOLVED " + screen.solver_message.fillna("")).str.strip().to_numpy(),
        ),
        _frame(pending, "face_series_bounds", "PENDING_SERIES_BOUNDS", "series bounds deferred", pending.category.to_numpy()),
        _frame(hamming, "corrected_hamming", hamming.face_status.to_numpy(), "corrected Hamming not recomputed"),
    ]
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    registry = build()
    target = WORK / "completion"
    target.mkdir(parents=True, exist_ok=True)
    registry.to_csv(target / "INCOMPLETE_JOB_REGISTRY.csv", index=False)
    print(registry.stage.value_counts().to_dict())


if __name__ == "__main__":
    main()
