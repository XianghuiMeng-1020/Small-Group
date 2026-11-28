"""Complete the optimal-face audit with the sparse model.

Table screen fixes the first two substantive objectives and maximizes analytic
Hamming distance. Series bounds run only when that screen does not already fix
the answerability label. One process.
"""

from __future__ import annotations

import sqlite3
import time

import numpy as np
import pandas as pd

from smallgroup.paths import WORK as ROOT

from smallgroup.pipeline.engine import _label, _pair_status
from smallgroup.protection.sparse_solver import build_model, solve_built, sparse_design

OUT = ROOT / "completion"
CK = sqlite3.connect(ROOT / "solve" / "checkpoint.sqlite")
CELLS = None


def cells():
    global CELLS
    if CELLS is None:
        CELLS = pd.read_parquet(ROOT / "tables" / "CROSS_DATASET_TABLE_CELLS.parquet")
    return CELLS


def load_values(dataset, unit, grain):
    part = cells()[(cells().dataset == dataset) & (cells().reporting_unit == str(unit)) & (cells().grain == int(grain))]
    bins = sorted(int(x) for x in part.time_bin_index.unique())
    cats = sorted(part.category.unique())
    bmap = {b: i for i, b in enumerate(bins)}
    cmap = {c: i for i, c in enumerate(cats)}
    values = np.zeros((len(bins), len(cats)), dtype=int)
    contributors = np.zeros_like(values)
    for row in part.itertuples(index=False):
        values[bmap[int(row.time_bin_index)], cmap[row.category]] = int(row.display_value)
        contributors[bmap[int(row.time_bin_index)], cmap[row.category]] = int(row.contributor_count)
    return values, contributors, bins, cats


def load_mask(dataset, unit, grain, k, policy):
    q = """
    SELECT time_bin_index, category, suppressed
    FROM mask_cell
    WHERE dataset=? AND reporting_unit=? AND grain=? AND k=? AND policy=?
    """
    rows = CK.execute(q, (dataset, str(unit), int(grain), int(k), policy)).fetchall()
    return rows


def align(values_shape, bins, cats, mask_rows):
    suppressed = np.zeros(values_shape, dtype=bool)
    bmap = {b: i for i, b in enumerate(bins)}
    cmap = {c: i for i, c in enumerate(cats)}
    for b, cat, bit in mask_rows:
        suppressed[bmap[int(b)], cmap[cat]] = bool(bit)
    return suppressed


def screen(values, primary, suppressed, extra, margins, time_limit):
    if int(extra) == 0:
        return "ANALYTIC_MASK_FIXED_PRIMARY_ONLY", 0, "extra=0"
    cost = np.where(np.asarray(suppressed, dtype=bool).reshape(-1), 1.0, -1.0)
    withhold = int(margins) > 0
    try:
        res = sparse_design(
            values, primary, withhold, int(extra), "cost",
            margin_eq=int(margins) if withhold else None, cost_on_z=cost, time_limit=time_limit,
        )
    except TimeoutError as exc:
        return "FACE_UNRESOLVED", None, str(exc)[:300]
    if not res.get("success"):
        return "FACE_UNRESOLVED", None, str(res.get("message", ""))[:300]
    other = np.asarray(res["suppressed"], dtype=bool).reshape(-1)
    hamming = int(np.sum(other != np.asarray(suppressed, dtype=bool).reshape(-1)))
    if hamming == 0:
        return "ANALYTIC_FACE_SINGLETON", 0, ""
    return "ANALYTIC_FACE_MULTIPLE", hamming, ""


def label_fixed_by_hamming(n_required, printed, hamming):
    lo = max(0, int(printed) - int(hamming))
    hi = min(int(n_required), int(printed) + int(hamming))
    labels = {_label(n_required, v) for v in range(lo, hi + 1)}
    if len(labels) == 1:
        only = next(iter(labels))
        return f"INVARIANT_{only}" if only != "NOT_APPLICABLE" else "NOT_APPLICABLE"
    return None


def bound_series(values, primary, suppressed, extra, margins, categories, hamming, time_limit):
    rows, cols = values.shape
    selected = np.asarray(suppressed, dtype=bool)
    if int(extra) == 0 or int(hamming) == 0:
        out = []
        for j, cat in enumerate(categories):
            printed = int((~selected[:, j]).sum())
            label = _label(rows, printed)
            out.append((cat, printed, printed, f"INVARIANT_{label}" if label != "NOT_APPLICABLE" else "NOT_APPLICABLE", "table_fixed"))
        return out
    withhold = int(margins) > 0
    model = build_model(values, primary, withhold, int(extra), int(margins) if withhold else None)
    out = []
    for j, cat in enumerate(categories):
        printed = int((~selected[:, j]).sum())
        shortcut = label_fixed_by_hamming(rows, printed, hamming)
        if shortcut:
            out.append((cat, printed, printed, shortcut, "hamming_outer_bound"))
            continue
        bounds = []
        failed = ""
        for sign in (1.0, -1.0):
            cost = np.zeros(rows * cols)
            cost[j::cols] = sign
            try:
                res = solve_built(model, "cost", time_limit=time_limit, cost_on_z=cost)
            except TimeoutError as exc:
                failed = str(exc)
                break
            if not res.get("success"):
                failed = str(res.get("message", "series face failed"))
                break
            hidden = int(np.asarray(res["suppressed"], dtype=bool)[:, j].sum())
            bounds.append(rows - hidden)
        if failed or len(bounds) < 2:
            status = "UNRESOLVED"
            out.append((cat, None, None, status, failed[:200]))
            continue
        lo, hi = min(bounds), max(bounds)
        out.append((cat, int(lo), int(hi), _pair_status(_label(rows, lo), _label(rows, hi)), "series_milp"))
    return out


def db():
    path = OUT / "face_v2.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE IF NOT EXISTS face_table (
        dataset TEXT, reporting_unit TEXT, grain INT, k INT, policy TEXT,
        table_status TEXT, max_hamming INT, message TEXT, runtime_seconds REAL, time_limit INT,
        PRIMARY KEY (dataset, reporting_unit, grain, k, policy))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS face_series (
        dataset TEXT, reporting_unit TEXT, grain INT, k INT, policy TEXT, category TEXT,
        min_printed INT, max_printed INT, series_status TEXT, reason TEXT,
        PRIMARY KEY (dataset, reporting_unit, grain, k, policy, category))""")
    conn.commit()
    return conn


def _release_facts(dataset, unit, grain, k, policy):
    row = CK.execute(
        """SELECT n_additional_hidden_cells, n_totals_withheld
           FROM release_job WHERE dataset=? AND reporting_unit=? AND grain=? AND k=? AND policy=?""",
        (dataset, str(unit), int(grain), int(k), policy),
    ).fetchone()
    if row is None:
        return None
    return int(row[0] or 0), int(row[1] or 0)


def main():
    conn = db()
    registry = pd.read_csv(OUT / "INCOMPLETE_JOB_REGISTRY.csv")
    jobs = registry[registry.stage.isin(["face_table_screen", "corrected_hamming"])].drop_duplicates(
        ["dataset", "reporting_unit", "grain", "k", "policy"]
    )
    done = {tuple(r) for r in conn.execute("SELECT dataset, reporting_unit, grain, k, policy FROM face_table")}
    print("face tables", len(jobs), "done", len(done), flush=True)
    for job in jobs.itertuples(index=False):
        key = (job.dataset, str(job.reporting_unit), int(job.grain), int(job.k), job.policy)
        if key in done:
            continue
        facts = _release_facts(*key)
        if facts is None:
            continue
        extra, margins = facts
        values, contributors, bins, cats = load_values(job.dataset, job.reporting_unit, job.grain)
        primary = (contributors > 0) & (contributors < int(job.k))
        mask = load_mask(*key)
        if not mask:
            continue
        suppressed = align(values.shape, bins, cats, mask)
        status, hamming, message, used = "FACE_UNRESOLVED", None, "", 120
        started = time.perf_counter()
        for limit in (120, 600):
            used = limit
            status, hamming, message = screen(values, primary, suppressed, extra, margins, limit)
            if status != "FACE_UNRESOLVED":
                break
            if "time limit" not in message.lower():
                break
        if status == "FACE_UNRESOLVED":
            status = "FACE_UNRESOLVED_600"
        elapsed = time.perf_counter() - started
        conn.execute(
            "INSERT OR REPLACE INTO face_table VALUES (?,?,?,?,?,?,?,?,?,?)",
            (*key, status, hamming, message, elapsed, used),
        )
        if status in {"ANALYTIC_MASK_FIXED_PRIMARY_ONLY", "ANALYTIC_FACE_SINGLETON", "ANALYTIC_FACE_MULTIPLE"}:
            limit = 120
            series_rows = bound_series(values, primary, suppressed, extra, margins, cats, hamming or 0, limit)
            if any(row[3] == "UNRESOLVED" and "time limit" in (row[4] or "").lower() for row in series_rows):
                series_rows = bound_series(values, primary, suppressed, extra, margins, cats, hamming or 0, 600)
            for cat, lo, hi, series_status, reason in series_rows:
                conn.execute(
                    "INSERT OR REPLACE INTO face_series VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (*key, cat, lo, hi, series_status, reason),
                )
        conn.commit()
        print(status, key[1], key[4], "h", hamming, flush=True)
    _pending_series(conn)


def _pending_series(conn):
    """Bound pending series on tables whose corrected Hamming screen already exists."""
    pending = pd.read_sql(
        """
        SELECT s.dataset, s.reporting_unit, s.grain, s.k, s.policy, s.category,
               s.n_required_cells, s.n_printed_required_cells,
               r.n_additional_hidden_cells AS extra, r.n_totals_withheld AS margins,
               f.face_max_hamming AS hamming, f.face_status
        FROM series_label s
        JOIN release_job r USING (dataset, reporting_unit, grain, k, policy)
        JOIN faces.face_recompute f USING (dataset, reporting_unit, grain, k, policy)
        WHERE s.face_status='PENDING_SERIES_BOUNDS'
        """,
        _attach(),
    )
    if pending.empty:
        print("no corrected pending series", flush=True)
        return
    done = {tuple(r) for r in conn.execute("SELECT dataset, reporting_unit, grain, k, policy, category FROM face_series")}
    grouped = pending.groupby(["dataset", "reporting_unit", "grain", "k", "policy"], sort=False)
    print("pending tables", grouped.ngroups, flush=True)
    for key, block in grouped:
        key = (key[0], str(key[1]), int(key[2]), int(key[3]), key[4])
        if all((*key, cat) in done for cat in block.category):
            continue
        hamming = int(block.hamming.iloc[0] or 0)
        extra = int(block.extra.iloc[0] or 0)
        margins = int(block.margins.iloc[0] or 0)
        values, contributors, bins, cats = load_values(key[0], key[1], key[2])
        primary = (contributors > 0) & (contributors < key[3])
        suppressed = align(values.shape, bins, cats, load_mask(*key))
        rows = bound_series(values, primary, suppressed, extra, margins, cats, hamming, 120)
        if any(row[3] == "UNRESOLVED" and "time limit" in (row[4] or "").lower() for row in rows):
            rows = bound_series(values, primary, suppressed, extra, margins, cats, hamming, 600)
        for cat, lo, hi, series_status, reason in rows:
            conn.execute(
                "INSERT OR REPLACE INTO face_series VALUES (?,?,?,?,?,?,?,?,?,?)",
                (*key, cat, lo, hi, series_status, reason),
            )
        conn.commit()
        print("series", key[1], key[4], key[3], key[2], flush=True)


def _attach():
    conn = sqlite3.connect(ROOT / "solve" / "checkpoint.sqlite")
    conn.execute("ATTACH DATABASE ? AS faces", (str(ROOT / "solve" / "face_recompute.sqlite"),))
    return conn


if __name__ == "__main__":
    main()
