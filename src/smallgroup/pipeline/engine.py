"""Exact common-core releases on the unsuppressed report tables.

Does not change categories, eligibility, or answerability rules.
A timed-out MILP is recorded as unresolved. It is not treated as infeasible
and it is not replaced by a greedy pattern.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
import traceback
from pathlib import Path

import numpy as np

from smallgroup.paths import WORK as ROOT
TABLES = ROOT / "tables"
SOLVER_VERSION = "scipy-milp-1.18.1"

KS = (3, 5, 10, 15, 20)
POLICIES = ("margin_first", "cell_first")


def _sha(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def table_hash(values: np.ndarray, contributors: np.ndarray, categories: list[str], bins: list[int]) -> str:
    payload = values.tobytes() + b"|" + contributors.tobytes() + b"|" + "\n".join(categories).encode() + b"|" + ",".join(map(str, bins)).encode()
    return _sha(payload)


def load_eligible(cells_path: Path | None = None, index_path: Path | None = None, full_bin_only: bool = False):
    import pandas as pd

    cells = pd.read_parquet(cells_path or TABLES / "CROSS_DATASET_TABLE_CELLS.parquet")
    index = pd.read_csv(index_path or TABLES / "CROSS_DATASET_TABLE_INDEX.csv")
    eligible = index.loc[index.eligible_for_analysis, ["dataset", "reporting_unit", "grain"]]
    tables = []
    skipped = []
    for rec in eligible.itertuples(index=False):
        part = cells.loc[
            (cells.dataset == rec.dataset)
            & (cells.reporting_unit == rec.reporting_unit)
            & (cells.grain == rec.grain)
        ].copy()
        if full_bin_only:
            width_days = int(rec.grain) * 7
            part = part.loc[part.time_bin_days == width_days]
            n_bins = part.time_bin_index.nunique()
            if n_bins < 2 or part.category.nunique() == 0:
                skipped.append({
                    "dataset": rec.dataset,
                    "reporting_unit": rec.reporting_unit,
                    "grain": int(rec.grain),
                    "n_complete_bins": int(n_bins),
                    "reason": "NOT_APPLICABLE_FOR_GRAIN",
                })
                continue
        bins = sorted(int(x) for x in part.time_bin_index.unique())
        cats = sorted(part.category.unique())
        bmap = {b: i for i, b in enumerate(bins)}
        cmap = {c: i for i, c in enumerate(cats)}
        values = np.zeros((len(bins), len(cats)), dtype=int)
        contributors = np.zeros_like(values)
        days = np.zeros(len(bins), dtype=int)
        for row in part.itertuples(index=False):
            i = bmap[int(row.time_bin_index)]
            j = cmap[row.category]
            values[i, j] = int(row.display_value)
            contributors[i, j] = int(row.contributor_count)
            days[i] = int(row.time_bin_days)
        tables.append({
            "dataset": rec.dataset,
            "reporting_unit": str(rec.reporting_unit),
            "grain": int(rec.grain),
            "values": values,
            "contributors": contributors,
            "categories": cats,
            "bins": bins,
            "days": days,
            "table_hash": table_hash(values, contributors, cats, bins),
        })
    return tables, skipped


def _patch_solver():
    """Turn a HiGHS time limit into an exception so it cannot fall through as infeasible."""
    from smallgroup.protection import policies

    if getattr(policies, "_patched", False):
        return
    original = policies._milp
    import os
    longer = os.environ.get("SMALLGROUP_MILP_SECONDS")

    def _milp(*args, **kwargs):
        if longer:
            kwargs["time_limit"] = float(longer)
        res = original(*args, **kwargs)
        message = str(getattr(res, "message", ""))
        if (not res.success) and ("time limit" in message.lower()):
            raise TimeoutError(message)
        return res

    policies._milp = _milp
    policies._patched = True
    from smallgroup.protection import reconstruct

    original_bounds = reconstruct.integer_bounds
    cache: dict = {}

    def _cached(values, suppressed, row_released, col_released, cell):
        key = (
            values.tobytes(),
            np.asarray(suppressed, dtype=bool).tobytes(),
            np.asarray(row_released, dtype=bool).tobytes(),
            np.asarray(col_released, dtype=bool).tobytes(),
            int(cell[0]),
            int(cell[1]),
        )
        hit = cache.get(key)
        if hit is not None:
            return hit
        found = original_bounds(values, suppressed, row_released, col_released, cell)
        if len(cache) > 4096:
            cache.clear()
        cache[key] = found
        return found

    reconstruct.integer_bounds = _cached


def _classify(exc: BaseException) -> tuple[str, str]:
    text = f"{type(exc).__name__}: {exc}"
    low = text.lower()
    if isinstance(exc, TimeoutError) or "time limit" in low:
        return "UNRESOLVED_TIME_LIMIT", text
    return "UNRESOLVED_SOLVER_ERROR", text


def _label(n_required: int, n_printed: int) -> str:
    if n_required < 2:
        return "NOT_APPLICABLE"
    if n_printed == n_required:
        return "ANSWERABLE"
    if n_printed >= 2:
        return "PARTIAL"
    return "UNANSWERABLE"


def _pair_status(lo_label: str, hi_label: str) -> str:
    if lo_label == hi_label:
        return f"INVARIANT_{lo_label}"
    pair = {lo_label, hi_label}
    if pair == {"ANSWERABLE", "PARTIAL"}:
        return "VARIABLE_ANSWERABLE_PARTIAL"
    if pair == {"PARTIAL", "UNANSWERABLE"}:
        return "VARIABLE_PARTIAL_UNANSWERABLE"
    if pair == {"ANSWERABLE", "UNANSWERABLE"}:
        return "VARIABLE_ANSWERABLE_UNANSWERABLE"
    return "VARIABLE_OTHER"


def _tie_break(suppressed: np.ndarray, primary: np.ndarray) -> int:
    extra = suppressed & ~primary
    flat = extra.reshape(-1)
    return int(sum(i + 1 for i, bit in enumerate(flat) if bit))


def _verify(values, suppressed, row_rel, col_rel, primary):
    from smallgroup.protection.reconstruct import integer_bounds

    checked = 0
    nonunique = 0
    unique = 0
    unresolved = 0
    rows = []
    message = ""
    for i, j in zip(*np.where(primary)):
        checked += 1
        try:
            lo, hi = integer_bounds(values, suppressed, row_rel, col_rel, (int(i), int(j)))
        except Exception as exc:  # noqa: BLE001
            unresolved += 1
            status, message = _classify(exc)
            rows.append({
                "row": int(i), "col": int(j), "min_value": None, "max_value": None,
                "cell_status": status, "message": message,
            })
            continue
        if lo == hi:
            unique += 1
            cell_status = "UNIQUE"
        else:
            nonunique += 1
            cell_status = "NONUNIQUE"
        rows.append({
            "row": int(i), "col": int(j), "min_value": int(lo), "max_value": int(hi),
            "cell_status": cell_status, "message": "",
        })
    if unresolved:
        release_status = "UNRESOLVED_TIME_LIMIT" if "TIME_LIMIT" in message or "time limit" in message.lower() else "UNRESOLVED_SOLVER_ERROR"
    elif unique:
        release_status = "VERIFICATION_FAILED"
    else:
        release_status = "VERIFIED"
    return {
        "n_checked": checked,
        "n_nonunique": nonunique,
        "n_unique": unique,
        "n_unresolved": unresolved,
        "release_status": release_status,
        "cells": rows,
    }


def _face(values, primary, suppressed, extra, margins):
    from smallgroup.protection.policies import _design

    if int(extra) == 0:
        return {"table_status": "ANALYTIC_MASK_FIXED_PRIMARY_ONLY", "max_hamming": 0, "message": ""}
    n = values.size
    selected = np.asarray(suppressed, dtype=bool).reshape(-1)
    cost = np.where(selected, 1.0, -1.0)
    # A zero-margin optimum was found with margins held fixed. Reimposing those
    # margins through the withhold encoding can mark a feasible face infeasible.
    use_withhold = int(margins) > 0
    try:
        res = _design(
            values, primary, withhold=use_withhold, extra_count=int(extra), objective="cost",
            margin_eq=int(margins) if use_withhold else None, cost_on_z=cost,
        )
    except Exception as exc:  # noqa: BLE001
        status, message = _classify(exc)
        return {"table_status": "FACE_UNRESOLVED", "max_hamming": None, "message": f"{status} {message}"}
    if not res.get("success"):
        message = str(res.get("message", ""))
        if "time limit" in message.lower():
            return {"table_status": "FACE_UNRESOLVED", "max_hamming": None, "message": message}
        return {"table_status": "FACE_UNRESOLVED", "max_hamming": None, "message": message or "face MILP failed"}
    other = np.asarray(res["suppressed"], dtype=bool).reshape(-1)
    hamming = int(np.sum(other != selected))
    if hamming == 0:
        return {"table_status": "ANALYTIC_FACE_SINGLETON", "max_hamming": 0, "message": ""}
    return {"table_status": "ANALYTIC_FACE_MULTIPLE", "max_hamming": hamming, "message": ""}


def _series_bounds(values, primary, suppressed, extra, margins, categories):
    from smallgroup.protection.policies import _design

    rows, cols = values.shape
    selected = np.asarray(suppressed, dtype=bool)
    out = []
    multiple = int(extra) > 0
    for j, cat in enumerate(categories):
        idx = [i * cols + j for i in range(rows)]
        selected_printed = int((~selected[:, j]).sum())
        if not multiple:
            label = _label(rows, selected_printed)
            out.append({
                "category": cat,
                "min_printed_required": selected_printed,
                "max_printed_required": selected_printed,
                "series_status": f"INVARIANT_{label}" if label != "NOT_APPLICABLE" else "NOT_APPLICABLE",
                "message": "",
            })
            continue
        bounds = []
        failed = ""
        for sign in (1.0, -1.0):
            cost = np.zeros(rows * cols)
            for t in idx:
                cost[t] = sign
            use_withhold = int(margins) > 0
            try:
                res = _design(
                    values, primary, withhold=use_withhold, extra_count=int(extra), objective="cost",
                    margin_eq=int(margins) if use_withhold else None, cost_on_z=cost,
                )
            except Exception as exc:  # noqa: BLE001
                status, message = _classify(exc)
                failed = f"{status} {message}"
                break
            if not res.get("success"):
                failed = str(res.get("message", "series face MILP failed"))
                break
            hidden = int(np.asarray(res["suppressed"], dtype=bool)[:, j].sum())
            bounds.append(rows - hidden)
        if failed or len(bounds) < 2:
            out.append({
                "category": cat,
                "min_printed_required": None,
                "max_printed_required": None,
                "series_status": "UNRESOLVED_TIME_LIMIT" if "time limit" in failed.lower() or "TIME_LIMIT" in failed else "UNRESOLVED_TIME_LIMIT",
                "message": failed,
            })
            continue
        lo, hi = min(bounds), max(bounds)
        out.append({
            "category": cat,
            "min_printed_required": int(lo),
            "max_printed_required": int(hi),
            "series_status": _pair_status(_label(rows, lo), _label(rows, hi)),
            "message": "",
        })
    return out


def solve_table(table: dict, k: int) -> dict:
    _patch_solver()
    from smallgroup.protection.policies import cell_first, minimum_additional_cells

    values = np.asarray(table["values"], dtype=int)
    contributors = np.asarray(table["contributors"], dtype=int)
    primary = (contributors > 0) & (contributors < int(k))
    releases = []
    for policy, fn in (("margin_first", minimum_additional_cells), ("cell_first", cell_first)):
        started = time.perf_counter()
        try:
            suppressed, row_rel, col_rel, info = fn(values, primary)
        except Exception as exc:  # noqa: BLE001
            status, message = _classify(exc)
            releases.append(_failed_release(table, k, policy, values, primary, status, message, time.perf_counter() - started))
            continue
        suppressed = np.asarray(suppressed, dtype=bool)
        row_rel = np.asarray(row_rel, dtype=bool)
        col_rel = np.asarray(col_rel, dtype=bool)
        info = dict(info)
        raw = str(info.get("status", "solved"))
        extra = int(info.get("extra", int((suppressed & ~primary).sum())))
        margins = int(info.get("margins_withheld", int((~row_rel).sum() + (~col_rel).sum())))
        if raw == "no_primary":
            verify = {"n_checked": 0, "n_nonunique": 0, "n_unique": 0, "n_unresolved": 0, "release_status": "VERIFIED", "cells": []}
            final = "NO_PRIMARY"
            face = {"table_status": "ANALYTIC_MASK_FIXED_PRIMARY_ONLY", "max_hamming": 0, "message": ""}
        else:
            verify = _verify(values, suppressed, row_rel, col_rel, primary)
            if verify["release_status"] == "VERIFIED":
                final = "PRIMARY_SUFFICIENT" if raw == "primary_sufficient" else "SOLVED_VERIFIED"
            else:
                final = verify["release_status"]
            if final in {"SOLVED_VERIFIED", "PRIMARY_SUFFICIENT"}:
                face = _face(values, primary, suppressed, extra, margins)
            else:
                face = {"table_status": "FACE_UNRESOLVED", "max_hamming": None, "message": final}
        series_face = []
        if final in {"SOLVED_VERIFIED", "PRIMARY_SUFFICIENT", "NO_PRIMARY"} and face["table_status"] != "FACE_UNRESOLVED":
            # Per-series face bounds are a second pass. A fixed analytic mask is invariant
            # without another solve. A non-zero Hamming distance is marked pending.
            if face["table_status"] == "ANALYTIC_FACE_MULTIPLE":
                series_face = [{
                    "category": cat,
                    "min_printed_required": None,
                    "max_printed_required": None,
                    "series_status": "PENDING_SERIES_BOUNDS",
                    "message": "",
                } for cat in table["categories"]]
            else:
                series_face = _series_bounds(values, primary, suppressed, 0, margins, table["categories"])
        elif final in {"SOLVED_VERIFIED", "PRIMARY_SUFFICIENT", "NO_PRIMARY"}:
            series_face = [{
                "category": cat,
                "min_printed_required": None,
                "max_printed_required": None,
                "series_status": "UNRESOLVED_TIME_LIMIT",
                "message": face.get("message", ""),
            } for cat in table["categories"]]
        releases.append(_ok_release(
            table, k, policy, values, contributors, primary, suppressed, row_rel, col_rel,
            extra, margins, final, raw, info, verify, face, series_face, time.perf_counter() - started,
        ))
    return {"releases": releases}


def _failed_release(table, k, policy, values, primary, status, message, seconds):
    rows, cols = values.shape
    return {
        "release": _base_release(table, k, policy, rows, cols, primary, status, message, seconds),
        "mask": None,
        "verify_cells": [],
        "series": [],
        "face_series": [],
        "verify_summary": {"n_checked": 0, "n_nonunique": 0, "n_unique": 0, "n_unresolved": 0},
    }


def _base_release(table, k, policy, rows, cols, primary, status, message, seconds):
    n_cells = rows * cols
    return {
        "dataset": table["dataset"],
        "reporting_unit": table["reporting_unit"],
        "grain": table["grain"],
        "k": int(k),
        "policy": policy,
        "table_hash": table["table_hash"],
        "solver_version": SOLVER_VERSION,
        "n_time_bins": rows,
        "n_categories": cols,
        "n_cells": n_cells,
        "n_primary_cells": int(np.asarray(primary).sum()),
        "n_additional_hidden_cells": None,
        "n_hidden_cells_total": None,
        "n_released_cells": None,
        "n_row_totals": rows,
        "n_column_totals": cols,
        "n_totals_available": rows + cols,
        "n_totals_withheld": None,
        "analytic_visibility": None,
        "objective_1_value": None,
        "objective_2_value": None,
        "tie_break_value": None,
        "solver_status": status,
        "solver_message": message[:500],
        "runtime_seconds": float(seconds),
        "release_mask_hash": None,
        "totals_mask_hash": None,
        "face_status": None,
        "face_max_hamming": None,
    }


def _ok_release(table, k, policy, values, contributors, primary, suppressed, row_rel, col_rel, extra, margins, final, raw, info, verify, face, series_face, seconds):
    rows, cols = values.shape
    n_cells = rows * cols
    n_hidden = int(suppressed.sum())
    n_released = n_cells - n_hidden
    if policy == "margin_first":
        obj1, obj2 = margins, extra
    else:
        obj1, obj2 = extra, margins
    mask_hash = _sha(suppressed.astype(np.uint8).tobytes())
    totals_hash = _sha(np.concatenate([row_rel, col_rel]).astype(np.uint8).tobytes())
    release = _base_release(table, k, policy, rows, cols, primary, final, raw, seconds)
    release.update({
        "n_additional_hidden_cells": extra,
        "n_hidden_cells_total": n_hidden,
        "n_released_cells": n_released,
        "n_totals_withheld": margins,
        "analytic_visibility": n_released / n_cells,
        "objective_1_value": int(obj1),
        "objective_2_value": int(obj2),
        "tie_break_value": _tie_break(suppressed, primary),
        "release_mask_hash": mask_hash,
        "totals_mask_hash": totals_hash,
        "face_status": face["table_status"],
        "face_max_hamming": face["max_hamming"],
        "solver_message": f"{raw}; face {face['table_status']} {face.get('message', '')}"[:500],
    })
    series = []
    face_by_cat = {row["category"]: row for row in series_face}
    for j, cat in enumerate(table["categories"]):
        printed = int((~suppressed[:, j]).sum())
        hidden = rows - printed
        series.append({
            "dataset": table["dataset"],
            "reporting_unit": table["reporting_unit"],
            "grain": table["grain"],
            "category": cat,
            "k": int(k),
            "policy": policy,
            "n_required_cells": rows,
            "n_printed_required_cells": printed,
            "n_hidden_required_cells": hidden,
            "selected_release_label": _label(rows, printed),
            "face_status": face_by_cat.get(cat, {}).get("series_status") or (
                "UNRESOLVED_TIME_LIMIT" if face["table_status"] == "FACE_UNRESOLVED" else None
            ),
            "min_printed_required": face_by_cat.get(cat, {}).get("min_printed_required"),
            "max_printed_required": face_by_cat.get(cat, {}).get("max_printed_required"),
        })
    verify_cells = []
    for cell in verify["cells"]:
        verify_cells.append({
            "dataset": table["dataset"],
            "reporting_unit": table["reporting_unit"],
            "grain": table["grain"],
            "k": int(k),
            "policy": policy,
            "time_bin_index": table["bins"][cell["row"]],
            "category": table["categories"][cell["col"]],
            **cell,
        })
    mask_rows = []
    for i, b in enumerate(table["bins"]):
        for j, cat in enumerate(table["categories"]):
            mask_rows.append({
                "dataset": table["dataset"],
                "reporting_unit": table["reporting_unit"],
                "grain": table["grain"],
                "k": int(k),
                "policy": policy,
                "time_bin_index": int(b),
                "category": cat,
                "primary_suppressed": bool(primary[i, j]),
                "suppressed": bool(suppressed[i, j]),
                "row_total_released": bool(row_rel[i]),
                "column_total_released": bool(col_rel[j]),
            })
    return {
        "release": release,
        "mask": mask_rows,
        "verify_cells": verify_cells,
        "verify_summary": {k_: verify[k_] for k_ in ("n_checked", "n_nonunique", "n_unique", "n_unresolved")},
        "series": series,
        "face_series": [{
            "dataset": table["dataset"],
            "reporting_unit": table["reporting_unit"],
            "grain": table["grain"],
            "k": int(k),
            "policy": policy,
            "face_table_status": face["table_status"],
            **row,
        } for row in series_face],
    }


def init_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS release_job (
            dataset TEXT, reporting_unit TEXT, grain INT, k INT, policy TEXT,
            table_hash TEXT, solver_version TEXT,
            n_time_bins INT, n_categories INT, n_cells INT,
            n_primary_cells INT, n_additional_hidden_cells INT, n_hidden_cells_total INT, n_released_cells INT,
            n_row_totals INT, n_column_totals INT, n_totals_available INT, n_totals_withheld INT,
            analytic_visibility REAL,
            objective_1_value INT, objective_2_value INT, tie_break_value INT,
            solver_status TEXT, solver_message TEXT, runtime_seconds REAL,
            release_mask_hash TEXT, totals_mask_hash TEXT,
            face_status TEXT, face_max_hamming INT,
            n_checked INT, n_nonunique INT, n_unique INT, n_unresolved INT,
            PRIMARY KEY (dataset, reporting_unit, grain, k, policy)
        );
        CREATE TABLE IF NOT EXISTS mask_cell (
            dataset TEXT, reporting_unit TEXT, grain INT, k INT, policy TEXT,
            time_bin_index INT, category TEXT,
            primary_suppressed INT, suppressed INT, row_total_released INT, column_total_released INT
        );
        CREATE TABLE IF NOT EXISTS verify_cell (
            dataset TEXT, reporting_unit TEXT, grain INT, k INT, policy TEXT,
            time_bin_index INT, category TEXT, row INT, col INT,
            min_value INT, max_value INT, cell_status TEXT, message TEXT
        );
        CREATE TABLE IF NOT EXISTS series_label (
            dataset TEXT, reporting_unit TEXT, grain INT, k INT, policy TEXT, category TEXT,
            n_required_cells INT, n_printed_required_cells INT, n_hidden_required_cells INT,
            selected_release_label TEXT, face_status TEXT,
            min_printed_required INT, max_printed_required INT
        );
        CREATE TABLE IF NOT EXISTS skipped_unit (
            dataset TEXT, reporting_unit TEXT, grain INT, n_complete_bins INT, reason TEXT
        );
        """
    )
    conn.commit()
    return conn


def done_keys(conn: sqlite3.Connection) -> set[tuple]:
    rows = conn.execute("SELECT dataset, reporting_unit, grain, k, policy FROM release_job").fetchall()
    return set(rows)


def store_result(conn: sqlite3.Connection, result: dict):
    for item in result["releases"]:
        rel = item["release"]
        summary = item.get("verify_summary", {})
        conn.execute(
            """INSERT OR REPLACE INTO release_job VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                rel["dataset"], rel["reporting_unit"], rel["grain"], rel["k"], rel["policy"],
                rel["table_hash"], rel["solver_version"],
                rel["n_time_bins"], rel["n_categories"], rel["n_cells"],
                rel["n_primary_cells"], rel["n_additional_hidden_cells"], rel["n_hidden_cells_total"], rel["n_released_cells"],
                rel["n_row_totals"], rel["n_column_totals"], rel["n_totals_available"], rel["n_totals_withheld"],
                rel["analytic_visibility"],
                rel["objective_1_value"], rel["objective_2_value"], rel["tie_break_value"],
                rel["solver_status"], rel["solver_message"], rel["runtime_seconds"],
                rel["release_mask_hash"], rel["totals_mask_hash"],
                rel["face_status"], rel["face_max_hamming"],
                summary.get("n_checked"), summary.get("n_nonunique"), summary.get("n_unique"), summary.get("n_unresolved"),
            ),
        )
        conn.execute(
            "DELETE FROM mask_cell WHERE dataset=? AND reporting_unit=? AND grain=? AND k=? AND policy=?",
            (rel["dataset"], rel["reporting_unit"], rel["grain"], rel["k"], rel["policy"]),
        )
        conn.execute(
            "DELETE FROM verify_cell WHERE dataset=? AND reporting_unit=? AND grain=? AND k=? AND policy=?",
            (rel["dataset"], rel["reporting_unit"], rel["grain"], rel["k"], rel["policy"]),
        )
        conn.execute(
            "DELETE FROM series_label WHERE dataset=? AND reporting_unit=? AND grain=? AND k=? AND policy=?",
            (rel["dataset"], rel["reporting_unit"], rel["grain"], rel["k"], rel["policy"]),
        )
        if item["mask"]:
            conn.executemany(
                "INSERT INTO mask_cell VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [(
                    r["dataset"], r["reporting_unit"], r["grain"], r["k"], r["policy"],
                    r["time_bin_index"], r["category"], int(r["primary_suppressed"]), int(r["suppressed"]),
                    int(r["row_total_released"]), int(r["column_total_released"]),
                ) for r in item["mask"]],
            )
        if item["verify_cells"]:
            conn.executemany(
                "INSERT INTO verify_cell VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [(
                    r["dataset"], r["reporting_unit"], r["grain"], r["k"], r["policy"],
                    r["time_bin_index"], r["category"], r["row"], r["col"],
                    r["min_value"], r["max_value"], r["cell_status"], r["message"],
                ) for r in item["verify_cells"]],
            )
        if item["series"]:
            conn.executemany(
                "INSERT INTO series_label VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [(
                    r["dataset"], r["reporting_unit"], r["grain"], r["k"], r["policy"], r["category"],
                    r["n_required_cells"], r["n_printed_required_cells"], r["n_hidden_required_cells"],
                    r["selected_release_label"], r["face_status"], r["min_printed_required"], r["max_printed_required"],
                ) for r in item["series"]],
            )
    conn.commit()


def job_payload(table: dict, k: int) -> dict:
    return {
        "dataset": table["dataset"],
        "reporting_unit": table["reporting_unit"],
        "grain": table["grain"],
        "values": table["values"],
        "contributors": table["contributors"],
        "categories": table["categories"],
        "bins": table["bins"],
        "days": table["days"],
        "table_hash": table["table_hash"],
        "k": int(k),
    }


def run_payload(payload: dict) -> dict:
    try:
        return solve_table(payload, payload["k"])
    except Exception as exc:  # noqa: BLE001
        status, message = _classify(exc)
        message = message + "\n" + traceback.format_exc()[-400:]
        values = payload["values"]
        primary = (payload["contributors"] > 0) & (payload["contributors"] < int(payload["k"]))
        releases = [
            _failed_release(payload, payload["k"], policy, values, primary, status, message, 0.0)
            for policy in POLICIES
        ]
        return {"releases": releases}
