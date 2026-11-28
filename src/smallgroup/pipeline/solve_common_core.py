"""Exact release solver for the common-core report tables.

Usage:
  python -m smallgroup.pipeline.solve_common_core --workers 4
  python -m smallgroup.pipeline.solve_common_core --full-bin-only --workers 4
  python -m smallgroup.pipeline.solve_common_core --probe
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

import numpy as np

from smallgroup.paths import WORK as ROOT

from smallgroup.pipeline.engine import (
    KS,
    _failed_release,
    done_keys,
    init_db,
    job_payload,
    load_eligible,
    run_payload,
    store_result,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--full-bin-only", action="store_true")
    parser.add_argument("--dataset", action="append", default=[])
    parser.add_argument("--k", type=int, action="append", default=[])
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    out = ROOT / "solve" / ("full_bin_only" if args.full_bin_only else "")
    out.mkdir(parents=True, exist_ok=True)
    db_path = out / "checkpoint.sqlite"
    conn = init_db(db_path)
    tables, skipped = load_eligible(full_bin_only=args.full_bin_only)
    if skipped and conn.execute("SELECT COUNT(*) FROM skipped_unit").fetchone()[0] == 0:
        conn.executemany(
            "INSERT INTO skipped_unit VALUES (?,?,?,?,?)",
            [(s["dataset"], s["reporting_unit"], s["grain"], s["n_complete_bins"], s["reason"]) for s in skipped],
        )
        conn.commit()
    ks = tuple(args.k) if args.k else KS
    wanted = set(args.dataset) if args.dataset else None
    have = done_keys(conn)
    jobs = []
    for table in tables:
        if wanted and table["dataset"] not in wanted:
            continue
        for k in ks:
            key = (table["dataset"], table["reporting_unit"], table["grain"], int(k), "margin_first")
            if key in have:
                continue
            jobs.append(job_payload(table, k))
    jobs.sort(key=lambda job: (job["values"].size, job["dataset"], job["reporting_unit"], job["grain"], job["k"]))
    if args.probe:
        jobs = jobs[:3]
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"tables {len(tables)} skipped {len(skipped)} pending table-k jobs {len(jobs)}", flush=True)
    if not jobs:
        return
    budget_gb = float(os.environ.get("SMALLGROUP_MAX_DENSE_GB", "4"))
    budget = int(budget_gb * 1e9)
    runnable = []
    blocked = 0
    for job in jobs:
        estimate = _dense_bytes(job["values"], job["contributors"], job["k"])
        if estimate > budget:
            store_result(conn, _crash_result(
                job,
                f"not launched: dense constraint matrix estimated {estimate/1e9:.1f} GB exceeds {budget_gb:.1f} GB memory budget",
            ))
            blocked += 1
            continue
        runnable.append(job)
    print(f"memory budget {budget_gb:.1f} GB blocked {blocked} runnable {len(runnable)}", flush=True)
    jobs = runnable
    if not jobs:
        print("pending done", flush=True)
        return
    # Large analytic tables build dense MILPs. Keep them off the wide pool.
    small = [job for job in jobs if job["values"].size < 120]
    large = [job for job in jobs if job["values"].size >= 120]
    _run_pool(conn, small, args.workers, "small")
    _run_pool(conn, large, min(3, args.workers), "large")
    print("pending done", flush=True)


def _dense_bytes(values, contributors, k) -> int:
    """Bytes of the dense constraint stack before it is converted to sparse.

    This is the allocation that exhausts memory. It is not a change to the model.
    """
    values = np.asarray(values)
    contributors = np.asarray(contributors)
    primary = (contributors > 0) & (contributors < int(k))
    rows, cols = values.shape
    n = int(rows * cols)
    p = int(primary.sum())
    if p == 0:
        return 0
    width = n + rows + cols + p * (n + 1)
    n_rows = p * (3 * n + 2 * rows + 2 * cols + 4)
    return int(n_rows * width * 8)


def _crash_result(job, message):
    values = np.asarray(job["values"], dtype=int)
    contributors = np.asarray(job["contributors"], dtype=int)
    primary = (contributors > 0) & (contributors < int(job["k"]))
    releases = [
        _failed_release(job, job["k"], policy, values, primary, "UNRESOLVED_SOLVER_ERROR", message, 0.0)
        for policy in ("margin_first", "cell_first")
    ]
    return {"releases": releases}


def _run_pool(conn, jobs, workers, label):
    if not jobs:
        return
    print(f"start {label} {len(jobs)} workers {workers}", flush=True)
    done = 0
    incoming = iter(jobs)
    while True:
        inflight = {}
        pool = ProcessPoolExecutor(max_workers=workers)

        def submit_one():
            job = next(incoming, None)
            if job is None:
                return False
            inflight[pool.submit(run_payload, job)] = job
            print(
                f"{label} start {job['dataset']} {job['reporting_unit']} grain {job['grain']} k {job['k']} cells {job['values'].size}",
                flush=True,
            )
            return True

        for _ in range(max(workers, 1)):
            if not submit_one():
                break
        crashed = False
        while inflight and not crashed:
            finished, _ = wait(set(inflight), return_when=FIRST_COMPLETED)
            for fut in finished:
                job = inflight.pop(fut)
                try:
                    result = fut.result()
                except BrokenProcessPool as exc:
                    crashed_jobs = [job, *inflight.values()]
                    inflight.clear()
                    message = f"BrokenProcessPool: worker terminated during the exact MILP ({exc})"
                    for crashed_job in crashed_jobs:
                        store_result(conn, _crash_result(crashed_job, message))
                        done += 1
                        print(
                            f"{label} {done}/{len(jobs)} last {crashed_job['reporting_unit']} UNRESOLVED_SOLVER_ERROR",
                            flush=True,
                        )
                    crashed = True
                    break
                store_result(conn, result)
                done += 1
                if done % 50 == 0 or done == len(jobs):
                    status = result["releases"][0]["release"]["solver_status"]
                    unit = result["releases"][0]["release"]["reporting_unit"]
                    print(f"{label} {done}/{len(jobs)} last {unit} {status}", flush=True)
                submit_one()
        pool.shutdown(wait=not crashed, cancel_futures=crashed)
        if not crashed:
            return


if __name__ == "__main__":
    main()
