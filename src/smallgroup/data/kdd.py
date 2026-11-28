"""KDD course × week × log-event tables. Pools train and test logs."""

from __future__ import annotations


import pandas as pd

from smallgroup.data.cube import UnitCube, base_bin_count
from smallgroup.paths import KDD_DIR

RAW = KDD_DIR
EVENTS = ["access", "discussion", "nagivate", "page_close", "problem", "video", "wiki"]


def _parse(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, format="%Y-%m-%dT%H:%M:%S", errors="coerce")


def load_units():
    frames = []
    for path in (RAW / "log_train.csv", RAW / "test" / "log_test.csv"):
        part = pd.read_csv(path, usecols=["enrollment_id", "course_id", "time", "event", "object"])
        part["split_file"] = path.name
        frames.append(part)
    log = pd.concat(frames, ignore_index=True)
    before = len(log)
    log = log.drop_duplicates(["enrollment_id", "time", "event", "object"])
    dropped = before - len(log)
    print("kdd dropped duplicate event keys", dropped, "of", before, flush=True)
    log["ts"] = _parse(log["time"])
    bad_time = int(log["ts"].isna().sum())
    log = log.loc[log["ts"].notna()]
    unknown = sorted(set(log["event"]) - set(EVENTS))
    if unknown:
        raise RuntimeError(f"unexpected KDD events: {unknown}")
    log = log.loc[log["event"].isin(EVENTS)]
    units = []
    for course, part in log.groupby("course_id", sort=True):
        t0 = part["ts"].min()
        tmax = part["ts"].max()
        day = ((part["ts"] - t0).dt.total_seconds() // 86400).astype(int)
        n_days = int(((tmax - t0).total_seconds() // 86400) + 1)
        n_base = base_bin_count(n_days)
        part = part.assign(day=day.to_numpy(), week=day.to_numpy() // 7)
        part = part.loc[part["week"] < n_base]
        present = sorted(part["event"].unique())
        availability = []
        for cat in EVENTS:
            ok = cat in present
            availability.append({
                "dataset": "KDD2015",
                "reporting_unit": course,
                "category": cat,
                "eligible": ok,
                "eligibility_basis": "observed-course-support: the event occurs at least once in this course's log window",
                "source_object_or_evidence": "log_train.csv + log_test.csv event",
                "reason_if_ineligible": "" if ok else "event type never occurs in this course window; not a claim the platform forbade it",
            })
        display = [[0] * len(present) for _ in range(n_base)]
        contributors = [[set() for _ in present] for _ in range(n_base)]
        index = {c: i for i, c in enumerate(present)}
        if len(part):
            grouped = part.groupby(["week", "event"], sort=False)
            counts = grouped.size()
            ids = grouped["enrollment_id"].agg(lambda s: set(s.tolist()))
            for (week, cat), total in counts.items():
                j = index[cat]
                display[int(week)][j] = int(total)
                contributors[int(week)][j] = set(ids.loc[(week, cat)])
        units.append(UnitCube(
            dataset="KDD2015",
            reporting_unit=str(course),
            n_days=n_days,
            anchor_name="first eligible log timestamp in the course",
            anchor_value=t0.strftime("%Y-%m-%dT%H:%M:%S"),
            categories=present,
            display=display,
            contributors=contributors,
            availability=availability,
            unmapped_events=bad_time,
        ))
        print("kdd", course[:8], "days", n_days, "cats", len(present), flush=True)
    if units:
        for u in units[1:]:
            u.unmapped_events = 0
    return units
