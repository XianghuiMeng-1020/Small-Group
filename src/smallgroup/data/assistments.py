"""ASSISTments class × week × problem_type tables.

One raw row is one problem-log interaction. attempt_count is an attribute of
that row, not an extra event, so display is the row count.
"""

from __future__ import annotations


import pandas as pd

from smallgroup.data.cube import UnitCube, base_bin_count
from smallgroup.paths import ASSISTMENTS_FILE

RAW = ASSISTMENTS_FILE
TYPES = ["algebra", "choose_1", "choose_n", "fill_in_1", "open_response", "rank"]


def load_units():
    df = pd.read_csv(RAW, usecols=["user_id", "student_class_id", "start_time", "problem_type"])
    # Fractional seconds occur (for example 2012-09-03 14:18:36.278543). Inferring
    # one format from the no-fraction rows turns those clocks into nulls. Parse
    # both forms explicitly. A remaining null is a failure, not a zero.
    text = df["start_time"].astype(str)
    ts = pd.to_datetime(text, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    miss = ts.isna()
    if miss.any():
        ts.loc[miss] = pd.to_datetime(text.loc[miss], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
    df["ts"] = ts
    bad_time = int(df["ts"].isna().sum())
    if bad_time:
        raise RuntimeError(f"unparsed start_time rows: {bad_time}")
    empty_type = int(df["problem_type"].isna().sum() + (df["problem_type"].astype(str).str.strip() == "").sum())
    df = df.loc[df["problem_type"].notna() & (df["problem_type"].astype(str).str.strip() != "")]
    unknown = sorted(set(df["problem_type"]) - set(TYPES))
    if unknown:
        raise RuntimeError(f"unexpected problem_type: {unknown}")
    units = []
    for cid, part in df.groupby("student_class_id", sort=True):
        t0 = part["ts"].min()
        tmax = part["ts"].max()
        day = ((part["ts"] - t0).dt.total_seconds() // 86400).astype(int)
        n_days = int(((tmax - t0).total_seconds() // 86400) + 1)
        n_base = base_bin_count(n_days)
        part = part.assign(week=(day.to_numpy() // 7))
        part = part.loc[part["week"] < n_base]
        present = sorted(part["problem_type"].unique())
        availability = []
        for cat in TYPES:
            ok = cat in present
            availability.append({
                "dataset": "ASSISTments2012_2013",
                "reporting_unit": str(cid),
                "category": cat,
                "eligible": ok,
                "eligibility_basis": "observed-class-support: problem_type occurs at least once in this class window",
                "source_object_or_evidence": "2012-2013-data-with-predictions-4-final.csv problem_type",
                "reason_if_ineligible": "" if ok else "problem type never occurs in this class window; no external assignment schedule",
            })
        display = [[0] * len(present) for _ in range(n_base)]
        contributors = [[set() for _ in present] for _ in range(n_base)]
        index = {c: i for i, c in enumerate(present)}
        if len(part):
            grouped = part.groupby(["week", "problem_type"], sort=False)
            counts = grouped.size()
            ids = grouped["user_id"].agg(lambda s: set(s.tolist()))
            for (week, cat), total in counts.items():
                j = index[cat]
                display[int(week)][j] = int(total)
                contributors[int(week)][j] = set(int(x) for x in ids.loc[(week, cat)])
        units.append(UnitCube(
            dataset="ASSISTments2012_2013",
            reporting_unit=str(cid),
            n_days=n_days,
            anchor_name="first valid start_time in the class",
            anchor_value=t0.strftime("%Y-%m-%d %H:%M:%S"),
            categories=present,
            display=display,
            contributors=contributors,
            availability=availability,
            unmapped_events=bad_time + empty_type,
        ))
    if units:
        for u in units[1:]:
            u.unmapped_events = 0
        print("assist units", len(units), "bad_or_empty", units[0].unmapped_events, flush=True)
    return units
