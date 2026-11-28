"""OULAD learner states, registration eligibility, and report-axis helpers.

S1: the second week of two consecutive eligible weeks with no recorded clicks.
S2: a missed tutor-marked or computer-marked assessment while registered.
S4: unregistration inside the presentation window.
Examinations are excluded. Week w covers days 7w to 7w+6, shortened at the end.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from smallgroup.paths import OULAD_DIR as RAW

KEYS = ["code_module", "code_presentation", "id_student"]
SUBGROUPS = ["disability", "age_band", "highest_education", "imd_band", "region", "gender"]


def build():
    courses = pd.read_csv(RAW / "courses.csv")
    info = pd.read_csv(RAW / "studentInfo.csv")
    reg = pd.read_csv(RAW / "studentRegistration.csv")
    assessments = pd.read_csv(RAW / "assessments.csv")
    sa = pd.read_csv(RAW / "studentAssessment.csv", usecols=["id_assessment", "id_student", "date_submitted"])
    sv = pd.read_csv(
        RAW / "studentVle.csv",
        usecols=["code_module", "code_presentation", "id_student", "date", "sum_click"],
    )
    sv = sv.loc[sv["date"] >= 0]
    sv["week"] = (sv["date"] // 7).astype("int16")
    clicks = sv.groupby(KEYS + ["week"], observed=True)["sum_click"].sum().rename("clicks").reset_index()
    base = info.merge(reg, on=KEYS, how="left").merge(courses, on=["code_module", "code_presentation"], how="left")
    base["imd_band"] = base["imd_band"].fillna("__MISSING__")
    asmt = assessments.loc[assessments["assessment_type"].isin(["TMA", "CMA"]) & assessments["date"].notna()].copy()
    asmt["due_week"] = (asmt["date"] // 7).astype(int)
    submitted = sa[["id_assessment", "id_student"]].drop_duplicates()
    submitted["submitted"] = 1
    return base, clicks, asmt, submitted


def week_bounds(length, week):
    start = 7 * week
    end = min(7 * week + 6, int(length) - 1)
    return start, end


def eligible(reg_date, unreg, length, week):
    start, end = week_bounds(length, week)
    reg_ok = pd.isna(reg_date) | (reg_date <= start)
    unreg_ok = pd.isna(unreg) | (unreg > end)
    return np.asarray(reg_ok & unreg_ok & (start <= end))


def category_order(series: pd.Series) -> list[str]:
    ordered = []
    seen = set()
    missing = False
    for value in series.astype(str):
        if value == "__MISSING__":
            missing = True
            continue
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    if missing:
        ordered.append("__MISSING__")
    return ordered


def primary_mask(contributors, k):
    contributors = np.asarray(contributors)
    return (contributors > 0) & (contributors < k)


def bin_bool(week_bool, width):
    n_weeks = week_bool.shape[1]
    n_bins = int(np.ceil(n_weeks / width))
    out = np.zeros((week_bool.shape[0], n_bins), dtype=bool)
    for b in range(n_bins):
        out[:, b] = week_bool[:, b * width : (b + 1) * width].any(axis=1)
    return out


def bin_sum(week_counts, width):
    n_weeks = week_counts.shape[1]
    n_bins = int(np.ceil(n_weeks / width))
    out = np.zeros((week_counts.shape[0], n_bins), dtype=float)
    for b in range(n_bins):
        out[:, b] = week_counts[:, b * width : (b + 1) * width].sum(axis=1)
    return out
