"""OULAD activity-type tables. Does not touch S1/S2/S4."""

from __future__ import annotations


import numpy as np
import pandas as pd

from smallgroup.data.cube import UnitCube, base_bin_count
from smallgroup.paths import OULAD_DIR

RAW = OULAD_DIR


def _eligible_week(reg_date, unreg, length, week):
    start = 7 * week
    end = min(7 * week + 6, int(length) - 1)
    reg_ok = pd.isna(reg_date) | (reg_date <= start)
    unreg_ok = pd.isna(unreg) | (unreg > end)
    return reg_ok & unreg_ok & (start <= int(length) - 1)


def load_units():
    courses = pd.read_csv(RAW / "courses.csv")
    info = pd.read_csv(RAW / "studentInfo.csv", usecols=["code_module", "code_presentation", "id_student"])
    reg = pd.read_csv(RAW / "studentRegistration.csv")
    vle = pd.read_csv(RAW / "vle.csv", usecols=["id_site", "code_module", "code_presentation", "activity_type"])
    if vle["activity_type"].isna().any():
        raise RuntimeError("vle activity_type has nulls")
    sv = pd.read_csv(
        RAW / "studentVle.csv",
        usecols=["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"],
    )
    sv = sv.loc[sv["date"] >= 0]
    keys = ["code_module", "code_presentation"]
    merged = sv.merge(vle, on=["id_site", *keys], how="left")
    unmapped = int(merged["activity_type"].isna().sum())
    merged = merged.loc[merged["activity_type"].notna() & (merged["sum_click"] > 0)]
    base = info.merge(reg, on=[*keys, "id_student"], how="left").merge(courses, on=keys, how="left")
    all_types = sorted(vle["activity_type"].unique())
    units = []
    for (module, pres), cohort in base.groupby(keys, sort=True):
        length = int(cohort["module_presentation_length"].iloc[0])
        n_base = base_bin_count(length)
        present = sorted(vle.loc[(vle.code_module == module) & (vle.code_presentation == pres), "activity_type"].unique())
        unit_id = f"{module}/{pres}"
        availability = []
        for cat in all_types:
            ok = cat in present
            availability.append({
                "dataset": "OULAD",
                "reporting_unit": unit_id,
                "category": cat,
                "eligible": ok,
                "eligibility_basis": "vle.csv activity_type for this module-presentation",
                "source_object_or_evidence": "vle.csv",
                "reason_if_ineligible": "" if ok else "activity type is not in this presentation's VLE structure",
            })
        clicks = merged.loc[(merged.code_module == module) & (merged.code_presentation == pres)].copy()
        clicks["week"] = (clicks["date"] // 7).astype(int)
        clicks = clicks.loc[clicks["week"] < n_base]
        students = cohort["id_student"].to_numpy()
        reg_d = cohort["date_registration"].to_numpy()
        unreg = cohort["date_unregistration"].to_numpy()
        elig_rows = []
        for w in range(n_base):
            mask = _eligible_week(reg_d, unreg, length, w)
            elig_rows.append(pd.DataFrame({"id_student": students[np.asarray(mask)], "week": w}))
        elig = pd.concat(elig_rows, ignore_index=True) if elig_rows else pd.DataFrame(columns=["id_student", "week"])
        clicks = clicks.merge(elig.assign(_ok=1), on=["id_student", "week"], how="inner")
        display = [[0] * len(present) for _ in range(n_base)]
        contributors = [[set() for _ in present] for _ in range(n_base)]
        index = {c: i for i, c in enumerate(present)}
        if len(clicks):
            grouped = clicks.groupby(["week", "activity_type"], sort=False)
            sums = grouped["sum_click"].sum()
            ids = grouped["id_student"].agg(lambda s: set(s.tolist()))
            for (week, cat), total in sums.items():
                j = index[cat]
                display[int(week)][j] = int(total)
                contributors[int(week)][j] = set(ids.loc[(week, cat)])
        units.append(UnitCube(
            dataset="OULAD",
            reporting_unit=unit_id,
            n_days=length,
            anchor_name="official module-presentation day 0",
            anchor_value="OULAD date 0, the presentation start in courses.csv",
            categories=present,
            display=display,
            contributors=contributors,
            availability=availability,
            unmapped_events=unmapped,
        ))
        print("oulad", unit_id, "cats", len(present), "days", length, flush=True)
    # unmapped is global; store on first unit only, zero elsewhere so the sum is the global count
    if units:
        for u in units[1:]:
            u.unmapped_events = 0
    return units
