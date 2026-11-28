"""Invariants for unsuppressed tables. No suppression and no answerability labels.

Raw reconstruction is independent of the adapters: it recomputes grain-1
display and contributor counts from the source files and compares them to
the long table.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from smallgroup.paths import ASSISTMENTS_FILE, KDD_DIR, OULAD_DIR, ROOT, TABLES

OUT = TABLES
OULAD = OULAD_DIR
KDD = KDD_DIR
ASSIST = ASSISTMENTS_FILE
KDD_EVENTS = ["access", "discussion", "nagivate", "page_close", "problem", "video", "wiki"]
ASSIST_TYPES = ["algebra", "choose_1", "choose_n", "fill_in_1", "open_response", "rank"]


def add(rows, name, dataset, scope, expected, observed, ok, details=""):
    rows.append({
        "test_name": name,
        "dataset": dataset,
        "scope": scope,
        "expected": expected,
        "observed": observed,
        "status": "PASS" if ok else "FAIL",
        "details": details,
    })


def structural(cells, index, avail):
    rows = []
    forbidden = {"primary_suppressed", "complementary_suppressed", "policy", "visibility", "answerability"}
    leaked_cols = sorted(forbidden & set(cells.columns) | (forbidden & set(avail.columns)))
    add(rows, "no_suppression_columns", "ALL", "cells and mask", "none", str(leaked_cols), not leaked_cols)

    key = ["dataset", "reporting_unit", "grain", "time_bin_index", "category"]
    dup = int(cells.duplicated(key).sum())
    add(rows, "unique_cell_keys", "ALL", "cells", "0 duplicate keys", dup, dup == 0)

    for dataset, part in cells.groupby("dataset"):
        disp_ok = bool(part.display_value.isna().sum() == 0 and np.issubdtype(part.display_value.dtype, np.integer) and (part.display_value >= 0).all())
        add(rows, "display_nonnegative_int", dataset, "all cells", "display>=0 integer", "ok" if disp_ok else "not ok", disp_ok)
        con_ok = bool(part.contributor_count.isna().sum() == 0 and np.issubdtype(part.contributor_count.dtype, np.integer) and (part.contributor_count >= 0).all())
        add(rows, "contributor_nonnegative_int", dataset, "all cells", "contributors>=0 integer", "ok" if con_ok else "not ok", con_ok)
        over = int((part.contributor_count > part.display_value).sum())
        add(rows, "contributor_le_display", dataset, "all cells", "0 cells with contributors>display", over, over == 0)
        zero_bad = int(((part.display_value == 0) & (part.contributor_count != 0)).sum())
        add(rows, "zero_display_has_zero_contributors", dataset, "all cells", "0", zero_bad, zero_bad == 0)
        add(rows, "no_nan_display", dataset, "all cells", "0 nan", int(part.display_value.isna().sum()), part.display_value.isna().sum() == 0)

        spans = part.drop_duplicates(["reporting_unit", "grain", "time_bin_index"]).sort_values(["reporting_unit", "grain", "time_bin_start"])
        spans["prev_end"] = spans.groupby(["reporting_unit", "grain"])["time_bin_end"].shift(1)
        overlap = int((spans["time_bin_start"] < spans["prev_end"]).sum())
        gap = int((spans["time_bin_start"] > spans["prev_end"]).sum())
        add(rows, "bins_do_not_overlap", dataset, "unit-grain", "0 overlaps", overlap, overlap == 0)
        add(rows, "bins_are_contiguous", dataset, "unit-grain", "0 gaps", gap, gap == 0)
        day_bad = int((spans.time_bin_days != spans.time_bin_end - spans.time_bin_start).sum())
        add(rows, "bin_day_count_matches_span", dataset, "unit-grain", "0", day_bad, day_bad == 0)

        elig = index.loc[(index.dataset == dataset) & (index.eligible_for_analysis)]
        short = int((elig.n_time_bins < 2).sum())
        add(rows, "eligible_tables_have_at_least_two_bins", dataset, "eligible index", "0 short", short, short == 0)

        mask = avail.loc[avail.dataset == dataset]
        eligible_pairs = set(zip(mask.loc[mask.eligible, "reporting_unit"], mask.loc[mask.eligible, "category"]))
        ineligible_pairs = set(zip(mask.loc[~mask.eligible, "reporting_unit"], mask.loc[~mask.eligible, "category"]))
        present = set(zip(part.reporting_unit, part.category))
        add(rows, "ineligible_series_absent", dataset, "cells vs mask", "0 leaked", len(ineligible_pairs & present), len(ineligible_pairs & present) == 0)
        missing_cats = eligible_pairs - present
        add(rows, "eligible_categories_present", dataset, "cells vs mask", "0 missing", len(missing_cats), len(missing_cats) == 0)

        per = part.groupby(["reporting_unit", "grain", "category"]).size().rename("n")
        expected_bins = index.loc[index.dataset == dataset, ["reporting_unit", "grain", "n_time_bins"]]
        per = per.reset_index().merge(expected_bins, on=["reporting_unit", "grain"], how="left")
        incomplete = int((per.n != per.n_time_bins).sum())
        add(rows, "eligible_category_in_every_bin", dataset, "eligible tables", "0 incomplete columns", incomplete, incomplete == 0)

        counted = part.groupby(["reporting_unit", "grain"]).size().rename("n").reset_index()
        idx = index.loc[index.dataset == dataset, ["reporting_unit", "grain", "n_cells", "n_categories", "n_time_bins"]]
        joined = idx.merge(counted, on=["reporting_unit", "grain"], how="left")
        shape_bad = int((joined.n.fillna(-1) != joined.n_cells).sum() + (joined.n_cells != joined.n_categories * joined.n_time_bins).sum())
        add(rows, "table_shape_matches_index_and_mask", dataset, "index", "0 shape mismatches", shape_bad, shape_bad == 0)

    return rows


def _rollup_display(cells):
    rows = []
    g1 = cells.loc[cells.grain == 1, ["dataset", "reporting_unit", "category", "time_bin_index", "display_value", "contributor_count"]].copy()
    for width in (2, 4):
        g1["rolled"] = g1["time_bin_index"] // width
        summed = g1.groupby(["dataset", "reporting_unit", "category", "rolled"], as_index=False)["display_value"].sum()
        wide = cells.loc[cells.grain == width, ["dataset", "reporting_unit", "category", "time_bin_index", "display_value"]]
        merged = wide.merge(summed, left_on=["dataset", "reporting_unit", "category", "time_bin_index"], right_on=["dataset", "reporting_unit", "category", "rolled"], how="outer", suffixes=("_table", "_from_g1"))
        bad = int((merged.display_value_table.fillna(-1) != merged.display_value_from_g1.fillna(-2)).sum())
        add(rows, "wider_grain_display_is_sum_of_base_bins", "ALL", f"grain {width}", "0 mismatches", bad, bad == 0)
    return rows


def _sample_ids(index, dataset):
    sub = index.loc[(index.dataset == dataset) & (index.grain == 1)].sort_values(["n_cells", "reporting_unit"])
    ids = sub.reporting_unit.tolist()
    n = len(ids)
    chosen = []
    for i in (0, n // 2, n - 1):
        if ids[i] not in chosen:
            chosen.append(ids[i])
    # Fixed positions first, then the next unused units in size order, until
    # there are 13 or the dataset has no further units.
    for k in range(1, n):
        j = int(round(k * (n - 1) / max(n - 1, 1)))
        if ids[j] not in chosen:
            chosen.append(ids[j])
        if len(chosen) >= 13:
            break
    if len(chosen) < 13:
        for unit in ids:
            if unit not in chosen:
                chosen.append(unit)
            if len(chosen) >= 13:
                break
    return chosen


def _compare_frame(table, recomputed, dataset, scope):
    key = ["reporting_unit", "category", "time_bin_index"]
    merged = table.merge(recomputed, on=key, how="outer", suffixes=("_table", "_raw"))
    disp_bad = int((merged.display_value_table.fillna(-1) != merged.display_value_raw.fillna(-2)).sum())
    con_bad = int((merged.contributor_count_table.fillna(-1) != merged.contributor_count_raw.fillna(-2)).sum())
    return disp_bad, con_bad, len(merged)


def oulad_reconstruct(cells):
    courses = pd.read_csv(OULAD / "courses.csv")
    info = pd.read_csv(OULAD / "studentInfo.csv", usecols=["code_module", "code_presentation", "id_student"])
    reg = pd.read_csv(OULAD / "studentRegistration.csv")
    vle = pd.read_csv(OULAD / "vle.csv", usecols=["id_site", "code_module", "code_presentation", "activity_type"])
    sv = pd.read_csv(OULAD / "studentVle.csv", usecols=["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"])
    keys = ["code_module", "code_presentation"]
    cohort = info.merge(reg, on=[*keys, "id_student"], how="left").merge(courses, on=keys, how="left")
    cohort["reporting_unit"] = cohort.code_module + "/" + cohort.code_presentation
    null_type = int(vle.activity_type.isna().sum())
    null_click = int(sv.sum_click.isna().sum())
    before_start = int((sv.date < 0).sum())
    sv = sv.loc[sv.date >= 0]
    merged = sv.merge(vle, on=["id_site", *keys], how="left")
    unmapped_type = int(merged.activity_type.isna().sum())
    merged = merged.loc[merged.activity_type.notna() & merged.sum_click.notna() & (merged.sum_click > 0)]
    merged = merged.merge(
        cohort[[*keys, "id_student", "date_registration", "date_unregistration", "module_presentation_length", "reporting_unit"]],
        on=[*keys, "id_student"],
        how="left",
    )
    outside_cohort = int(merged.module_presentation_length.isna().sum())
    merged = merged.loc[merged.module_presentation_length.notna()].copy()
    length = merged.module_presentation_length.astype(int)
    week = (merged.date // 7).astype(int)
    n_base = (length + 6) // 7
    start = 7 * week
    end = np.minimum(7 * week + 6, length - 1)
    reg_ok = merged.date_registration.isna() | (merged.date_registration <= start)
    unreg_ok = merged.date_unregistration.isna() | (merged.date_unregistration > end)
    keep = (week < n_base) & (start <= length - 1) & reg_ok & unreg_ok
    dropped_ineligible_week = int((~keep).sum())
    merged = merged.loc[keep].copy()
    merged["time_bin_index"] = week.loc[keep].to_numpy()
    merged["category"] = merged.activity_type
    grouped = merged.groupby(["reporting_unit", "category", "time_bin_index"], sort=False)
    recomputed = grouped["sum_click"].sum().rename("display_value_raw").to_frame()
    recomputed["contributor_count_raw"] = grouped["id_student"].nunique()
    recomputed = recomputed.reset_index()
    table = cells.loc[(cells.dataset == "OULAD") & (cells.grain == 1) & (cells.display_value > 0), ["reporting_unit", "category", "time_bin_index", "display_value", "contributor_count"]]
    # zeros are structural and are not in the raw aggregate; compare positive cells and require no extra raw cells
    disp_bad, con_bad, _ = _compare_frame(
        table.rename(columns={"display_value": "display_value_table", "contributor_count": "contributor_count_table"}),
        recomputed,
        "OULAD",
        "grain 1",
    )
    total_table = int(cells.loc[(cells.dataset == "OULAD") & (cells.grain == 1), "display_value"].sum())
    total_raw = int(recomputed.display_value_raw.sum())
    details = (
        f"null activity_type in vle {null_type}; null sum_click {null_click}; "
        f"date<0 excluded {before_start}; unmapped site {unmapped_type}; "
        f"clicks outside studentInfo cohort {outside_cohort}; "
        f"ineligible registration-week rows excluded {dropped_ineligible_week}; "
        f"grain1 display sum table {total_table} raw {total_raw}"
    )
    return disp_bad, con_bad, total_table == total_raw, details


def _kdd_frame():
    frames = []
    for path in (KDD / "log_train.csv", KDD / "test" / "log_test.csv"):
        part = pd.read_csv(path, usecols=["enrollment_id", "course_id", "time", "event"])
        part["split_file"] = path.name
        frames.append(part)
    log = pd.concat(frames, ignore_index=True)
    log["key"] = log.enrollment_id.astype(str) + "|" + log.time.astype(str) + "|" + log.event.astype(str)
    # object is part of the event key; reload it for the duplicate definition used by the adapter
    return log


def kdd_reconstruct(cells):
    frames = []
    for path in (KDD / "log_train.csv", KDD / "test" / "log_test.csv"):
        part = pd.read_csv(path, usecols=["enrollment_id", "course_id", "time", "event", "object"])
        part["split_file"] = path.name
        frames.append(part)
    log = pd.concat(frames, ignore_index=True)
    key_cols = ["enrollment_id", "time", "event", "object"]
    train_keys = set(map(tuple, log.loc[log.split_file == "log_train.csv", key_cols].itertuples(index=False, name=None)))
    test_keys = set(map(tuple, log.loc[log.split_file == "log_test.csv", key_cols].itertuples(index=False, name=None)))
    cross = len(train_keys & test_keys)
    del train_keys, test_keys
    before = len(log)
    log = log.drop_duplicates(key_cols)
    dropped = before - len(log)
    log["ts"] = pd.to_datetime(log["time"], format="%Y-%m-%dT%H:%M:%S", errors="coerce")
    bad_time = int(log.ts.isna().sum())
    unknown = sorted(set(log.event) - set(KDD_EVENTS))
    log = log.loc[log.ts.notna() & log.event.isin(KDD_EVENTS)].copy()
    anchors = log.groupby("course_id").ts.agg(["min", "max"])
    log = log.merge(anchors, left_on="course_id", right_index=True, how="left")
    day = ((log.ts - log["min"]).dt.total_seconds() // 86400).astype(int)
    n_days = ((log["max"] - log["min"]).dt.total_seconds() // 86400).astype(int) + 1
    n_base = (n_days + 6) // 7
    week = day // 7
    keep = (day >= 0) & (week < n_base)
    outside = int((~keep).sum())
    log = log.loc[keep].copy()
    log["reporting_unit"] = log.course_id.astype(str)
    log["time_bin_index"] = week.loc[keep].to_numpy()
    log["category"] = log.event
    grouped = log.groupby(["reporting_unit", "category", "time_bin_index"], sort=False)
    recomputed = grouped.size().rename("display_value_raw").to_frame()
    recomputed["contributor_count_raw"] = grouped["enrollment_id"].nunique()
    recomputed = recomputed.reset_index()
    table = cells.loc[(cells.dataset == "KDD2015") & (cells.grain == 1) & (cells.display_value > 0), ["reporting_unit", "category", "time_bin_index", "display_value", "contributor_count"]]
    disp_bad, con_bad, _ = _compare_frame(
        table.rename(columns={"display_value": "display_value_table", "contributor_count": "contributor_count_table"}),
        recomputed,
        "KDD2015",
        "grain 1",
    )
    total_table = int(cells.loc[(cells.dataset == "KDD2015") & (cells.grain == 1), "display_value"].sum())
    total_raw = int(recomputed.display_value_raw.sum())
    details = (
        f"cross-split event-key overlap {cross}; duplicate keys dropped {dropped} of {before}; "
        f"unparsed time {bad_time}; unexpected events {unknown}; rows outside window {outside}; "
        f"grain1 display sum table {total_table} raw {total_raw}"
    )
    return disp_bad, con_bad, total_table == total_raw and cross == 0 and bad_time == 0 and not unknown, details, cross, dropped


def assist_reconstruct(cells):
    df = pd.read_csv(ASSIST, usecols=["user_id", "student_class_id", "start_time", "problem_type"])
    text = df.start_time.astype(str)
    ts = pd.to_datetime(text, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    miss = ts.isna()
    fractional = int(miss.sum())
    if miss.any():
        ts.loc[miss] = pd.to_datetime(text.loc[miss], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
    df["ts"] = ts
    bad_time = int(df.ts.isna().sum())
    empty_type = int(df.problem_type.isna().sum() + (df.problem_type.astype(str).str.strip() == "").sum())
    unknown = sorted(set(df.loc[df.problem_type.notna(), "problem_type"]) - set(ASSIST_TYPES))
    df = df.loc[df.ts.notna() & df.problem_type.notna() & (df.problem_type.astype(str).str.strip() != "")].copy()
    anchors = df.groupby("student_class_id").ts.agg(["min", "max"])
    df = df.merge(anchors, left_on="student_class_id", right_index=True, how="left")
    day = ((df.ts - df["min"]).dt.total_seconds() // 86400).astype(int)
    n_days = ((df["max"] - df["min"]).dt.total_seconds() // 86400).astype(int) + 1
    n_base = (n_days + 6) // 7
    week = day // 7
    keep = (day >= 0) & (week < n_base)
    outside = int((~keep).sum())
    df = df.loc[keep].copy()
    df["reporting_unit"] = df.student_class_id.astype(str)
    df["time_bin_index"] = week.loc[keep].to_numpy()
    df["category"] = df.problem_type
    grouped = df.groupby(["reporting_unit", "category", "time_bin_index"], sort=False)
    recomputed = grouped.size().rename("display_value_raw").to_frame()
    recomputed["contributor_count_raw"] = grouped["user_id"].nunique()
    recomputed = recomputed.reset_index()
    table = cells.loc[(cells.dataset == "ASSISTments2012_2013") & (cells.grain == 1) & (cells.display_value > 0), ["reporting_unit", "category", "time_bin_index", "display_value", "contributor_count"]]
    disp_bad, con_bad, _ = _compare_frame(
        table.rename(columns={"display_value": "display_value_table", "contributor_count": "contributor_count_table"}),
        recomputed,
        "ASSISTments2012_2013",
        "grain 1",
    )
    total_table = int(cells.loc[(cells.dataset == "ASSISTments2012_2013") & (cells.grain == 1), "display_value"].sum())
    total_raw = int(recomputed.display_value_raw.sum())
    n_classes_raw = int(df.student_class_id.nunique())
    details = (
        f"fractional-second rows parsed in the second format {fractional}; remaining unparsed {bad_time}; "
        f"empty problem_type {empty_type}; unexpected types {unknown}; rows outside window {outside}; "
        f"classes with a valid row {n_classes_raw}; grain1 display sum table {total_table} raw {total_raw}. "
        f"Display is the row count, not row count times attempt_count."
    )
    ok_tot = total_table == total_raw and bad_time == 0 and empty_type == 0 and not unknown
    return disp_bad, con_bad, ok_tot, details


def category_tests(cells, avail):
    rows = []
    freeze = pd.read_csv(ROOT / "config" / "category_freeze.csv")
    included = freeze.loc[freeze.include_exclude == "include"]
    renamed = int((included.raw_category != included.normalized_label).sum())
    add(rows, "category_normalization_one_to_one", "ALL", "category_freeze.csv", "0 renamed labels", renamed, renamed == 0)
    for dataset, raw_name in (("OULAD", "OULAD"), ("KDD2015", "KDD2015"), ("ASSISTments2012_2013", "ASSISTments2012_2013")):
        frozen = set(included.loc[included.dataset == raw_name, "raw_category"])
        used = set(cells.loc[cells.dataset == dataset, "category"])
        extra = sorted(used - frozen)
        add(rows, "table_categories_subset_of_freeze", dataset, "cells", "0 categories outside the freeze", str(extra), not extra)
    kdd_mask = set(avail.loc[avail.dataset == "KDD2015", "category"])
    add(rows, "kdd_page_close_included", "KDD2015", "mask", "page_close present", "page_close" in kdd_mask, "page_close" in kdd_mask)
    return rows


def sample_note(index):
    lines = []
    for dataset in ("OULAD", "KDD2015", "ASSISTments2012_2013"):
        ids = _sample_ids(index, dataset)
        lines.append(f"{dataset}: {len(ids)} deterministic units (smallest, median, largest, plus further evenly spaced): {', '.join(ids)}")
    return lines


def main():
    cells = pd.read_parquet(OUT / "CROSS_DATASET_TABLE_CELLS.parquet")
    index = pd.read_csv(OUT / "CROSS_DATASET_TABLE_INDEX.csv")
    avail = pd.read_parquet(OUT / "SERIES_AVAILABILITY_MASK.parquet")
    rows = structural(cells, index, avail)
    rows.extend(_rollup_display(cells))
    rows.extend(category_tests(cells, avail))

    print("reconstructing OULAD", flush=True)
    d_bad, c_bad, tot_ok, details = oulad_reconstruct(cells)
    add(rows, "raw_event_maps_to_one_grain1_cell", "OULAD", "all units grain 1", "0 display mismatches and totals equal", d_bad, d_bad == 0 and tot_ok, details)
    add(rows, "contributor_equals_distinct_ids", "OULAD", "all positive grain-1 cells", "0 contributor mismatches", c_bad, c_bad == 0, details)

    print("reconstructing KDD", flush=True)
    d_bad, c_bad, tot_ok, details, cross, dropped = kdd_reconstruct(cells)
    add(rows, "raw_event_maps_to_one_grain1_cell", "KDD2015", "all units grain 1", "0 display mismatches and totals equal", d_bad, d_bad == 0 and tot_ok, details)
    add(rows, "contributor_equals_distinct_ids", "KDD2015", "all positive grain-1 cells", "0 contributor mismatches", c_bad, c_bad == 0, details)
    add(rows, "no_train_test_duplicate_key", "KDD2015", "pooled logs", "0 shared event keys", cross, cross == 0, f"within-file duplicate keys dropped {dropped}")

    print("reconstructing ASSISTments", flush=True)
    d_bad, c_bad, tot_ok, details = assist_reconstruct(cells)
    add(rows, "raw_event_maps_to_one_grain1_cell", "ASSISTments2012_2013", "all units grain 1", "0 display mismatches and totals equal", d_bad, d_bad == 0 and tot_ok, details)
    add(rows, "contributor_equals_distinct_ids", "ASSISTments2012_2013", "all positive grain-1 cells", "0 contributor mismatches", c_bad, c_bad == 0, details)

    for dataset in ("OULAD", "KDD2015", "ASSISTments2012_2013"):
        ids = _sample_ids(index, dataset)
        add(rows, "deterministic_reconstruction_sample", dataset, "grain-1 units", "smallest, median, largest, plus >=10 further", len(ids), len(ids) >= 13, ", ".join(ids))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "TABLE_VALIDATION_RESULTS.csv", index=False)
    nfail = int((df.status != "PASS").sum())
    print(df[["test_name", "dataset", "status"]].to_string(index=False))
    print("FAILS", nfail)
    if nfail:
        sys.exit(1)


if __name__ == "__main__":
    main()
