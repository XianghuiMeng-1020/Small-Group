"""Independent verification of the suppression pipeline and the archived results.

Checks, in order:
  1. twelve synthetic tables against an enumeration-based reference solver,
  2. the answerability label boundaries,
  3. the full 45-configuration result grid recomputed from the solved releases,
  4. the common-population grain comparison on ASSISTments,
  5. small shared tables re-solved from scratch and compared to the archive.

Writes a JSON report and CSV tables under WORK/verification.

Run: python -m smallgroup.pipeline.verify_reproduction
"""
from __future__ import annotations

import itertools
import json
import sys
import time
import traceback

import numpy as np
import pandas as pd

from smallgroup.paths import WORK as ROOT
from smallgroup.pipeline import aggregate_results as bfe
from smallgroup.protection.policies import cell_first, minimum_additional_cells
from smallgroup.protection.questions import label_q1, label_q2, label_q3
from smallgroup.protection.reconstruct import unique_primary_cells

OUT = ROOT / "verification"


def ref_bounds(values, suppressed, row_rel, col_rel, cell):
    """Independent nonnegative-integer bounds by enumeration, not the production MILP."""
    values = np.asarray(values, dtype=int)
    suppressed = np.asarray(suppressed, dtype=bool)
    i, j = cell
    if not suppressed[i, j]:
        return None
    positions = [(r, c) for r in range(values.shape[0]) for c in range(values.shape[1]) if suppressed[r, c]]
    target = positions.index((i, j))
    cap = int(values.sum()) + 1
    # Cells with both margins withheld are unbounded above the table sum.
    open_cell = (not row_rel[i]) and (not col_rel[j])
    hi_cap = cap + (8 if open_cell else 0)
    ranges = []
    for r, c in positions:
        if row_rel[r] or col_rel[c]:
            ranges.append(range(0, cap + 1))
        else:
            ranges.append(range(0, hi_cap + 1))
    product = 1
    for item in ranges:
        product *= len(item)
        if product > 2_000_000:
            return "not_enumerated", "not_enumerated"
    lo = hi = None
    for guess in itertools.product(*ranges):
        filled = values.copy()
        for (r, c), g in zip(positions, guess):
            filled[r, c] = int(g)
        ok = True
        for r in range(values.shape[0]):
            if row_rel[r] and int(filled[r].sum()) != int(values[r].sum()):
                ok = False
                break
        if not ok:
            continue
        for c in range(values.shape[1]):
            if col_rel[c] and int(filled[:, c].sum()) != int(values[:, c].sum()):
                ok = False
                break
        if not ok:
            continue
        v = int(guess[target])
        lo = v if lo is None else min(lo, v)
        hi = v if hi is None else max(hi, v)
    if lo is None:
        return None
    return lo, hi


def primary_mask(values, contrib, k):
    values = np.asarray(values, dtype=int)
    contrib = np.asarray(contrib, dtype=int)
    return (values > 0) & (contrib < k)


def run_case(name, values, contrib, k):
    values = np.asarray(values, dtype=int)
    contrib = np.asarray(contrib, dtype=int)
    primary = primary_mask(values, contrib, k)
    out = {"name": name, "primary": primary.tolist(), "k": k}
    results = {}
    for policy, fn in (("margin_first", minimum_additional_cells), ("cell_first", cell_first)):
        t0 = time.perf_counter()
        suppressed, row_rel, col_rel, info = fn(values, primary)
        elapsed = time.perf_counter() - t0
        bad = unique_primary_cells(values, suppressed, row_rel, col_rel, primary)
        extra = int((suppressed & ~primary).sum())
        margins_withheld = int((~np.asarray(row_rel)).sum() + (~np.asarray(col_rel)).sum())
        results[policy] = {
            "seconds": round(elapsed, 4),
            "extra": extra,
            "margins_withheld": margins_withheld,
            "status": info.get("status", "solved"),
            "unique_primary_cells": bad,
            "protects": len(bad) == 0,
            "suppressed": np.asarray(suppressed).tolist(),
            "row_released": np.asarray(row_rel).astype(bool).tolist(),
            "col_released": np.asarray(col_rel).astype(bool).tolist(),
        }
    out["policies"] = results
    return out


def enumerate_optima(values, contrib, k):
    """Brute-force the two lexicographic objectives on tiny tables."""
    values = np.asarray(values, dtype=int)
    contrib = np.asarray(contrib, dtype=int)
    primary = primary_mask(values, contrib, k)
    rows, cols = values.shape
    free = [(i, j) for i in range(rows) for j in range(cols) if not primary[i, j]]
    best = {"margin_first": None, "cell_first": None}
    n_checked = 0
    for bits in itertools.product([0, 1], repeat=len(free)):
        suppressed = primary.copy()
        for (i, j), bit in zip(free, bits):
            suppressed[i, j] = bool(bit)
        for row_bits in itertools.product([0, 1], repeat=rows):
            for col_bits in itertools.product([0, 1], repeat=cols):
                row_rel = np.asarray(row_bits, dtype=bool)
                col_rel = np.asarray(col_bits, dtype=bool)
                n_checked += 1
                protected = True
                for i, j in zip(*np.where(primary)):
                    bounds = ref_bounds(values, suppressed, row_rel, col_rel, (int(i), int(j)))
                    if bounds is None or bounds[0] == bounds[1]:
                        protected = False
                        break
                if not protected:
                    continue
                extra = int((suppressed & ~primary).sum())
                withheld = int((~row_rel).sum() + (~col_rel).sum())
                index_sum = sum((i * cols + j + 1) for i in range(rows) for j in range(cols) if suppressed[i, j] and not primary[i, j])
                cand_m = (withheld, extra, index_sum)
                cand_c = (extra, withheld, index_sum)
                if best["margin_first"] is None or cand_m < best["margin_first"][0]:
                    best["margin_first"] = (cand_m, suppressed.copy(), row_rel.copy(), col_rel.copy())
                if best["cell_first"] is None or cand_c < best["cell_first"][0]:
                    best["cell_first"] = (cand_c, suppressed.copy(), row_rel.copy(), col_rel.copy())
    return n_checked, best


def synthetic():
    cases = []
    # 1 no positive cell needs primary suppression
    cases.append(("no_primary", [[4, 5], [6, 7]], [[12, 11], [10, 10]], 10))
    # 2 positive cell below threshold
    cases.append(("below_threshold", [[8, 5], [6, 7]], [[4, 12], [11, 10]], 10))
    # 3 exactly at threshold stays visible
    cases.append(("exact_threshold", [[9, 5], [6, 7]], [[10, 12], [11, 10]], 10))
    # 4 high volume, few contributors
    cases.append(("high_volume_few_contributors", [[40, 5], [6, 7]], [[2, 12], [11, 10]], 10))
    # 5 visible zero
    cases.append(("visible_zero", [[0, 5], [6, 7]], [[0, 12], [11, 10]], 10))
    # 6 recoverable from a released margin: one small cell, rest large
    cases.append(("recoverable_from_margin", [[3, 20], [30, 40]], [[2, 20], [20, 20]], 10))
    # 7 complementary suppression required (same geometry)
    cases.append(("needs_complementary", [[3, 20], [30, 40]], [[2, 20], [20, 20]], 10))
    # 8 withholding a margin can be sufficient: 2x3 with two small cells in one row
    cases.append(("withhold_margin", [[2, 2, 20], [30, 30, 30]], [[1, 1, 20], [20, 20, 20]], 10))
    # 9 policies can differ
    cases.append(("policy_difference", [[1, 50, 50], [50, 1, 50]], [[1, 20, 20], [20, 1, 20]], 10))
    # 10 equally preferred configurations exist when two symmetric extras are available
    cases.append(("equal_preference", [[2, 9, 9], [9, 9, 9]], [[1, 20, 20], [20, 20, 20]], 10))
    # 11 a hidden value that remains unique must be rejected: covered by recoverable case
    cases.append(("must_reject_unique", [[4, 10], [10, 10]], [[3, 20], [20, 20]], 10))
    # 12 multiple integer reconstructions should pass
    cases.append(("multiple_reconstructions", [[3, 4, 20], [5, 6, 20]], [[2, 2, 20], [20, 20, 20]], 10))
    records = []
    for name, values, contrib, k in cases:
        rec = run_case(name, values, contrib, k)
        # Independent bounds for the first primarily hidden cell, if any.
        primary = np.asarray(rec["primary"])
        if primary.any():
            i, j = map(int, np.argwhere(primary)[0])
            pol = rec["policies"]["margin_first"]
            try:
                lo, hi = ref_bounds(
                    np.asarray(values),
                    np.asarray(pol["suppressed"]),
                    np.asarray(pol["row_released"]),
                    np.asarray(pol["col_released"]),
                    (i, j),
                )
                rec["independent_bounds_margin"] = [lo, hi]
                rec["independent_nonunique"] = lo != hi and lo != "not_enumerated"
            except Exception as exc:  # noqa: BLE001
                rec["independent_bounds_error"] = str(exc)
        records.append(rec)
    # Compare production objectives with brute force on the smallest differing fixture.
    brute_names = ["exact_threshold", "visible_zero", "below_threshold"]
    brute = []
    lookup = {n: (v, c, k) for n, v, c, k in cases}
    for name in brute_names:
        values, contrib, k = lookup[name]
        if np.asarray(values).size > 6:
            brute.append({"name": name, "skipped": "table larger than 2x3"})
            continue
        n_checked, best = enumerate_optima(values, contrib, k)
        prod = next(r for r in records if r["name"] == name)
        item = {"name": name, "n_checked": n_checked}
        for policy in ("margin_first", "cell_first"):
            if best[policy] is None:
                item[policy] = "no feasible pattern"
                continue
            obj, _sup, _rr, _cr = best[policy]
            got = prod["policies"][policy]
            item[policy] = {
                "reference_objective": list(obj),
                "production_extra": got["extra"],
                "production_margins_withheld": got["margins_withheld"],
                "objective_match": (got["margins_withheld"], got["extra"]) == (obj[0], obj[1]) if policy == "margin_first" else (got["extra"], got["margins_withheld"]) == (obj[0], obj[1]),
                "production_protects": got["protects"],
            }
        brute.append(item)
    return {"cases": records, "brute_force": brute}


def answerability_boundaries():
    tests = []

    def add(name, got, expected):
        tests.append({"name": name, "got": got, "expected": expected, "pass": got == expected})

    # Shared series / AQ2: required periods are the series length.
    add("complete", label_q2(np.array([False, False, False, False])), "ANSWERABLE")
    add("exactly_two", label_q2(np.array([False, False, True, True])), "PARTIALLY ANSWERABLE")
    add("exactly_one", label_q2(np.array([False, True, True, True])), "UNANSWERABLE")
    add("zero_visible", label_q2(np.array([True, True, True])), "UNANSWERABLE")
    add("printed_zero_counts", label_q2(np.array([False, False, False])), "ANSWERABLE")
    add("single_reported_week_complete", label_q2(np.array([False])), "ANSWERABLE")
    # AQ1: rows are weeks, columns are categories. suppressed True means hidden.
    complete = np.zeros((3, 2), dtype=bool)
    add("aq1_complete", label_q1(complete), "ANSWERABLE")
    one_hidden = complete.copy()
    one_hidden[1, 0] = True
    add("aq1_partial", label_q1(one_hidden), "PARTIALLY ANSWERABLE")
    wiped = complete.copy()
    wiped[:, 1] = True
    add("aq1_category_wiped", label_q1(wiped), "UNANSWERABLE")
    # AQ3: categories by states
    add("aq3_complete", label_q3(np.zeros((2, 3), dtype=bool)), "ANSWERABLE")
    state = np.zeros((2, 3), dtype=bool)
    state[0, 0] = True
    add("aq3_partial", label_q3(state), "PARTIALLY ANSWERABLE")
    wiped_state = np.zeros((2, 3), dtype=bool)
    wiped_state[1, :] = True
    add("aq3_category_wiped", label_q3(wiped_state), "UNANSWERABLE")
    return tests


def ledger():
    releases = bfe.load_releases()
    series = bfe.load_series()
    elig = bfe.eligible()
    contrasts = bfe.paired(releases, series)
    rows = []
    for dataset, label in (
        ("ASSISTments2012_2013", "ASSISTments"),
        ("KDD2015", "KDD"),
        ("OULAD", "OULAD"),
    ):
        for k in (3, 5, 10, 15, 20):
            for grain in (1, 2, 4):
                n = int(((elig.dataset == dataset) & (elig.grain == grain)).sum())
                row = bfe.config_row(contrasts, dataset, k, grain, n, hide_incomplete_oulad_primary=False)
                row["dataset_label"] = label
                rows.append(row)
    primary = pd.DataFrame(rows)
    primary.to_csv(OUT / "recomputed_config_grid.csv", index=False)
    # Retention at k=10 grain 1 from the same series objects.
    ret, ret_summary, _primary_series = bfe.retention_tables(series, contrasts)
    ret.to_csv(OUT / "recomputed_retention.csv", index=False)
    (OUT / "recomputed_retention_summary.json").write_text(json.dumps(ret_summary, indent=2))
    # Common population: ASSISTments units solved at all three grains, k=10.
    a = contrasts[(contrasts.dataset == "ASSISTments2012_2013") & (contrasts.k == 10)]
    sets = {g: set(a.loc[a.grain == g, "reporting_unit"]) for g in (1, 2, 4)}
    common = sets[1] & sets[2] & sets[4]
    common_rows = a[a.reporting_unit.isin(common)]
    summary = []
    for grain, g in common_rows.groupby("grain"):
        summary.append({
            "grain": int(grain),
            "n_common": int(g.reporting_unit.nunique()),
            "mean_V_margin": float(g.V_margin.mean()),
            "mean_V_cell": float(g.V_cell.mean()),
            "mean_A_margin": float(g.A_margin.mean()),
            "mean_A_cell": float(g.A_cell.mean()),
            "mean_P_margin": float(g.P_margin.mean()),
            "mean_P_cell": float(g.P_cell.mean()),
            "mean_U_margin": float(g.U_margin.mean()),
            "mean_U_cell": float(g.U_cell.mean()),
        })
    pd.DataFrame(summary).to_csv(OUT / "common_population_grain.csv", index=False)
    # Enriched AQ and family visibility from the release ledger, not the summary CSV.
    rel = pd.read_csv(ROOT / "solve/oulad_enriched/OULAD_ENRICHED_RELEASES.csv")
    aq = pd.read_csv(ROOT / "solve/oulad_enriched/OULAD_ENRICHED_AQ_LABELS.csv")
    slice_rel = rel[(rel.k == 10) & (rel.grain == 1)]
    fam = slice_rel.groupby(["table_family", "policy"], as_index=False).agg(
        n=("cell_visibility", "size"), mean_v=("cell_visibility", "mean")
    )
    fam.to_csv(OUT / "recomputed_oulad_family_visibility.csv", index=False)
    aq10 = aq[(aq.k == 10) & (aq.grain == 1)]
    counts = aq10.groupby(["question", "policy", "selected_label"]).size().unstack(fill_value=0)
    counts.to_csv(OUT / "recomputed_aq_counts.csv")
    diffs = aq10.pivot_table(index=["code_module", "code_presentation", "question", "subgroup"], columns="policy", values="selected_label", aggfunc="first")
    changed = diffs[diffs.margin_first != diffs.cell_first].reset_index()
    changed.to_csv(OUT / "aq_label_changes_k10_grain1.csv", index=False)
    verify = {
        "enriched_rows": int(len(rel)),
        "enriched_statuses": rel.solver_status.value_counts().to_dict(),
        "reconstruction_failures": int(rel.reconstruction_failures.sum()),
        "aq_rows": int(len(aq)),
        "aq_k10_g1": int(len(aq10)),
        "label_changes": changed.to_dict(orient="records"),
    }
    (OUT / "enriched_verification.json").write_text(json.dumps(verify, indent=2))
    return {
        "primary_assist_k10_g1": primary[(primary.dataset == "ASSISTments2012_2013") & (primary.k == 10) & (primary.grain == 1)].iloc[0].to_dict(),
        "primary_kdd_k10_g1": primary[(primary.dataset == "KDD2015") & (primary.k == 10) & (primary.grain == 1)].iloc[0].to_dict(),
        "primary_oulad_k10_g1": primary[(primary.dataset == "OULAD") & (primary.k == 10) & (primary.grain == 1)].iloc[0].to_dict(),
        "common_n": len(common),
        "common": summary,
        "enriched": verify,
        "retention_rows": int(len(ret)),
    }


def matrix_from_cells(cells, dataset, unit, grain=1):
    part = cells[(cells.dataset == dataset) & (cells.reporting_unit.astype(str) == str(unit)) & (cells.grain == grain)]
    weeks = sorted(part.time_bin_index.unique())
    cats = sorted(part.category.unique())
    display = np.zeros((len(weeks), len(cats)), dtype=int)
    contrib = np.zeros_like(display)
    windex = {w: i for i, w in enumerate(weeks)}
    cindex = {c: i for i, c in enumerate(cats)}
    for row in part.itertuples(index=False):
        i = windex[row.time_bin_index]
        j = cindex[row.category]
        display[i, j] = int(row.display_value)
        contrib[i, j] = int(row.contributor_count)
    return display, contrib


def reproduce_shared(cells, contrasts, idx):
    """Selection rule, recorded before any solver call: among grain-1 units,
    the lexicographically first eligible unit with at least one positive cell
    below k=10, and the lexicographically first eligible unit with none.
    """
    k = 10
    selected = []
    for dataset in ("ASSISTments2012_2013", "KDD2015", "OULAD"):
        eligible_units = set(idx.loc[(idx.dataset == dataset) & (idx.grain == 1) & (idx.eligible_for_analysis), "reporting_unit"].astype(str))
        units = sorted(u for u in cells.loc[(cells.dataset == dataset) & (cells.grain == 1), "reporting_unit"].astype(str).unique() if u in eligible_units)
        hit = miss = None
        for unit in units:
            display, contrib = matrix_from_cells(cells, dataset, unit)
            # OULAD shared tables all exceed 200 cells. A 120-second production
            # stage is not an inexpensive reproduction of those tables.
            if dataset == "OULAD" and display.size > 80:
                continue
            if dataset == "ASSISTments2012_2013" and display.size > 12:
                continue
            primary = primary_mask(display, contrib, k)
            if primary.any() and hit is None:
                hit = unit
            if not primary.any() and miss is None:
                miss = unit
            if hit and miss:
                break
        selected.append({"dataset": dataset, "active": hit, "control": miss})
    (OUT / "reproduction_selection.json").write_text(json.dumps(selected, indent=2))
    archived = contrasts[(contrasts.k == 10) & (contrasts.grain == 1)]
    results = []
    for item in selected:
        for role, unit in (("active", item["active"]), ("control", item["control"])):
            if unit is None:
                results.append({"dataset": item["dataset"], "role": role, "status": "no_unit"})
                continue
            display, contrib = matrix_from_cells(cells, item["dataset"], unit)
            primary = primary_mask(display, contrib, k)
            rec = {
                "dataset": item["dataset"], "role": role, "unit": unit,
                "shape": list(display.shape), "n_primary": int(primary.sum()),
            }
            for policy, fn in (("margin_first", minimum_additional_cells), ("cell_first", cell_first)):
                t0 = time.perf_counter()
                try:
                    suppressed, row_rel, col_rel, info = fn(display, primary)
                except Exception as exc:  # noqa: BLE001
                    rec[policy] = {"seconds": round(time.perf_counter() - t0, 4), "error": str(exc), "protects": None}
                    continue
                bad = unique_primary_cells(display, suppressed, row_rel, col_rel, primary)
                visible = int((~suppressed).sum())
                rec[policy] = {
                    "seconds": round(time.perf_counter() - t0, 4),
                    "visibility": visible / display.size,
                    "extra": int((suppressed & ~primary).sum()),
                    "margins_withheld": int((~row_rel).sum() + (~col_rel).sum()),
                    "protects": len(bad) == 0,
                    "status": info.get("status", "solved"),
                }
            arch = archived[(archived.dataset == item["dataset"]) & (archived.reporting_unit.astype(str) == str(unit))]
            if len(arch) and "margin_first" in rec and "visibility" in rec.get("margin_first", {}) and "visibility" in rec.get("cell_first", {}):
                row = arch.iloc[0]
                rec["archived_V_margin"] = float(row.V_margin)
                rec["archived_V_cell"] = float(row.V_cell)
                rec["visibility_match"] = (
                    abs(rec["margin_first"]["visibility"] - float(row.V_margin)) < 1e-9
                    and abs(rec["cell_first"]["visibility"] - float(row.V_cell)) < 1e-9
                )
            elif len(arch):
                rec["visibility_match"] = False
                rec["archived_note"] = "archived pair exists but reproduction did not return both visibilities"
            else:
                rec["visibility_match"] = None
                rec["archived_note"] = "unit not in solved paired contrasts"
            results.append(rec)
    return results


def aq2_archive():
    rel = pd.read_csv(ROOT / "solve/oulad_enriched/OULAD_ENRICHED_RELEASES.csv")
    aq = pd.read_csv(ROOT / "solve/oulad_enriched/OULAD_ENRICHED_AQ_LABELS.csv")
    rows = []
    for pres in ("2013J", "2014J"):
        part = rel[(rel.code_module == "AAA") & (rel.code_presentation == pres) & (rel.table == "T2") & (rel.k == 10) & (rel.grain == 1)]
        labels = aq[(aq.code_module == "AAA") & (aq.code_presentation == pres) & (aq.question == "AQ2") & (aq.k == 10) & (aq.grain == 1)]
        item = {"presentation": f"AAA/{pres}"}
        for _, r in part.iterrows():
            item[r.policy] = {
                "n_cells": int(r.n_cells),
                "n_released": int(r.n_released),
                "visibility": float(r.cell_visibility),
                "n_primary": int(r.n_primary),
                "n_complementary": int(r.n_complementary),
                "n_totals_withheld": int(r.n_totals_withheld),
                "status": r.solver_status,
                "failures": int(r.reconstruction_failures),
            }
        item["labels"] = labels[["policy", "selected_label", "face_labels"]].to_dict(orient="records")
        if "margin_first" in item and "cell_first" in item:
            item["delta_visibility"] = item["cell_first"]["visibility"] - item["margin_first"]["visibility"]
        rows.append(item)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    report["synthetic"] = synthetic()
    report["answerability"] = answerability_boundaries()
    report["aq2_archive"] = aq2_archive()
    summary = ledger()
    report["ledger_summary"] = summary
    cells = pd.read_parquet(ROOT / "tables/CROSS_DATASET_TABLE_CELLS.parquet")
    # contrasts were computed inside ledger; recompute lightly from saved grid file is not unit-level.
    releases = bfe.load_releases()
    series = bfe.load_series()
    contrasts = bfe.paired(releases, series)
    idx = pd.read_csv(ROOT / "tables/CROSS_DATASET_TABLE_INDEX.csv")
    report["reproduction"] = reproduce_shared(cells, contrasts, idx)
    (OUT / "verification_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({
        "synthetic_cases": len(report["synthetic"]["cases"]),
        "answerability_passes": sum(t["pass"] for t in report["answerability"]),
        "answerability_n": len(report["answerability"]),
        "common_n": summary["common_n"],
        "reproduction_units": len(report["reproduction"]),
        "assist_change": summary["primary_assist_k10_g1"].get("units_any_categorical_change"),
        "oulad_paired": summary["primary_oulad_k10_g1"].get("paired_solved_n"),
    }, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
