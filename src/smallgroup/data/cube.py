"""Shared time bins and long-table emission. No suppression."""

from __future__ import annotations

from dataclasses import dataclass, field


def base_bin_count(n_days: int) -> int:
    if n_days <= 0:
        return 0
    return (n_days + 6) // 7


def grain_bin_count(n_base: int, width: int) -> int:
    if n_base <= 0:
        return 0
    return (n_base + width - 1) // width


def bin_span_days(n_days: int, width: int, bin_index: int) -> tuple[int, int, int]:
    start = bin_index * width * 7
    end = min(n_days, (bin_index + 1) * width * 7)
    return start, end, max(0, end - start)


def final_partial_base_days(n_days: int) -> int:
    n_base = base_bin_count(n_days)
    if n_base <= 0:
        return 0
    return n_days - 7 * (n_base - 1)


@dataclass
class UnitCube:
    dataset: str
    reporting_unit: str
    n_days: int
    anchor_name: str
    anchor_value: str
    categories: list[str]
    # display[base_bin][category_index]
    display: list[list[int]]
    # contributor ids per base cell
    contributors: list[list[set]]
    availability: list[dict] = field(default_factory=list)
    unmapped_events: int = 0


def emit_unit(unit: UnitCube, grains=(1, 2, 4)):
    n_base = base_bin_count(unit.n_days)
    if len(unit.display) != n_base:
        raise RuntimeError(f"{unit.reporting_unit} base bins {len(unit.display)} != {n_base}")
    cells = []
    index = []
    temporal = {
        "dataset": unit.dataset,
        "reporting_unit": unit.reporting_unit,
        "observation_days": unit.n_days,
        "anchor_name": unit.anchor_name,
        "anchor_value": unit.anchor_value,
        "n_base_bins": n_base,
        "final_partial_base_days": final_partial_base_days(unit.n_days),
        "n_categories_eligible": len(unit.categories),
    }
    for width in grains:
        n_bins = grain_bin_count(n_base, width)
        eligible = n_bins >= 2 and len(unit.categories) > 0
        reason = ""
        if len(unit.categories) == 0:
            reason = "no eligible category"
        elif n_bins < 2:
            reason = "NOT_APPLICABLE_FOR_GRAIN"
        temporal[f"n_bins_grain_{width}"] = n_bins
        temporal[f"eligible_grain_{width}"] = eligible
        if n_bins:
            _, _, last_days = bin_span_days(unit.n_days, width, n_bins - 1)
        else:
            last_days = 0
        temporal[f"final_grouped_bin_days_grain_{width}"] = last_days
        index.append({
            "dataset": unit.dataset,
            "reporting_unit": unit.reporting_unit,
            "grain": width,
            "n_time_bins": n_bins,
            "n_categories": len(unit.categories),
            "n_cells": n_bins * len(unit.categories),
            "observation_days": unit.n_days,
            "eligible_for_analysis": eligible,
            "reason_if_not": reason,
        })
        for b in range(n_bins):
            start, end, nd = bin_span_days(unit.n_days, width, b)
            b0 = b * width
            b1 = min(n_base, (b + 1) * width)
            for j, cat in enumerate(unit.categories):
                disp = 0
                people = set()
                for t in range(b0, b1):
                    disp += int(unit.display[t][j])
                    people |= unit.contributors[t][j]
                cells.append({
                    "dataset": unit.dataset,
                    "reporting_unit": unit.reporting_unit,
                    "grain": width,
                    "time_bin_index": b,
                    "time_bin_start": start,
                    "time_bin_end": end,
                    "time_bin_days": nd,
                    "category": cat,
                    "series_eligible": True,
                    "display_value": int(disp),
                    "contributor_count": len(people),
                })
    return cells, index, temporal, unit.availability
