"""Re-solve the AAA/2013J and AAA/2014J question tables at k = 10, weekly grain.

Rebuilds the learner states from the raw OULAD files, re-solves the T2, T3 and T1
disability tables with both policies, and writes counts and labels to
WORK/verification/aaa_reproduction.json.

Run: python -m smallgroup.pipeline.verify_question_tables
"""
from __future__ import annotations

import json

import numpy as np

from smallgroup.paths import WORK
from smallgroup.pipeline import oulad_questions as enr
from smallgroup.protection.questions import label_q1, label_q2, label_q3, label_q4

OUT = WORK / "verification"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    units = [u for u in enr.build_units() if u["module"] == "AAA" and u["pres"] in {"2013J", "2014J"}]
    records = []
    for unit in units:
        tables = enr._week_tables(unit, 1)
        # One T1 table: disability, the first stock table.
        tables = tables + [enr._stock_tables(unit)[0]]
        for family, name, state, display, contributors, subgroup, cats in tables:
            if name not in {"T2", "T3_disability_S1", "T1_disability"}:
                continue
            solved = enr._solve_one(display, contributors, 10)
            item = {
                "presentation": f"{unit['module']}/{unit['pres']}",
                "table": name,
                "family": family,
                "shape": list(display.shape),
                "n_cells": int(display.size),
            }
            for policy, info in solved.items():
                aq = []
                if name == "T2":
                    aq.append({"question": "AQ2", "label": label_q2(info["suppressed"][:, 1])})
                if name == "T3_disability_S1":
                    aq.append({"question": "AQ1", "label": label_q1(info["suppressed"])})
                    present = "Y" in list(cats)
                    col = info["suppressed"][:, list(cats).index("Y")] if present else np.ones(info["suppressed"].shape[0], dtype=bool)
                    aq.append({"question": "AQ4", "label": label_q4(col, present)})
                if name.startswith("T1_"):
                    aq.append({"question": "AQ3", "label": label_q3(info["suppressed"])})
                item[policy] = {
                    "n_primary": info["n_primary"],
                    "n_released": info["n_released"],
                    "extra": info["extra"],
                    "margins_withheld": info["margins"],
                    "failures": info["failures"],
                    "visibility": info["n_released"] / info["n_cells"],
                    "status": info["status"],
                    "seconds": round(info["seconds"], 4),
                    "labels": aq,
                }
            records.append(item)
            print(item["presentation"], name, "done", flush=True)
    (OUT / "aaa_reproduction.json").write_text(json.dumps(records, indent=2))
    print("wrote", len(records))


if __name__ == "__main__":
    main()
