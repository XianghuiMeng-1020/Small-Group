"""Build the unsuppressed time-by-category report tables for all three datasets.

Run: python -m smallgroup.data.build_tables
"""

from __future__ import annotations

import pandas as pd

from smallgroup.data.assistments import load_units as load_assist
from smallgroup.data.cube import emit_unit
from smallgroup.data.kdd import load_units as load_kdd
from smallgroup.data.oulad import load_units as load_oulad
from smallgroup.paths import TABLES

OUT = TABLES
OUT.mkdir(parents=True, exist_ok=True)


def main():
    cells, index, temporal, avail = [], [], [], []
    notes = []
    for name, loader in (("OULAD", load_oulad), ("KDD", load_kdd), ("ASSIST", load_assist)):
        print("loading", name, flush=True)
        units = loader()
        unmapped = sum(u.unmapped_events for u in units)
        notes.append(f"{name} unmapped_or_duplicate_rows {unmapped}")
        for unit in units:
            c, i, t, a = emit_unit(unit)
            cells.extend(c)
            index.extend(i)
            temporal.append(t)
            avail.extend(a)
        del units
        print("emitted", name, "cells", len(cells), flush=True)
    (OUT / "build_notes.txt").write_text("\n".join(notes) + "\n")
    cell_df = pd.DataFrame(cells)
    index_df = pd.DataFrame(index)
    temporal_df = pd.DataFrame(temporal)
    avail_df = pd.DataFrame(avail)
    cell_df.to_parquet(OUT / "CROSS_DATASET_TABLE_CELLS.parquet", index=False)
    index_df.to_csv(OUT / "CROSS_DATASET_TABLE_INDEX.csv", index=False)
    temporal_df.to_csv(OUT / "TEMPORAL_ELIGIBILITY_AUDIT.csv", index=False)
    avail_df.to_parquet(OUT / "SERIES_AVAILABILITY_MASK.parquet", index=False)
    print("tables", len(index_df), "cells", len(cell_df), "series rows", len(avail_df), flush=True)


if __name__ == "__main__":
    main()
