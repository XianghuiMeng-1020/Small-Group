"""Copy the archived solved artifacts into the working directory.

The archive holds every solved release, mask, verification record, answerability
selection, optimal-face record and job registry needed to regenerate the headline
tables without repeating the multi-day solver runs.

Run: python -m smallgroup.restore
     python -m smallgroup.restore --solver-state solver-state.tar.gz   # also unpack solver checkpoints
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import tarfile

from smallgroup.paths import ARCHIVE, WORK


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solver-state", type=Path, help="tar.gz with the solver checkpoint databases (GitHub release asset)")
    args = parser.parse_args()
    if not ARCHIVE.is_dir():
        raise SystemExit(f"archive not found: {ARCHIVE}")
    WORK.mkdir(parents=True, exist_ok=True)
    if args.solver_state:
        with tarfile.open(args.solver_state) as archive:
            archive.extractall(WORK, filter="data")
        print("unpacked solver state into", WORK / "solve")
        return
    for source in sorted(ARCHIVE.iterdir()):
        if source.is_dir():
            shutil.copytree(source, WORK / source.name, dirs_exist_ok=True)
    print("restored archive into", WORK)


if __name__ == "__main__":
    main()
