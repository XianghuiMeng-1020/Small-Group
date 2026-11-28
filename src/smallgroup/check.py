"""Regenerate the headline tables from the archive and compare them with the committed results.

Restores the archive into the working directory, runs the aggregation into a scratch
folder, and compares the SHA-256 of every CSV with results/evidence/EVIDENCE_HASHES.txt.
Exit status is zero only when every table is byte-identical.

Run: python -m smallgroup.check
"""

from __future__ import annotations

import hashlib
import subprocess
import sys

from smallgroup.paths import RESULTS, WORK


def main() -> None:
    subprocess.run([sys.executable, "-m", "smallgroup.restore"], check=True)
    scratch = WORK / "check"
    subprocess.run([sys.executable, "-m", "smallgroup.pipeline.aggregate_results", "--out", str(scratch)], check=True, stdout=subprocess.DEVNULL)
    expected = {}
    for line in (RESULTS / "evidence" / "EVIDENCE_HASHES.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        expected[name.strip()] = digest
    failures = 0
    for name, digest in sorted(expected.items()):
        observed = hashlib.sha256((scratch / name).read_bytes()).hexdigest()
        ok = observed == digest
        failures += 0 if ok else 1
        print(("MATCH   " if ok else "MISMATCH"), name, observed[:16])
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
