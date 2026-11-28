"""Download and verify the three public datasets.

    python -m smallgroup.get_data download oulad
    python -m smallgroup.get_data download assistments
    python -m smallgroup.get_data verify

KDD Cup 2015 requires accepting the competition terms, so it cannot be fetched
automatically. See the README for the two archives and the extraction commands.
`verify` checks every required file against config/raw_data_manifest.csv.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from smallgroup.paths import DATA, ROOT

MANIFEST = ROOT / "config" / "raw_data_manifest.csv"
# The first URL serves anonymisedData.zip byte-for-byte as published by the dataset authors
# (SHA-256 90dda45037939953f979072fa70a809ebe07e90ec783c408762af7698a3825ec).
# The UCI copy encodes missing values differently and is not accepted.
OULAD_SOURCES = [
    "https://github.com/Caellwyn/ou_student_predictions/raw/main/content/anonymisedData.zip",
    "https://figshare.com/ndownloader/articles/5081998/versions/1",
]
ASSISTMENTS_SOURCE = "https://drive.usercontent.google.com/download?id=1cU6Ft4R3hLqA7G1rIGArVfelSZvc6RxY&export=download&confirm=t"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, target: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(request, timeout=120) as response, target.open("wb") as handle:
        shutil.copyfileobj(response, handle, 1 << 20)


def unpack_zip(blob: Path, wanted: dict[str, Path]) -> None:
    """Extract members by basename. A nested zip inside the archive is opened too."""
    pending = dict(wanted)
    with zipfile.ZipFile(blob) as archive:
        for name in archive.namelist():
            base = Path(name).name
            if base in pending:
                with archive.open(name) as src, pending.pop(base).open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
            elif base.lower().endswith(".zip"):
                inner = io.BytesIO(archive.read(name))
                with zipfile.ZipFile(inner) as nested:
                    for inner_name in nested.namelist():
                        inner_base = Path(inner_name).name
                        if inner_base in pending:
                            with nested.open(inner_name) as src, pending.pop(inner_base).open("wb") as dst:
                                shutil.copyfileobj(src, dst, 1 << 20)
    if pending:
        raise SystemExit("missing from archive: " + ", ".join(sorted(pending)))


def download(name: str) -> None:
    manifest = pd.read_csv(MANIFEST)
    if name == "oulad":
        wanted = {Path(p).name: DATA / p for p in manifest.loc[manifest.dataset == "OULAD", "path"]}
        for path in wanted.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        blob = DATA / "oulad_download.zip"
        for url in OULAD_SOURCES:
            try:
                fetch(url, blob)
                unpack_zip(blob, wanted)
                blob.unlink()
                print("OULAD downloaded from", url)
                return
            except Exception as exc:  # noqa: BLE001
                print("source failed:", url, exc, file=sys.stderr)
        raise SystemExit("all OULAD sources failed; see README for manual download")
    if name == "assistments":
        rel = manifest.loc[manifest.dataset == "ASSISTments2012_2013", "path"].iloc[0]
        target = DATA / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        blob = target.with_suffix(".download")
        fetch(ASSISTMENTS_SOURCE, blob)
        if zipfile.is_zipfile(blob):
            unpack_zip(blob, {target.name: target})
            blob.unlink()
        else:
            blob.rename(target)
        print("ASSISTments downloaded to", target)
        return
    raise SystemExit("unknown dataset: " + name)


def verify() -> int:
    manifest = pd.read_csv(MANIFEST)
    bad = 0
    for rec in manifest.itertuples(index=False):
        path = DATA / rec.path
        if not path.is_file():
            print("MISSING ", rec.path)
            bad += 1
            continue
        ok = path.stat().st_size == int(rec.bytes) and sha256(path) == rec.sha256
        print("OK      " if ok else "MISMATCH", rec.path)
        bad += 0 if ok else 1
    return bad


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    dl = sub.add_parser("download")
    dl.add_argument("dataset", choices=["oulad", "assistments"])
    sub.add_parser("verify")
    args = parser.parse_args()
    if args.cmd == "download":
        download(args.dataset)
    else:
        raise SystemExit(1 if verify() else 0)


if __name__ == "__main__":
    main()
