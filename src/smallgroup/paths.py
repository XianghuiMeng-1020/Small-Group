"""Filesystem locations used by the pipeline.

Raw datasets are read from ``SMALLGROUP_DATA`` and every generated artifact is
written under ``SMALLGROUP_WORK``. Both default to folders inside the repository
and can be redirected with environment variables.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("SMALLGROUP_DATA", ROOT / "data" / "raw")).expanduser()
WORK = Path(os.environ.get("SMALLGROUP_WORK", ROOT / "work")).expanduser()
ARCHIVE = ROOT / "archive"
RESULTS = Path(os.environ.get("SMALLGROUP_RESULTS", ROOT / "results")).expanduser()

OULAD_DIR = DATA / "oulad"
KDD_DIR = DATA / "kdd2015"
ASSISTMENTS_FILE = DATA / "assistments2012" / "2012-2013-data-with-predictions-4-final.csv"

TABLES = WORK / "tables"
SOLVE = WORK / "solve"
COMPLETION = WORK / "completion"
OULAD_QUESTIONS = WORK / "oulad_questions"
