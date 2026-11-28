"""Single Q1–Q4 classifier.

`suppressed` True means the cell is not reported.
A reported zero counts as visible. These rules are the only implementation.
"""

from __future__ import annotations

import numpy as np

ANSWERABLE = "ANSWERABLE"
PARTIAL = "PARTIALLY ANSWERABLE"
UNANSWERABLE = "UNANSWERABLE"
NOT_APPLICABLE = "NOT_APPLICABLE"


def _as_bool(mask) -> np.ndarray:
    return np.asarray(mask, dtype=bool)


def label_q1(suppressed) -> str:
    """Weekly inactivity for every category in one view.

    Answerable: every category-week cell is reported.
    Partial: every category has at least one reported week, and some cell is hidden.
    Unanswerable: at least one category has no reported week.
    """
    s = _as_bool(suppressed)
    if s.ndim != 2:
        raise ValueError("Q1 mask must be weeks by categories")
    if s.shape[1] == 0 or s.shape[0] == 0:
        return NOT_APPLICABLE
    if not s.any():
        return ANSWERABLE
    every_category_has_a_week = all((~s[:, j]).any() for j in range(s.shape[1]))
    if every_category_has_a_week:
        return PARTIAL
    return UNANSWERABLE


def label_q2(assessment_suppressed) -> str:
    """Cohort weekly assessment non-participation series.

    Answerable: every week is reported.
    Partial: at least two weeks are reported, so one pairwise comparison remains.
    Unanswerable: fewer than two weeks are reported.
    """
    s = _as_bool(assessment_suppressed).reshape(-1)
    if s.size == 0:
        return NOT_APPLICABLE
    n_open = int((~s).sum())
    if n_open == s.size:
        return ANSWERABLE
    if n_open >= 2:
        return PARTIAL
    return UNANSWERABLE


def label_q3(suppressed) -> str:
    """State distribution for every category in one single-axis view.

    Answerable: every category-state cell is reported.
    Partial: every category has at least one reported state, and some cell is hidden.
    Unanswerable: at least one category has no reported state.
    """
    s = _as_bool(suppressed)
    if s.ndim != 2:
        raise ValueError("Q3 mask must be categories by states")
    if s.shape[0] == 0 or s.shape[1] == 0:
        return NOT_APPLICABLE
    if not s.any():
        return ANSWERABLE
    every_category_has_a_state = all((~s[i, :]).any() for i in range(s.shape[0]))
    if every_category_has_a_state:
        return PARTIAL
    return UNANSWERABLE


def label_q4(y_week_suppressed, y_present: bool = True) -> str:
    """Disability-Y weekly inactivity series.

    Answerable: every week is reported.
    Partial: at least two weeks are reported, so the series can be compared at two times.
    Unanswerable: fewer than two weeks are reported.
    Not applicable: the presentation has no disability-Y registration.
    """
    if not y_present:
        return NOT_APPLICABLE
    return label_q2(y_week_suppressed)
