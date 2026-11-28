"""Search other releases that satisfy the same first two policy objectives."""

from __future__ import annotations


import numpy as np

from smallgroup.protection.policies import face_feasible

ORDER = {"UNANSWERABLE": 0, "PARTIALLY ANSWERABLE": 1, "ANSWERABLE": 2}


def design_n(rows, cols, n_primary):
    n = rows * cols
    base = n + rows + cols
    return base + n_primary * (n + 1), n


def hamming_row(n_vars, z_flat):
    n_on = int(np.asarray(z_flat).sum())
    coef = np.zeros(n_vars)
    for t, bit in enumerate(np.asarray(z_flat).reshape(-1)):
        coef[t] = -1.0 if bit else 1.0
    return (coef, 1 - n_on, np.inf)


def force_equal(n_vars, indexes, value):
    rows = []
    for t in indexes:
        coef = np.zeros(n_vars)
        coef[t] = 1.0
        rows.append((coef, float(value), float(value)))
    return rows


def sum_cap(n_vars, indexes, hi):
    coef = np.zeros(n_vars)
    for t in indexes:
        coef[t] = 1.0
    return (coef, -np.inf, float(hi))


def attainable(values, primary, extra, margins, probes):
    """probes: list of (name, triples or None). None means unconstrained face."""
    found = []
    for name, triples in probes:
        res = face_feasible(values, primary, extra, margins, triples)
        if not res["success"]:
            continue
        found.append(name)
    return found


def aq_probes(kind, shape, n_vars, y_index=None):
    rows, cols = shape
    n = rows * cols
    if kind == "q1":
        # weeks x categories
        ans = force_equal(n_vars, range(n), 0)
        partial = [sum_cap(n_vars, [i * cols + j for i in range(rows)], rows - 1) for j in range(cols)]
        partial.append((np.zeros(n_vars), -np.inf, np.inf))
        # some cell hidden
        coef = np.zeros(n_vars)
        coef[:n] = 1
        partial.append((coef, 1, np.inf))
        unans = []
        for j in range(cols):
            unans.append(("UNANSWERABLE", force_equal(n_vars, [i * cols + j for i in range(rows)], 1)))
        return [("ANSWERABLE", ans), ("PARTIALLY ANSWERABLE", partial)] + unans
    if kind == "q3":
        ans = force_equal(n_vars, range(n), 0)
        partial = [sum_cap(n_vars, [i * cols + j for j in range(cols)], cols - 1) for i in range(rows)]
        coef = np.zeros(n_vars)
        coef[:n] = 1
        partial.append((coef, 1, np.inf))
        unans = []
        for i in range(rows):
            unans.append(("UNANSWERABLE", force_equal(n_vars, [i * cols + j for j in range(cols)], 1)))
        return [("ANSWERABLE", ans), ("PARTIALLY ANSWERABLE", partial)] + unans
    if kind in {"q2", "q4"}:
        col = 1 if kind == "q2" else y_index
        idx = [i * cols + col for i in range(rows)]
        ans = force_equal(n_vars, idx, 0)
        # printed count = rows - sum z
        coef = np.zeros(n_vars)
        for t in idx:
            coef[t] = 1.0
        # partial: 1 <= hidden <= rows-2 so printed is 2..rows-1; if rows==2, partial is hidden==0? 
        # n_open >= 2 and n_open < rows. n_open = rows - hidden. hidden <= rows-2 and hidden >= 1
        # if rows < 2, partial impossible
        probes = [("ANSWERABLE", ans)]
        if rows >= 3:
            probes.append(("PARTIALLY ANSWERABLE", [(coef, 1, rows - 2)]))
        # unanswerable: hidden >= rows-1
        probes.append(("UNANSWERABLE", [(coef, rows - 1, np.inf)]))
        return probes
    raise KeyError(kind)


def collapse(names):
    labels = []
    for name in names:
        if name not in labels:
            labels.append(name)
    labels.sort(key=lambda s: ORDER[s])
    return labels


def audit_mask(values, primary, extra, margins):
    base = face_feasible(values, primary, extra, margins, None)
    if not base["success"]:
        return None
    n_vars, n = design_n(*values.shape, int(primary.sum()))
    second = face_feasible(values, primary, extra, margins, [hamming_row(n_vars, base["suppressed"].reshape(-1)[:n])])
    unique = not second["success"]
    return base, unique
