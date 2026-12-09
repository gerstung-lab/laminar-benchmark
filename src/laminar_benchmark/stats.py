# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Ranks, paired tests, Hodges-Lehmann shifts and the combined sign-flip test."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as sps

TIE_TOL = 1e-12


def rank_desc(values: dict[str, float | None]) -> dict[str, float]:
    """Rank values from high to low at the printed precision (three decimals); ties share their mean rank.

    >>> rank_desc({"a": 0.5, "b": 0.7, "c": 0.5, "d": None})
    {'b': 1.0, 'a': 2.5, 'c': 2.5}
    """
    xs = sorted(((round(v, 3), n) for n, v in values.items() if v is not None), key=lambda x: -x[0])
    out: dict[str, float] = {}
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1][0] == xs[i][0]:
            j += 1
        for k in range(i, j + 1):
            out[xs[k][1]] = (i + j + 2) / 2
        i = j + 1
    return out


def benjamini_hochberg(ps: list[float]) -> list[float]:
    """Return Benjamini-Hochberg adjusted p values in the input order.

    >>> [round(q, 3) for q in benjamini_hochberg([0.01, 0.04, 0.03])]
    [0.03, 0.04, 0.04]
    """
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    q = [0.0] * m
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, 1))):
        prev = min(prev, ps[i] * m / rank)
        q[i] = prev
    return q


def hodges_lehmann(d: np.ndarray) -> float:
    """Median of all pairwise averages (Walsh averages, each value paired with itself too) of ``d``.

    >>> hodges_lehmann(np.array([1.0, 2.0, 3.0]))
    2.0
    """
    d = np.asarray(d, float)
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2.0))


def _signed_rank_weights(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(d, float).copy()
    d[np.abs(d) <= TIE_TOL] = 0.0
    d = d[d != 0]
    return sps.rankdata(np.round(np.abs(d), 12)), np.sign(d)


def signed_rank_z(d: np.ndarray) -> float:
    """Standardized Wilcoxon signed-rank statistic, sum(rank * sign) / sqrt(sum(rank^2)), zeros dropped.

    >>> round(signed_rank_z(np.array([1.0, 2.0, 3.0, -0.5])), 3)
    1.461
    """
    r, s = _signed_rank_weights(d)
    if len(r) == 0:
        return 0.0
    return float((r * s).sum() / math.sqrt(float((r**2).sum())))


def combined_test(diffs: dict[str, np.ndarray], flips: int = 100_000, seed: int = 20261110) -> tuple[float, float]:
    """Combine tasks by sign flips: ``S = sum_t z_t / sqrt(T)``, two-sided p from random flips within tasks.

    ``diffs`` maps a task to the paired fold differences of Laminar minus a comparator. Each task weighs the
    same, whatever its number of folds. ``p = (1 + b) / (1 + flips)`` with ``b`` the number of flips whose
    ``|S|`` is at least the observed one.

    >>> s, p = combined_test({"a": np.array([1.0, 2.0, 3.0, 4.0, 5.0])}, flips=999)
    >>> round(s, 2), p < 0.1
    (2.02, True)
    """
    rng = np.random.default_rng(seed)
    tasks = [t for t, d in diffs.items() if np.any(np.abs(d) > TIE_TOL)]
    s_obs = 0.0
    s_null = np.zeros(flips)
    for t in tasks:
        r, s = _signed_rank_weights(diffs[t])
        den = math.sqrt(float((r**2).sum()))
        s_obs += float((r * s).sum()) / den
        flip = rng.choice(np.array([-1.0, 1.0]), size=(flips, len(r)))
        s_null += (flip @ r) / den
    scale = math.sqrt(len(tasks))
    s_obs /= scale
    s_null /= scale
    b = int((np.abs(s_null) >= abs(s_obs) - 1e-12).sum())
    return s_obs, (1 + b) / (1 + flips)


def paired_test(task: str, diff: np.ndarray, seeds: np.ndarray) -> dict[str, float]:
    """Test paired fold differences of one task and return the p value, the shift and the folds won and lost.

    Gene imputation and breast niche (five and four folds) use a paired t test; the other tasks use the Wilcoxon
    signed-rank test, and cell type, which has two fold partitions, takes the larger p value of the two.
    The shift is the mean difference for the t test and the Hodges-Lehmann shift otherwise.

    >>> r = paired_test("WHO grade", np.arange(1.0, 12.0), np.zeros(11))
    >>> round(r["p"], 4), r["won"], r["lost"]
    (0.001, 11, 0)
    """
    d = np.asarray(diff, float)
    if task in ("gene imputation", "breast niche"):
        p = float(sps.ttest_1samp(d, 0.0).pvalue) if np.any(d != d[0]) else 1.0
        shift = float(d.mean())
    else:
        ps = []
        for s in sorted(set(seeds.tolist())) if task == "cell type" else [None]:
            x = d if s is None else d[seeds == s]
            ps.append(float(sps.wilcoxon(x).pvalue) if np.any(x != 0) else 1.0)
        p = max(ps)
        shift = hodges_lehmann(d)
    return {"p": p, "shift": shift, "won": int((d > 0).sum()), "lost": int((d < 0).sum())}
