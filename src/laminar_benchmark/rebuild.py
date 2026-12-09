# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Rebuild Table 1, the Elo and mean-rank figure data, the per-task tests and the combined test from the records."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .elo import bootstrap_first_share, elo_ratings
from .printed import printed_float
from .records import CLASSIFICATION, FIT_ORDER, METHODS, NON_PUBLIC_TASKS, SCALES, TASKS, Cells, median_of
from .stats import benjamini_hochberg, combined_test, paired_test, rank_desc

LAMINAR = "Laminar"
COMPARATORS = [m for m in METHODS if m not in (LAMINAR, "AnyGraph")]


@dataclass
class Rebuilt:
    """Everything rebuilt from the records, with a flag for each part that fell back to printed values."""

    tasks: list[str]
    medians: dict[str, dict[str, float]]
    sds: dict[str, dict[str, float]]
    ranks: dict[str, dict[str, float]]
    mean_rank: dict[str, float]
    mean_rank_scale: dict[str, dict[str, float]]
    elo: dict[str, float] | None
    pertask: pd.DataFrame
    combined: pd.DataFrame | None
    summary: dict[str, float]
    from_printed: list[str] = field(default_factory=list)


def _fmt(x: float, digits: int) -> str:
    s = f"{x:.{digits}f}"
    return s.replace("0.", ".", 1) if s.startswith("0.") else s.replace("-0.", "-.", 1)


def fmt_p(p: float) -> str:
    """Format an adjusted p value as the paper prints it.

    >>> fmt_p(0.0004), fmt_p(0.0081), fmt_p(0.4755)
    ('<.001', '.008', '.48')
    """
    if p < 0.001:
        return "<.001"
    return _fmt(p, 3) if p < 0.1 else _fmt(p, 2)


def fmt3(x: float) -> str:
    """Format a score with three decimals and no leading zero.

    >>> fmt3(0.7012)
    '.701'
    """
    return _fmt(x, 3)


def _printed_medians_sds(tasks: list[str]) -> tuple[dict, dict]:
    med: dict[str, dict[str, float]] = {}
    sd: dict[str, dict[str, float]] = {}
    for m in METHODS:
        for t in tasks:
            v = printed_float("table1", m, f"{t} median")
            if v is not None:
                med.setdefault(m, {})[t] = v
                sd.setdefault(m, {})[t] = printed_float("table1", m, f"{t} sd") or float("nan")
    return med, sd


def rebuild(cells: Cells, has_non_public: bool, boot: int = 0, flips: int = 100_000) -> Rebuilt:
    """Rebuild every table from ``cells``; parts that need the non-public file are taken from the paper if it is absent.

    >>> from .records import read_records
    >>> r = rebuild(*read_records(), boot=0, flips=1000)
    >>> sorted(r.medians["Laminar"])[:2]
    ['WHO grade', 'breast niche']
    """
    fallback: list[str] = []
    tasks = list(TASKS)
    medians: dict[str, dict[str, float]] = {}
    sds: dict[str, dict[str, float]] = {}
    for m in METHODS:
        for t, folds in cells.get(m, {}).items():
            medians.setdefault(m, {})[t] = median_of(folds)
            sds.setdefault(m, {})[t] = float(np.std(list(folds.values()), ddof=1))
    if not has_non_public:
        pm, ps = _printed_medians_sds(NON_PUBLIC_TASKS)
        for m in pm:
            medians.setdefault(m, {}).update(pm[m])
            sds.setdefault(m, {}).update(ps[m])
        fallback += [f"{t}: medians, standard deviations and ranks" for t in NON_PUBLIC_TASKS]
    ranks = {t: rank_desc({m: medians[m].get(t) for m in METHODS}) for t in tasks}
    mean_rank = {m: float(np.mean([ranks[t][m] for t in tasks if m in ranks[t]])) for m in METHODS}
    mean_scale = {
        m: {s: float(np.mean([ranks[t][m] for t in ts if m in ranks[t]])) for s, ts in SCALES.items()} for m in METHODS
    }
    pertask = _pertask(cells, has_non_public)
    elo = combined = None
    summary: dict[str, float] = {}
    if has_non_public:
        elo = elo_ratings(FIT_ORDER, cells, tasks)
        combined = _combined(cells, tasks, flips)
        if boot:
            summary["bootstrap share with highest Elo"] = bootstrap_first_share(FIT_ORDER, cells, tasks, LAMINAR, boot)
    else:
        fallback += [
            "Elo (needs every fold)",
            "combined test (needs every fold)",
            "tests on WHO grade and methylation subclass",
        ]
    summary.update(_summary(cells, medians, ranks, has_non_public, pertask, elo))
    return Rebuilt(tasks, medians, sds, ranks, mean_rank, mean_scale, elo, pertask, combined, summary, fallback)


def _diff(cells: Cells, a: str, b: str, task: str):
    fa, fb = cells[a][task], cells[b][task]
    keys = sorted(set(fa) & set(fb))
    return (np.array([fa[k] - fb[k] for k in keys]), np.array([k[1] for k in keys]))


def _pertask(cells: Cells, has_non_public: bool) -> pd.DataFrame:
    """Laminar minus each comparator on each task: shift, folds won and lost, p, adjusted p within the task."""
    rows = []
    for t in TASKS:
        if t in NON_PUBLIC_TASKS and not has_non_public:
            continue
        block = []
        for m in COMPARATORS:
            if t not in cells.get(m, {}):
                continue
            d, seeds = _diff(cells, LAMINAR, m, t)
            block.append({"task": t, "comparator": m, "n_folds": len(d), **paired_test(t, d, seeds)})
        q = benjamini_hochberg([b["p"] for b in block])
        for b, qq in zip(block, q):
            b["adjusted_p"] = qq
            b["direction"] = ("above" if b["shift"] > 0 else "below") if qq < 0.05 else "none"
        rows += block
    return pd.DataFrame(rows)


def _combined(
    cells: Cells, tasks: list[str], flips: int, subset: list[str] | None = None, comparators: list[str] | None = None
) -> pd.DataFrame:
    rows = []
    use = [t for t in tasks if subset is None or t in subset]
    for m in comparators or COMPARATORS:
        diffs = {t: _diff(cells, LAMINAR, m, t)[0] for t in use if t in cells.get(m, {})}
        s, p = combined_test(diffs, flips)
        rows.append({"comparator": m, "S": s, "p": p})
    adj = benjamini_hochberg([r["p"] for r in rows])
    for r, q in zip(rows, adj):
        r["adjusted_p"] = q
    return pd.DataFrame(rows)


def _summary(cells, medians, ranks, full, pertask, elo) -> dict[str, float]:
    out: dict[str, float] = {}
    pairs = [(m, t) for m in METHODS if m != LAMINAR for t in TASKS if t in medians[m] and t in medians[LAMINAR]]
    out["median above in pairs"] = float(sum(medians[LAMINAR][t] > medians[m][t] for m, t in pairs))
    out["pairs"] = float(len(pairs))
    wins = 0
    for k in range(4, 8):
        for sub in itertools.combinations(TASKS, k):
            mr = {m: np.mean([ranks[t][m] for t in sub if m in ranks[t]]) for m in METHODS}
            wins += int(mr[LAMINAR] < min(v for m, v in mr.items() if m != LAMINAR))
    out["subsets with best mean rank"] = float(wins)
    six = [t for t in TASKS if t != "region composition"]
    mr6 = {m: float(np.mean([ranks[t][m] for t in six if m in ranks[t]])) for m in METHODS}
    out["mean rank without region composition"] = mr6[LAMINAR]
    out["mean rank without region composition, scGPT-spatial"] = mr6["scGPT-spatial"]
    if full and not pertask.empty:
        cl = pertask[pertask["task"].isin(CLASSIFICATION)]
        out["significantly higher tests"] = float((cl["direction"] == "above").sum())
        out["significantly lower tests"] = float((cl["direction"] == "below").sum())
        out["comparators significantly below on WHO grade"] = float(
            ((pertask["task"] == "WHO grade") & (pertask["direction"] == "above")).sum()
        )
    if not pertask.empty:
        out["comparators significantly below on pathology region"] = float(
            ((pertask["task"] == "pathology region") & (pertask["direction"] == "above")).sum()
        )
        sel = pertask[(pertask["task"] == "pathology region") & (pertask["comparator"] == "Raw counts")].iloc[0]
        out["shift over Raw counts on pathology region"] = float(sel["shift"])
        out["adjusted p over Raw counts on pathology region"] = float(sel["adjusted_p"])
        sel = pertask[(pertask["task"] == "pathology region") & (pertask["comparator"] == "scVI")].iloc[0]
        out["shift over scVI on pathology region"] = float(sel["shift"])
    if full and elo is not None:
        five = [t for t in TASKS if t not in SCALES["cell"]]
        c5 = _combined(cells, TASKS, 100_000, subset=five, comparators=["scGPT-spatial"])
        out["S over five multicellular and tissue-core tasks against scGPT-spatial"] = float(c5["S"].iloc[0])
        mc = _combined(cells, TASKS, 100_000, subset=SCALES["multicellular"])
        out["adjusted p at the multicellular scale against scGPT-spatial"] = float(
            mc[mc["comparator"] == "scGPT-spatial"]["adjusted_p"].iloc[0]
        )
    return out
