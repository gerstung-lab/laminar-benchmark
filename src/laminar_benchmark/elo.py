# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Elo ratings from paired fold games: a Bradley-Terry fit with the first reference method fixed at 1500."""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np

from .records import PER_FOLD_TASKS, Cells, median_of

REFERENCE = "Raw counts"
EPS = 0.05


def bradley_terry(wins: np.ndarray, iters: int = 400, eps: float = EPS) -> np.ndarray:
    """Fit Bradley-Terry strengths to a matrix of wins with ``eps`` pseudo-games per pair (Hunter's MM update).

    >>> p = bradley_terry(np.array([[0.0, 3.0], [1.0, 0.0]]))
    >>> bool(p[0] > p[1])
    True
    """
    n = wins.shape[0]
    w = wins + eps
    np.fill_diagonal(w, 0.0)
    num = w.sum(1)
    tot = w + w.T
    p = np.ones(n)
    for _ in range(iters):
        den = (tot / (p[:, None] + p[None, :] + np.eye(n))).sum(1)
        new = np.where(den > 0, num / np.where(den > 0, den, 1), p)
        new = new / new.mean()
        done = np.abs(new - p).max() < 1e-10
        p = new
        if done:
            break
    return p


def to_elo(p: np.ndarray, ref_index: int) -> np.ndarray:
    """Express strengths on the Elo scale, ``1500 + 400 log10(p / p_ref)``.

    >>> to_elo(np.array([1.0, 10.0]), 0).round(0).tolist()
    [1500.0, 1900.0]
    """
    return 1500.0 + 400.0 * np.log10(p / p[ref_index])


def _plan(players: Sequence[str], cells: Cells, tasks: Sequence[str]):
    """List the games: ``(a, b, scores)`` where ``scores`` are the outcomes of a per shared fold, or a single one."""
    plan = []
    for t in tasks:
        have = [n for n in players if t in cells.get(n, {})]
        for i, a in enumerate(have):
            for b in have[i + 1 :]:
                per_fold = t in PER_FOLD_TASKS and "AnyGraph" not in (a, b)
                shared = sorted(set(cells[a][t]) & set(cells[b][t])) if per_fold else []
                if len(shared) >= 2:
                    out = [
                        1.0 if cells[a][t][k] > cells[b][t][k] else 0.0 if cells[a][t][k] < cells[b][t][k] else 0.5
                        for k in shared
                    ]
                else:
                    va, vb = median_of(cells[a][t]), median_of(cells[b][t])
                    out = [1.0 if va > vb else 0.0 if va < vb else 0.5]
                plan.append((players.index(a), players.index(b), out))
    return plan


def elo_ratings(players: Sequence[str], cells: Cells, tasks: Sequence[str]) -> dict[str, float]:
    """Return the Elo rating of each player over ``tasks`` with the ref_index method at 1500.

    Every pair plays on each task with a total weight of one: one game per shared held-out fold, each worth
    one over the number of folds, or one game on the medians where the pair does not play per fold.

    >>> cells = {"a": {"cell type": {(0, 0): 1.0, (1, 0): 2.0}},
    ...          "Raw counts": {"cell type": {(0, 0): 0.0, (1, 0): 1.0}}}
    >>> round(elo_ratings(["a", "Raw counts"], cells, ["cell type"])["Raw counts"])
    1500
    """
    players = list(players)
    w = np.zeros((len(players), len(players)))
    for a, b, out in _plan(players, cells, tasks):
        s = sum(out) / len(out)
        w[a, b] += s
        w[b, a] += 1.0 - s
    elo = to_elo(bradley_terry(w), players.index(REFERENCE))
    return dict(zip(players, map(float, elo)))


def bootstrap_first_share(
    players: Sequence[str], cells: Cells, tasks: Sequence[str], leader: str, draws: int, seed: int = 0
) -> float:
    """Share of bootstrap refits in which ``leader`` has the highest Elo.

    In each refit, the folds of every pair and task are resampled with replacement, independently per pair.

    >>> cells = {"a": {"cell type": {(i, 0): 1.0 + i for i in range(4)}},
    ...          "Raw counts": {"cell type": {(i, 0): float(i) for i in range(4)}}}
    >>> bootstrap_first_share(["a", "Raw counts"], cells, ["cell type"], "a", 20)
    1.0
    """
    players = list(players)
    plan = _plan(players, cells, tasks)
    rng = random.Random(seed)
    ref_index = players.index(REFERENCE)
    lead = players.index(leader)
    first = 0
    for _ in range(draws):
        w = np.zeros((len(players), len(players)))
        for a, b, out in plan:
            n = len(out)
            if n == 1:
                s = out[0]
            else:
                s = sum(out[rng.randrange(n)] for _ in range(n)) / n
            w[a, b] += s
            w[b, a] += 1.0 - s
        elo = to_elo(bradley_terry(w, iters=150), ref_index)
        first += int(elo[lead] >= elo.max())
    return first / draws
