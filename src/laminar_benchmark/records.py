# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Names of the tasks and methods, and the reader of the fold-level records."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

TASKS: list[str] = [
    "cell type",
    "gene imputation",
    "pathology region",
    "region composition",
    "breast niche",
    "WHO grade",
    "methylation subclass",
]
SCALES: dict[str, list[str]] = {
    "cell": ["cell type", "gene imputation"],
    "multicellular": ["pathology region", "region composition", "breast niche"],
    "tissue core": ["WHO grade", "methylation subclass"],
}
CLASSIFICATION: list[str] = ["cell type", "pathology region", "breast niche", "WHO grade", "methylation subclass"]
NON_PUBLIC_TASKS: list[str] = ["WHO grade", "methylation subclass"]
PUBLIC_FILE = "fold_scores.csv"
NON_PUBLIC_FILE = "fold_scores_meningioma_tma.csv"

# Table 1 order of the 15 methods, with the group each one is printed under.
GROUPS: dict[str, list[str]] = {
    "pretrained on a tissue embedding field": ["Laminar"],
    "pretrained on cells": ["scGPT-spatial", "SToFM-CE", "Nicheformer", "UCE-4L"],
    "pretrained on cell neighborhoods": ["TERRA-96", "TERRA-112", "Novae", "SToFM"],
    "graph foundation model, zero-shot": ["AnyGraph"],
    "fitted on the evaluation sections": ["scVI", "BANKSY", "CellCharter"],
    "no model": ["Raw counts", "Counts PCA-64"],
}
METHODS: list[str] = [m for g in GROUPS.values() for m in g]
UNITS: dict[str, str] = {
    "Laminar": "transcript",
    "scGPT-spatial": "cell",
    "SToFM-CE": "cell",
    "Nicheformer": "cell",
    "UCE-4L": "cell",
    "TERRA-96": "cell + neighbors",
    "TERRA-112": "cell + neighbors",
    "Novae": "cell graph",
    "SToFM": "cell + context",
    "AnyGraph": "graph",
    "scVI": "all cells",
    "BANKSY": "per section",
    "CellCharter": "per section",
    "Raw counts": "none",
    "Counts PCA-64": "none",
}
# Order in which the Elo bootstrap visits the methods (the order of the fit that produced the printed figure).
FIT_ORDER: list[str] = [
    "Nicheformer",
    "scGPT-spatial",
    "TERRA-96",
    "TERRA-112",
    "UCE-4L",
    "Novae",
    "SToFM",
    "SToFM-CE",
    "scVI",
    "BANKSY",
    "CellCharter",
    "Raw counts",
    "Counts PCA-64",
    "AnyGraph",
    "Laminar",
]
# Tasks on which a pair of methods plays one game per held-out fold. On the others, and for AnyGraph on every
# task, a pair plays one game on the two task medians.
PER_FOLD_TASKS: list[str] = [
    "cell type",
    "pathology region",
    "breast niche",
    "WHO grade",
    "methylation subclass",
]

Folds = dict[tuple[int, int], float]
Cells = dict[str, dict[str, Folds]]


def default_records_dir() -> Path:
    """Return the folder of the records.

    This is ``$LAMINAR_BENCHMARK_RECORDS`` if set, else the ``records`` folder shipped inside the installed
    package, else ``records/`` of a source checkout.

    >>> (default_records_dir() / PUBLIC_FILE).exists()
    True
    """
    env = os.environ.get("LAMINAR_BENCHMARK_RECORDS")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for cand in (here.parent / "records", here.parents[2] / "records"):
        if (cand / PUBLIC_FILE).exists():
            return cand
    return here.parent / "records"


def read_records(records_dir: Path | str | None = None) -> tuple[Cells, bool]:
    """Read every fold-level record present in ``records_dir``.

    Returns ``(cells, has_non_public)`` where ``cells[method][task]`` maps ``(fold, fold_seed)`` to the score and
    ``has_non_public`` tells whether the file of the meningioma tissue microarray was found.

    >>> cells, full = read_records()
    >>> "cell type" in cells["Laminar"]
    True
    """
    root = Path(records_dir) if records_dir else default_records_dir()
    frames = []
    has_non_public = False
    for name in (PUBLIC_FILE, NON_PUBLIC_FILE):
        path = root / name
        if path.exists():
            frames.append(pd.read_csv(path))
            has_non_public = has_non_public or name == NON_PUBLIC_FILE
    if not frames:
        raise FileNotFoundError(f"no records in {root}")
    df = pd.concat(frames, ignore_index=True)
    cells: Cells = {}
    for (m, t), g in df.groupby(["method", "task"], sort=False):
        cells.setdefault(str(m), {})[str(t)] = {
            (int(f), int(s)): float(v) for f, s, v in zip(g["fold"], g["fold_seed"], g["score"])
        }
    return cells, has_non_public


def median_of(folds: Folds) -> float:
    """Return the median fold score.

    >>> median_of({(0, 0): 0.2, (1, 0): 0.4, (2, 0): 0.9})
    0.4
    """
    return float(np.median(list(folds.values())))
