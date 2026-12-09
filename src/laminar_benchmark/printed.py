# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""The values printed in the paper, read from ``data/printed_values.csv``."""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

import pandas as pd


@lru_cache(maxsize=1)
def printed_table() -> pd.DataFrame:
    """Return every printed value as a table with the columns ``table``, ``row``, ``column`` and ``value``.

    >>> printed_table().columns.tolist()
    ['table', 'row', 'column', 'value']
    """
    with resources.files("laminar_benchmark").joinpath("data/printed_values.csv").open("rb") as fh:
        return pd.read_csv(fh, dtype=str, keep_default_na=False)


def printed(table: str, row: str, column: str) -> str | None:
    """Return one printed value as the string the paper shows, or ``None`` when the paper prints none.

    >>> printed("table1", "Laminar", "Elo")
    '1674'
    """
    df = printed_table()
    hit = df[(df["table"] == table) & (df["row"] == row) & (df["column"] == column)]
    return None if hit.empty else str(hit["value"].iloc[0])


def printed_float(table: str, row: str, column: str) -> float | None:
    """Return one printed value as a number, or ``None``.

    >>> printed_float("table1", "Laminar", "mean rank")
    1.86
    """
    v = printed(table, row, column)
    return None if v is None else float(v)
