# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Check: the numbers rebuilt from the committed records equal the numbers printed in the paper."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from laminar_benchmark.compare import compare, counts
from laminar_benchmark.rebuild import rebuild
from laminar_benchmark.records import NON_PUBLIC_FILE, read_records


def test_public_records_reproduce_printed_values() -> None:
    cells, full = read_records()
    df = compare(rebuild(cells, full, boot=0, flips=100_000), full)
    c = counts(df)
    assert c["equal"] == c["rebuilt"], df[(df["status"] == "rebuilt") & (df["equal"] == False)].to_string()  # noqa: E712
    assert c["rebuilt"] + c["carried over"] + c["not compared"] == len(df)
    assert c["rebuilt"] > 200


def test_public_pathology_region_values_are_rebuilt() -> None:
    cells, full = read_records()
    df = compare(rebuild(cells, full, boot=0, flips=1_000), full)
    sel = df[df["key"].str.contains("pathology region") & (df["item"] == "Summary")]
    assert len(sel) >= 4
    assert set(sel["status"]) == {"rebuilt"}


def test_every_method_has_every_public_task() -> None:
    cells, _ = read_records()
    assert len(cells) == 15
    for m, per in cells.items():
        expected = 4 if m == "BANKSY" else 5
        assert len([t for t in per if t not in ("WHO grade", "methylation subclass")]) == expected, m


def test_full_records_if_present() -> None:
    folder = os.environ.get("LAMINAR_BENCHMARK_RECORDS")
    if not folder or not (Path(folder) / NON_PUBLIC_FILE).exists():
        pytest.skip("records of the non-public cohort are not present")
    cells, full = read_records(folder)
    c = counts(compare(rebuild(cells, full, boot=0, flips=100_000), full))
    assert c["equal"] == c["rebuilt"] and c["carried over"] == 0
    assert c["not compared"] == 1  # the bootstrap share needs --boot
