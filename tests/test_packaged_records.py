# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""The records shipped with the package are the default of the rebuild command."""

from __future__ import annotations

from laminar_benchmark.records import PUBLIC_FILE, default_records_dir


def test_default_folder_holds_public_records(monkeypatch) -> None:
    monkeypatch.delenv("LAMINAR_BENCHMARK_RECORDS", raising=False)
    assert (default_records_dir() / PUBLIC_FILE).exists()
