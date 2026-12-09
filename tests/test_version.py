# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""The version of the package equals the version in pyproject.toml and CITATION.cff."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import laminar_benchmark

ROOT = Path(__file__).resolve().parents[1]


def _find(path: Path, pattern: str) -> str:
    return re.search(pattern, path.read_text(), re.M).group(1)  # type: ignore[union-attr]


def test_versions_agree() -> None:
    if not (ROOT / "pyproject.toml").exists():
        pytest.skip("not a source checkout")
    v = laminar_benchmark.__version__
    assert _find(ROOT / "pyproject.toml", r'^version = "([^"]+)"') == v
    assert _find(ROOT / "CITATION.cff", r"^version: (\S+)") == v
    assert v == "1.0.0"
