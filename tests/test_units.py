# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Small checks of the ranking, adjustment and test functions."""

from __future__ import annotations

import numpy as np

from laminar_benchmark.elo import elo_ratings
from laminar_benchmark.stats import benjamini_hochberg, combined_test, rank_desc


def test_rank_ties_share_mean_rank() -> None:
    assert rank_desc({"a": 0.5004, "b": 0.5001, "c": 0.9}) == {"c": 1.0, "a": 2.5, "b": 2.5}


def test_bh_is_monotone() -> None:
    q = benjamini_hochberg([0.001, 0.02, 0.5])
    assert q[0] <= q[1] <= q[2]


def test_combined_test_sign() -> None:
    s, _ = combined_test({"x": np.arange(1.0, 9.0)}, flips=500)
    assert s > 0


def test_elo_reference() -> None:
    cells = {m: {"cell type": {(i, 0): v + i for i in range(4)}} for m, v in (("a", 2.0), ("Raw counts", 0.0))}
    assert round(elo_ratings(["a", "Raw counts"], cells, ["cell type"])["Raw counts"]) == 1500


def test_version_constants_agree() -> None:
    import re
    from pathlib import Path

    import laminar_benchmark

    root = Path(__file__).resolve().parents[1]
    pyproject = re.search(r'^version = "(.+)"', (root / "pyproject.toml").read_text(), re.M)
    cff = re.search(r"^version: (.+)$", (root / "CITATION.cff").read_text(), re.M)
    assert pyproject and cff
    assert pyproject.group(1) == cff.group(1) == laminar_benchmark.__version__


def test_no_import_of_the_model_package() -> None:
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src" / "laminar_benchmark"
    for f in src.glob("*.py"):
        text = f.read_text()
        assert "import laminar\n" not in text and "from laminar " not in text and "import laminar." not in text
