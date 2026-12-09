# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Command line: ``laminar-benchmark rebuild`` writes the tables, the figure and the comparison report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .compare import compare, counts, report
from .figure import draw
from .rebuild import rebuild
from .records import default_records_dir, read_records
from .tables import write_all


def main(argv: list[str] | None = None) -> int:
    """Run the command line; return 0 when every rebuilt number equals the printed one, else 1.

    >>> main.__name__
    'main'
    """
    ap = argparse.ArgumentParser(prog="laminar-benchmark", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rb = sub.add_parser("rebuild", help="rebuild Table 1, the figure, the tests and the comparison report")
    rb.add_argument(
        "--records",
        type=Path,
        default=default_records_dir(),
        help="folder with the fold-score files (default: the records shipped with the package)",
    )
    rb.add_argument("--out", type=Path, default=Path("out"), help="output folder")
    rb.add_argument("--boot", type=int, default=2000, help="bootstrap refits of the Elo fit (0 to skip)")
    rb.add_argument("--flips", type=int, default=100_000, help="sign flips of the combined test")
    a = ap.parse_args(argv)
    cells, full = read_records(a.records)
    res = rebuild(cells, full, boot=a.boot, flips=a.flips)
    paths = write_all(res, a.out)
    paths.append(draw(res, a.out / "elo_rank_figure.png"))
    df = compare(res, full, boot=a.boot)
    df.to_csv(a.out / "comparison.csv", index=False)
    text = report(df)
    (a.out / "comparison_report.txt").write_text(text)
    print(text)
    if res.from_printed:
        print("Taken from the printed values: " + "; ".join(res.from_printed))
    print("Written: " + ", ".join(str(p) for p in paths))
    c = counts(df)
    return 0 if c["equal"] == c["rebuilt"] else 1


if __name__ == "__main__":
    sys.exit(main())
