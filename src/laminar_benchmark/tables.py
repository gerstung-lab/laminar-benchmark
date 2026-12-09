# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Write Table 1, the per-task tests and the combined test as CSV and Markdown."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .printed import printed_float
from .rebuild import Rebuilt, fmt3, fmt_p
from .records import GROUPS, METHODS, NON_PUBLIC_TASKS, TASKS, UNITS

HEAD = ["method", "unit", *TASKS, "mean rank", "Elo"]


def table1_frame(r: Rebuilt) -> pd.DataFrame:
    """Return Table 1 as text cells: median and standard deviation per task, mean rank and Elo.

    Laminar's score carries its rank in brackets. Where the Elo could not be rebuilt, the printed value is shown.

    >>> from .records import read_records
    >>> from .rebuild import rebuild
    >>> t = table1_frame(rebuild(*read_records(), boot=0, flips=1000))
    >>> t.columns.tolist()[:3]
    ['method', 'unit', 'cell type']
    """
    rows = []
    for m in METHODS:
        row = {"method": m, "unit": UNITS[m]}
        for t in TASKS:
            if t not in r.medians.get(m, {}):
                row[t] = "-"
                continue
            cell = f"{fmt3(r.medians[m][t])} ±{r.sds[m][t]:.2f}".replace("0.", ".")
            if m == "Laminar":
                cell += f" ({r.ranks[t][m]:g})"
            row[t] = cell
        row["mean rank"] = f"{r.mean_rank[m]:.2f}"
        elo = r.elo[m] if r.elo else printed_float("table1", m, "Elo")
        row["Elo"] = f"{elo:.0f}"
        rows.append(row)
    return pd.DataFrame(rows, columns=["method", "unit", *TASKS, "mean rank", "Elo"])


def to_markdown(df: pd.DataFrame, groups: bool = False) -> str:
    """Render a frame as a Markdown table.

    >>> to_markdown(pd.DataFrame({"a": ["1"], "b": ["2"]})).splitlines()[0]
    '| a | b |'
    """
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    group_of = {m: g for g, ms in GROUPS.items() for m in ms}
    last = None
    for _, row in df.iterrows():
        if groups and row.get("method") in group_of and group_of[row["method"]] != last:
            last = group_of[row["method"]]
            lines.append(f"| *{last}* |" + " |" * (len(cols) - 1))
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def combined_frame(r: Rebuilt) -> pd.DataFrame | None:
    """Return the combined seven-task test as text cells, or ``None`` when it needs absent records.

    >>> combined_frame.__name__
    'combined_frame'
    """
    if r.combined is None:
        return None
    c = r.combined.sort_values("S", ascending=False)
    return pd.DataFrame(
        {
            "comparator": c["comparator"],
            "S": [f"{x:+.2f}" for x in c["S"]],
            "adjusted p": [fmt_p(x) for x in c["adjusted_p"]],
        }
    )


def combined_printed_frame() -> pd.DataFrame:
    """Return the combined test as printed in the paper (used when the non-public records are absent).

    >>> combined_printed_frame().shape[1]
    3
    """
    from .printed import printed

    rows = []
    for m in METHODS:
        s = printed("combined test", m, "S")
        if s is not None:
            rows.append({"comparator": m, "S": f"+{s}", "adjusted p": printed("combined test", m, "adjusted p")})
    return pd.DataFrame(rows)


def write_all(r: Rebuilt, out: Path) -> list[Path]:
    """Write ``table1``, ``per_task_tests`` and ``combined_test`` into ``out`` and return the paths.

    >>> write_all.__name__
    'write_all'
    """
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    t1 = table1_frame(r)
    t1.to_csv(out / "table1.csv", index=False)
    note = ""
    if r.from_printed:
        note = "\nColumns " + " and ".join(NON_PUBLIC_TASKS) + ", and the Elo, are the values printed in the paper.\n"
    (out / "table1.md").write_text(to_markdown(t1, groups=True) + note)
    paths += [out / "table1.csv", out / "table1.md"]
    if not r.pertask.empty:
        pt = r.pertask.copy()
        pt["adjusted_p"] = pt["adjusted_p"].map(fmt_p)
        pt["p"] = pt["p"].map(lambda x: f"{x:.4g}")
        pt["shift"] = pt["shift"].map(lambda x: f"{x:+.3f}")
        pt.to_csv(out / "per_task_tests.csv", index=False)
        paths.append(out / "per_task_tests.csv")
    cf = combined_frame(r)
    if cf is None:
        cf = combined_printed_frame()
    cf.to_csv(out / "combined_test.csv", index=False)
    paths.append(out / "combined_test.csv")
    return paths
