# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Compare every rebuilt number with the printed one at the printed precision."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .printed import printed_table
from .rebuild import Rebuilt, _fmt, fmt3, fmt_p
from .records import CLASSIFICATION, METHODS, SCALES, TASKS

COLUMNS = ["item", "method", "key", "printed", "rebuilt", "equal", "status"]
STATUS_NOTE = {
    "rebuilt": "recomputed from fold scores and compared",
    "carried over": "the printed value, used because the records of the non-public cohort are absent",
    "not compared": "a printed value that needs the records of the non-public cohort; nothing was recomputed",
}
# Labels of the rows of the comparison table, as plain counts and names.
LABEL = {
    "median above in pairs": "count of method-task pairs with the higher median",
    "subsets with best mean rank": "count of task subsets with the lowest mean rank",
    "significantly higher tests": "count of tests with a significantly higher score",
    "significantly lower tests": "count of tests with a significantly lower score",
    "comparators significantly below in combined test": "count of comparators significantly lower, combined test",
    "bootstrap refits with highest Elo (percent)": "percent of bootstrap refits with the highest Elo",
    "comparators significantly below on pathology region": "count of comparators significantly lower, pathology region",
    "comparators significantly below on WHO grade": "count of comparators significantly lower, WHO grade",
}


def _row(item: str, method: str, key: str, printed: str | None, rebuilt: str, basis: str) -> dict:
    status = "carried over" if basis == "printed" else "rebuilt"
    return {
        "item": item,
        "method": method,
        "key": LABEL.get(key, key),
        "printed": printed,
        "rebuilt": rebuilt,
        "equal": printed == rebuilt,
        "status": status,
    }


def _num(x: float, nd: int) -> str:
    return _fmt(x, nd) if nd else f"{x:.0f}"


def compare(r: Rebuilt, full: bool, boot: int = 0) -> pd.DataFrame:
    """Return one row per printed number with the rebuilt value, whether they are equal and the basis of the value.

    ``status`` is ``rebuilt`` when the number is recomputed from fold scores and compared, ``carried over`` when
    the paper's value was used because the records of the non-public cohort are absent, and ``not compared`` for
    a printed value that nothing could recompute without those records.

    >>> from .records import read_records
    >>> from .rebuild import rebuild
    >>> cells, full = read_records()
    >>> df = compare(rebuild(cells, full, boot=0, flips=1000), full)
    >>> list(df.columns) == COLUMNS
    True
    """
    pt = printed_table()
    rows: list[dict] = []
    nonpub = ("WHO grade", "methylation subclass")

    def basis(task: str | None = None) -> str:
        return "printed" if (not full and (task in nonpub if task else True)) else "records"

    for _, e in pt[pt["table"] == "table1"].iterrows():
        m, col, val = e["row"], e["column"], e["value"]
        if col == "mean rank":
            rows.append(_row("Table 1 mean rank", m, "", val, _num(r.mean_rank[m], 2), basis()))
        elif col == "Elo":
            rb = _num(r.elo[m], 0) if r.elo else val
            rows.append(_row("Table 1 Elo", m, "", val, rb, "records" if r.elo else "printed"))
        else:
            task, kind = col.rsplit(" ", 1)
            x = (r.medians if kind == "median" else r.sds)[m][task]
            rows.append(_row(f"Table 1 {kind}", m, task, val, _num(x, 3 if kind == "median" else 2), basis(task)))
    for _, e in pt[pt["table"] == "rank by task"].iterrows():
        m, t, val = e["row"], e["column"], e["value"]
        rb = r.ranks[t][m]
        rows.append(_row("Figure rank by task", m, t, val, f"{rb:g}", basis(t)))
    for m in METHODS:
        lo = pt[(pt["table"] == "rank range") & (pt["row"] == m)]
        rk = [r.ranks[t][m] for t in TASKS if m in r.ranks[t]]
        for col, v in (("min", min(rk)), ("max", max(rk))):
            pv = lo[lo["column"] == col]["value"].iloc[0]
            rows.append(_row("Figure 3a rank range", m, col, pv, f"{v:g}", "records" if full else "printed"))
    for _, e in pt[pt["table"] == "mean rank by scale"].iterrows():
        m, s, val = e["row"], e["column"], e["value"]
        rows.append(
            _row(
                "Figure 3b mean rank by scale",
                m,
                s,
                val,
                _num(r.mean_rank_scale[m][s], 2),
                "records" if full else "printed",
            )
        )
    for s in SCALES:
        mr = {m: r.mean_rank_scale[m][s] for m in METHODS}
        order = _rank_of(mr)
        for _, e in pt[(pt["table"] == "rank of mean rank by scale") & (pt["column"] == s)].iterrows():
            rows.append(
                _row(
                    "Figure 11d rank of the scale mean",
                    e["row"],
                    s,
                    e["value"],
                    f"{order[e['row']]:g}",
                    "records" if full else "printed",
                )
            )
    sm = r.summary
    for _, e in pt[pt["table"] == "summary"].iterrows():
        key = e["column"]
        got = _summary_value(key, sm, r, e["row"])
        if got is None:
            continue
        rows.append(_row("Summary", e["row"], key, e["value"], got, _summary_basis(key, full)))
    if full and not r.pertask.empty:
        cl = r.pertask[(r.pertask["direction"] == "below") & r.pertask["task"].isin(CLASSIFICATION)]
        who = "; ".join(f"{b}; {a}" for a, b in zip(cl["comparator"], cl["task"]))
        rows.append(
            _row(
                "Text",
                "-",
                "task and method of each significantly lower test on the five classification tasks",
                "cell type; scGPT-spatial",
                who,
                "records",
            )
        )
        p_mc = sm["adjusted p at the multicellular scale against scGPT-spatial"]
        rows.append(
            _row(
                "Text",
                "scGPT-spatial",
                "combined adjusted p of the three multicellular tasks",
                "<.01",
                "<.01" if p_mc < 0.01 else fmt_p(p_mc),
                "records",
            )
        )
    if r.combined is not None:
        for _, c in r.combined.iterrows():
            m = c["comparator"]
            rows.append(_row("Table 18 S", m, "", _pv("S", m), f"{c['S']:.2f}", "records"))
            rows.append(_row("Table 18 adjusted p", m, "", _pv("adjusted p", m), fmt_p(c["adjusted_p"]), "records"))
        n = int((r.combined["adjusted_p"] < 0.05).sum())
        rows.append(
            _row("Summary", "Laminar", "comparators significantly below in combined test", "12", str(n), "records")
        )
    _add_not_compared(rows, pt)
    return pd.DataFrame(rows, columns=COLUMNS)


# Summary values that are rebuilt from public records alone.
_PUBLIC_SUMMARY = {
    "median above in pairs": False,
    "subsets with best mean rank": False,
    "mean rank without region composition": False,
    "comparators significantly below on pathology region": True,
    "shift over Raw counts on pathology region": True,
    "adjusted p over Raw counts on pathology region": True,
    "shift over scVI on pathology region": True,
}


def _summary_basis(key: str, full: bool) -> str:
    """Return ``records`` for a value rebuilt from fold scores, ``printed`` for one that mixes in printed medians."""
    if full or _PUBLIC_SUMMARY.get(key, False):
        return "records"
    return "printed"


def _add_not_compared(rows: list[dict], pt: pd.DataFrame) -> None:
    """Append a row for each printed summary or combined-test value that no row above rebuilt."""
    seen = {(r["item"], r["method"], r["key"]) for r in rows}
    for _, e in pt[pt["table"] == "summary"].iterrows():
        key = LABEL.get(e["column"], e["column"])
        if ("Summary", e["row"], key) not in seen:
            rows.append(
                {
                    "item": "Summary",
                    "method": e["row"],
                    "key": key,
                    "printed": e["value"],
                    "rebuilt": "",
                    "equal": None,
                    "status": "not compared",
                }
            )
    for _, e in pt[pt["table"] == "combined test"].iterrows():
        item = "Table 18 S" if e["column"] == "S" else "Table 18 adjusted p"
        if (item, e["row"], "") not in seen:
            rows.append(
                {
                    "item": item,
                    "method": e["row"],
                    "key": "",
                    "printed": e["value"],
                    "rebuilt": "",
                    "equal": None,
                    "status": "not compared",
                }
            )


def _pv(col: str, m: str) -> str | None:
    pt = printed_table()
    hit = pt[(pt["table"] == "combined test") & (pt["row"] == m) & (pt["column"] == col)]
    return None if hit.empty else str(hit["value"].iloc[0])


def _rank_of(vals: dict[str, float]) -> dict[str, float]:
    """Competition rank of each value from low to high; equal values share the lowest rank."""
    srt = sorted(vals.values())
    out = {}
    for m, v in vals.items():
        out[m] = float(sum(1 for x in srt if x < v - 1e-9) + 1)
    return out


def _summary_value(key: str, sm: dict, r: Rebuilt, who: str) -> str | None:
    lookup = {
        "median above in pairs": ("median above in pairs", lambda v: f"{v:.0f}"),
        "subsets with best mean rank": ("subsets with best mean rank", lambda v: f"{v:.0f}"),
        "significantly higher tests": ("significantly higher tests", lambda v: f"{v:.0f}"),
        "significantly lower tests": ("significantly lower tests", lambda v: f"{v:.0f}"),
        "mean rank without region composition": (
            "mean rank without region composition"
            if who == "Laminar"
            else "mean rank without region composition, scGPT-spatial",
            lambda v: f"{v:.2f}",
        ),
        "S over five multicellular and tissue-core tasks against scGPT-spatial": (
            "S over five multicellular and tissue-core tasks against scGPT-spatial",
            lambda v: f"{v:.2f}",
        ),
        "comparators significantly below on pathology region": (
            "comparators significantly below on pathology region",
            lambda v: f"{v:.0f}",
        ),
        "comparators significantly below on WHO grade": (
            "comparators significantly below on WHO grade",
            lambda v: f"{v:.0f}",
        ),
        "shift over Raw counts on pathology region": (
            "shift over Raw counts on pathology region",
            lambda v: _fmt(v, 3),
        ),
        "adjusted p over Raw counts on pathology region": (
            "adjusted p over Raw counts on pathology region",
            lambda v: _fmt(v, 3),
        ),
        "shift over scVI on pathology region": ("shift over scVI on pathology region", lambda v: _fmt(v, 3)),
        "bootstrap refits with highest Elo (percent)": ("bootstrap share with highest Elo", lambda v: f"{100 * v:.1f}"),
    }
    if key not in lookup:
        return None
    k, f = lookup[key]
    if k not in sm:
        return None
    return f(sm[k])


def counts(df: pd.DataFrame) -> dict[str, int]:
    """Return the three counts: rebuilt and compared, carried over from the printed values, not compared.

    >>> row = _row("Table 1 Elo", "Laminar", "", "1674", "1674", "records")
    >>> counts(pd.DataFrame([row], columns=COLUMNS))
    {'rebuilt': 1, 'equal': 1, 'carried over': 0, 'not compared': 0}
    """
    rebuilt = df[df["status"] == "rebuilt"]
    return {
        "rebuilt": len(rebuilt),
        "equal": int(rebuilt["equal"].sum()),
        "carried over": int((df["status"] == "carried over").sum()),
        "not compared": int((df["status"] == "not compared").sum()),
    }


def report(df: pd.DataFrame) -> str:
    """Return the text of the comparison report: three counts and every difference with both values.

    >>> row = _row("Table 1 Elo", "Laminar", "", "1674", "1674", "records")
    >>> report(pd.DataFrame([row], columns=COLUMNS)).splitlines()[0]
    'Rebuilt from the records and compared with the printed value: 1 numbers, 1 equal, 0 differ.'
    """
    c = counts(df)
    bad = df[(df["status"] == "rebuilt") & (df["equal"] == False)]  # noqa: E712
    lines = [
        f"Rebuilt from the records and compared with the printed value: {c['rebuilt']} numbers, "
        f"{c['equal']} equal, {len(bad)} differ.",
        f"Carried over from the printed values (the records of the non-public cohort are absent): "
        f"{c['carried over']} numbers.",
        f"Not compared (printed values that need those records): {c['not compared']} numbers.",
        "The column status of comparison.csv gives the state of each number.",
    ]
    for item, g in df[df["status"] == "rebuilt"].groupby("item", sort=False):
        lines.append(f"- {item}: {len(g)} rebuilt, {int(g['equal'].sum())} equal")
    for _, b in bad.iterrows():
        lines.append(
            f"DIFFERENCE {b['item']} | {b['method']} | {b['key']}: printed {b['printed']}, rebuilt {b['rebuilt']}"
        )
    return "\n".join(lines) + "\n"


__all__ = ["compare", "counts", "report", "COLUMNS", "fmt3", "np"]
