"""Shared missing-value detection.

This runs first in the pipeline so that every later stage sees one consistent
representation of "missing". Without it, a row of ``NA,-,""`` does not look
empty and survives :func:`csv_cleaner.empties.drop_empty_rows`, and a "median"
is computed over a column that still contains the string ``"NULL"``.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Tuple

import pandas as pd

from .types import ROW_ID, ChangeEvent

#: Tokens treated as missing. Matched case-insensitively after trimming.
NULL_TOKENS = frozenset(
    {
        # empty-ish
        "",
        # the null-token zoo
        "na", "n/a", "n.a.", "null", "none", "nil", "nan",
        "-", "--", "?", ".", "_",
        "unknown", "missing", "blank", "empty", "tbd",
        # Excel error values
        "#n/a", "#value!", "#ref!", "#div/0!", "#name?", "#num!", "#null!",
    }
)

#: Numeric values that are *often* missing markers but are also legitimate data.
#: We report these as suspicious and never convert them -- 0 is a real value for
#: `discount` and a missing marker for `weight`, and only a human knows which.
SUSPICIOUS_SENTINELS = (-1, 0, 999, 9999, -9999, 99999)

# Whitespace that ``str.strip()`` alone will not remove: non-breaking space,
# zero-width space, zero-width non-joiner/joiner, BOM.
_INVISIBLE = " ​‌‍﻿"
_WS_RE = re.compile(r"^[\s" + _INVISIBLE + r"]*$")


def is_null_token(value) -> bool:
    """True if ``value`` should be treated as missing."""
    if value is None or value is pd.NA:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    if not isinstance(value, str):
        return False
    if _WS_RE.match(value):
        return True
    return value.strip().lower() in NULL_TOKENS


def normalize_nulls(
    df: pd.DataFrame,
    extra_tokens: Optional[Iterable[str]] = None,
) -> Tuple[pd.DataFrame, List[ChangeEvent]]:
    """Replace every recognised null token with ``pd.NA``.

    Only object/string columns are touched; numeric columns cannot hold tokens.
    """
    tokens = set(NULL_TOKENS)
    if extra_tokens:
        tokens |= {str(t).strip().lower() for t in extra_tokens}

    out = df.copy()
    events: List[ChangeEvent] = []
    row_ids = out[ROW_ID] if ROW_ID in out.columns else pd.Series(out.index, index=out.index)

    for col in out.columns:
        if col == ROW_ID or out[col].dtype.kind not in "OSU":
            continue
        series = out[col]
        mask = series.map(lambda v: is_null_token(v) and v is not pd.NA and not _already_na(v))
        mask = mask.fillna(False).astype(bool)
        if not mask.any():
            continue
        for idx in series.index[mask]:
            events.append(
                ChangeEvent(
                    op="nulls.normalize",
                    row=int(row_ids.loc[idx]),
                    column=col,
                    old=series.loc[idx],
                    new=None,
                )
            )
        out.loc[mask, col] = pd.NA

    return out, events


def _already_na(value) -> bool:
    if value is None or value is pd.NA:
        return True
    return isinstance(value, float) and pd.isna(value)


def missing_report(df: pd.DataFrame) -> dict:
    """Per-column null counts plus the distribution of nulls-per-row."""
    cols = [c for c in df.columns if c != ROW_ID]
    total = len(df)
    per_column = {}
    for col in cols:
        n = int(df[col].isna().sum())
        per_column[col] = {
            "null_count": n,
            "null_pct": round(100.0 * n / total, 2) if total else 0.0,
        }

    nulls_per_row = df[cols].isna().sum(axis=1) if cols else pd.Series(dtype=int)
    distribution = (
        {int(k): int(v) for k, v in nulls_per_row.value_counts().sort_index().items()}
        if total
        else {}
    )

    return {
        "rows": total,
        "per_column": per_column,
        "nulls_per_row": distribution,
        "suspicious_sentinels": _find_sentinels(df, cols),
    }


def _find_sentinels(df: pd.DataFrame, cols) -> dict:
    """Flag numeric columns with a suspicious frequency spike at a sentinel value.

    Reported only -- never converted.
    """
    found = {}
    for col in cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) < 5:
            continue
        for sentinel in SUSPICIOUS_SENTINELS:
            count = int((series == sentinel).sum())
            # A spike is >=20% of values sitting on one sentinel.
            if count and count / len(series) >= 0.20:
                found.setdefault(col, []).append({"value": sentinel, "count": count})
    return found
