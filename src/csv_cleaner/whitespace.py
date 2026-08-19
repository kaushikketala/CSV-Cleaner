"""FUNCTIONALITY 1 -- strip whitespace and extra spaces."""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Tuple

import pandas as pd

from .types import ROW_ID, ChangeEvent

# Unicode spaces that look like a space but are not one: non-breaking space,
# en/em spaces, thin space, ideographic space, and the zero-width family.
_UNICODE_SPACES = {
    " ": " ",  # no-break space
    " ": " ",
    " ": " ", " ": " ", " ": " ", " ": " ",
    " ": " ", " ": " ", " ": " ", " ": " ",
    " ": " ", " ": " ", " ": " ",
    " ": " ",  # narrow no-break space
    " ": " ",
    "　": " ",  # ideographic space
    "​": "",   # zero-width space
    "‌": "",   # zero-width non-joiner
    "‍": "",   # zero-width joiner
    "﻿": "",   # BOM / zero-width no-break space
    "\t": " ",
    "\r": " ",
    "\n": " ",
}
_UNICODE_RE = re.compile("|".join(re.escape(k) for k in _UNICODE_SPACES))
_MULTISPACE_RE = re.compile(r" {2,}")


def _string_columns(df: pd.DataFrame, columns: Optional[Iterable[str]]) -> List[str]:
    if columns is not None:
        return [c for c in columns if c in df.columns and c != ROW_ID]
    return [c for c in df.columns if c != ROW_ID and df[c].dtype.kind in "OSU"]


def _apply(
    df: pd.DataFrame,
    columns: Optional[Iterable[str]],
    op: str,
    transform,
) -> Tuple[pd.DataFrame, List[ChangeEvent]]:
    """Apply ``transform`` to every string cell, logging each actual change."""
    out = df.copy()
    events: List[ChangeEvent] = []
    row_ids = out[ROW_ID] if ROW_ID in out.columns else pd.Series(out.index, index=out.index)

    for col in _string_columns(out, columns):
        series = out[col]
        new = series.map(lambda v: transform(v) if isinstance(v, str) else v)
        # Elementwise, because `!=` over an object column holding pd.NA raises
        # "boolean value of NA is ambiguous".
        changed = pd.Series(
            [isinstance(a, str) and a != b for a, b in zip(series, new)],
            index=series.index,
        )
        if not changed.any():
            continue
        for idx in series.index[changed]:
            events.append(
                ChangeEvent(
                    op=op,
                    row=int(row_ids.loc[idx]),
                    column=col,
                    old=series.loc[idx],
                    new=new.loc[idx],
                )
            )
        out[col] = new

    return out, events


def normalize_unicode_spaces(df, columns=None):
    """Convert non-breaking / zero-width / tab characters to plain spaces.

    Must run *before* stripping: a value padded with U+00A0 survives a naive
    ``.strip()`` completely intact, which is a genuinely confusing bug to chase.
    """
    return _apply(df, columns, "whitespace.unicode", lambda v: _UNICODE_RE.sub(
        lambda m: _UNICODE_SPACES[m.group()], v))


def strip_whitespace(df, columns=None):
    """Remove leading and trailing whitespace."""
    return _apply(df, columns, "whitespace.trim", lambda v: v.strip())


def collapse_spaces(df, columns=None):
    """Collapse runs of two or more internal spaces into one."""
    return _apply(df, columns, "whitespace.collapse", lambda v: _MULTISPACE_RE.sub(" ", v))


def clean_whitespace(
    df: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
) -> Tuple[pd.DataFrame, List[ChangeEvent]]:
    """All three passes, in the order that makes them correct."""
    events: List[ChangeEvent] = []
    for fn in (normalize_unicode_spaces, strip_whitespace, collapse_spaces):
        df, evs = fn(df, columns)
        events.extend(evs)
    return df, events
