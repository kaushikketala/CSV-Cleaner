"""FUNCTIONALITY 3 -- drop entirely vacant rows and columns.

Depends on :func:`csv_cleaner.nulls.normalize_nulls` having already run.
Otherwise a row of ``NA,-,""`` does not look empty and survives.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import pandas as pd

from .types import ROW_ID, ChangeEvent


def _data_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c != ROW_ID]


def drop_empty_rows(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[ChangeEvent]]:
    """Drop rows where every data field is missing."""
    cols = _data_columns(df)
    if not cols:
        return df, []

    empty = df[cols].isna().all(axis=1)
    if not empty.any():
        return df, []

    row_ids = df[ROW_ID] if ROW_ID in df.columns else pd.Series(df.index, index=df.index)
    events = [
        ChangeEvent(op="empties.drop_row", row=int(row_ids.loc[idx]), column=None,
                    old="<empty row>", new=None)
        for idx in df.index[empty]
    ]
    return df.loc[~empty].copy(), events


def drop_empty_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[ChangeEvent]]:
    """Drop columns that hold no values at all."""
    victims = [c for c in _data_columns(df) if df[c].isna().all()]
    if not victims:
        return df, []

    events = [
        ChangeEvent(op="empties.drop_column", row=None, column=c, old="<empty column>", new=None)
        for c in victims
    ]
    return df.drop(columns=victims), events


def drop_constant_columns(
    df: pd.DataFrame,
    keep: Optional[Iterable[str]] = None,
) -> Tuple[pd.DataFrame, List[ChangeEvent]]:
    """Drop columns holding a single distinct value -- they carry no information."""
    protected = set(keep or ())
    victims = []
    for c in _data_columns(df):
        if c in protected:
            continue
        non_null = df[c].dropna()
        if len(non_null) > 1 and non_null.nunique() == 1:
            victims.append(c)

    if not victims:
        return df, []

    events = [
        ChangeEvent(op="empties.drop_constant", row=None, column=c,
                    old=f"<constant: {df[c].dropna().iloc[0]!r}>", new=None)
        for c in victims
    ]
    return df.drop(columns=victims), events


def drop_empties(
    df: pd.DataFrame,
    rows: bool = True,
    columns: bool = True,
    constants: bool = False,
) -> Tuple[pd.DataFrame, List[ChangeEvent]]:
    """Rows first, then columns -- dropping empty rows can empty a column."""
    events: List[ChangeEvent] = []
    if rows:
        df, evs = drop_empty_rows(df)
        events.extend(evs)
    if columns:
        df, evs = drop_empty_columns(df)
        events.extend(evs)
    if constants:
        df, evs = drop_constant_columns(df)
        events.extend(evs)
    return df, events
