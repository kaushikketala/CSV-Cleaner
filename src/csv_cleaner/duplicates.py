"""FUNCTIONALITY 6 -- remove duplicate rows.

Runs *before* missing-value filling. ``keep="most_complete"`` picks the row with
the fewest nulls, so filling first would make every candidate look equally
complete and quietly reduce the rule to "keep whichever came first".
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import pandas as pd

from .types import ROW_ID, ChangeEvent

VALID_KEEP = ("first", "last", "most_complete", "none")


def _keys(df: pd.DataFrame, subset: Optional[Sequence[str]]) -> List[str]:
    if subset is None:
        return [c for c in df.columns if c != ROW_ID]
    unknown = [c for c in subset if c not in df.columns]
    if unknown:
        raise KeyError(f"column(s) not in frame: {unknown}")
    return list(subset)


def find_duplicates(
    df: pd.DataFrame,
    subset: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Return every row that participates in a duplicate set. Never mutates."""
    keys = _keys(df, subset)
    if not keys:
        return df.iloc[0:0].copy()
    mask = df.duplicated(subset=keys, keep=False)
    return df.loc[mask].copy()


def drop_duplicates(
    df: pd.DataFrame,
    subset: Optional[Sequence[str]] = None,
    keep: str = "first",
) -> Tuple[pd.DataFrame, List[ChangeEvent], pd.DataFrame]:
    """Remove duplicates, returning the survivors, the log, and what was removed.

    ``subset=None`` matches exact full-row duplicates; ``subset=["email"]``
    matches on a key. ``keep`` may be ``first``, ``last``, ``most_complete``
    (fewest nulls -- not something pandas offers), or ``none`` (drop every
    member of the set).
    """
    if keep not in VALID_KEEP:
        raise ValueError(f"keep must be one of {VALID_KEEP}, got {keep!r}")

    keys = _keys(df, subset)
    if not keys or len(df) < 2:
        return df, [], df.iloc[0:0].copy()

    dup_mask = df.duplicated(subset=keys, keep=False)
    if not dup_mask.any():
        return df, [], df.iloc[0:0].copy()

    row_ids = df[ROW_ID] if ROW_ID in df.columns else pd.Series(df.index, index=df.index)
    data_cols = [c for c in df.columns if c != ROW_ID]

    survivors: List = []
    removed: List = []
    events: List[ChangeEvent] = []

    for _, group in df.loc[dup_mask].groupby(keys, dropna=False, sort=False):
        if keep == "none":
            removed.extend((idx, None) for idx in group.index)
            continue
        if keep == "first":
            winner = group.index[0]
        elif keep == "last":
            winner = group.index[-1]
        else:  # most_complete -- fewest nulls, ties broken by original order
            completeness = group[data_cols].notna().sum(axis=1)
            winner = completeness.idxmax()
        survivors.append(winner)
        removed.extend((idx, winner) for idx in group.index if idx != winner)

    removed_idx = [idx for idx, _ in removed]
    for idx, winner in removed:
        events.append(
            ChangeEvent(
                op="duplicates.drop",
                row=int(row_ids.loc[idx]),
                column=None,
                old=f"duplicate on {keys}",
                new=None if winner is None else f"kept row {int(row_ids.loc[winner])}",
            )
        )

    removed_frame = df.loc[removed_idx].copy()
    if not removed_frame.empty:
        removed_frame["_source_row"] = [int(row_ids.loc[i]) for i in removed_idx]
        removed_frame["_duplicate_of"] = [
            None if w is None else int(row_ids.loc[w]) for _, w in removed
        ]
        removed_frame["_matched_on"] = ", ".join(keys)

    return df.drop(index=removed_idx), events, removed_frame
