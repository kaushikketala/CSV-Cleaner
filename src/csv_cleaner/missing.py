"""FUNCTIONALITY 5 -- handle missing values.

Five independent strategies, each usable on its own:

============  ==========================  ==================================
Function      Fills?                      Typical data shape
============  ==========================  ==================================
drop_missing  no -- removes rows/columns  unsalvageable records
forward_fill  yes                         merged-cell / "same as above" export
backward_fill yes                         metadata written after the fact
fill_statistic yes                        numeric columns with real central
                                          tendency; categorical -> mode
fill_placeholder yes                      optional free-text / categorical
============  ==========================  ==================================

Every function that *fills* also emits a ``<column>__was_missing`` indicator
column. Imputation destroys information; the indicator puts it back, so a filled
value stays distinguishable from an observed one downstream.
"""

from __future__ import annotations

import warnings
from typing import Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from .types import INDICATOR_SUFFIX, ROW_ID, ChangeEvent

VALID_STATISTICS = ("mean", "median", "mode")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _target_columns(df: pd.DataFrame, columns: Optional[Iterable[str]]) -> List[str]:
    if columns is None:
        return [c for c in df.columns if c != ROW_ID and not c.endswith(INDICATOR_SUFFIX)]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"column(s) not in frame: {missing}")
    return list(columns)


def _row_ids(df: pd.DataFrame) -> pd.Series:
    return df[ROW_ID] if ROW_ID in df.columns else pd.Series(df.index, index=df.index)


def _guard_id_column(df: pd.DataFrame, column: str) -> None:
    """Refuse to impute a column that behaves like a primary key.

    Fabricating an identifier is never right -- it silently invents records that
    joins and dedupe will then treat as real.
    """
    non_null = df[column].dropna()
    if len(non_null) < 3:
        return
    looks_unique = non_null.nunique() == len(non_null)
    named_like_id = column.lower().endswith(("_id", "id")) or column.lower() in {"id", "key", "uuid"}
    if looks_unique and named_like_id:
        raise ValueError(
            f"refusing to impute {column!r}: it looks like a unique identifier. "
            f"Use drop_missing() on it instead."
        )


def _add_indicator(
    out: pd.DataFrame,
    column: str,
    was_missing: pd.Series,
) -> None:
    """Record which cells of ``column`` were missing before the fill."""
    name = f"{column}{INDICATOR_SUFFIX}"
    if name in out.columns:
        out[name] = out[name].astype("boolean") | was_missing.astype("boolean")
    else:
        out[name] = was_missing.astype("boolean")


def _sorted_view(
    df: pd.DataFrame,
    sort_by: Optional[Sequence[str]],
    op: str,
) -> Tuple[pd.DataFrame, Optional[pd.Index]]:
    """Return the frame in fill order, plus the index needed to restore it.

    Positional fills are only meaningful when the row order means something.
    Forward-filling an arbitrarily ordered export is data fabrication, so we
    warn loudly when no ordering is established.
    """
    if not sort_by:
        warnings.warn(
            f"{op}: no sort_by given -- filling in the file's existing row order. "
            f"If that order is not meaningful, this fabricates data.",
            stacklevel=3,
        )
        return df, None
    original = df.index
    return df.sort_values(list(sort_by), kind="stable"), original


def _log_fills(
    before: pd.Series,
    after: pd.Series,
    row_ids: pd.Series,
    column: str,
    op: str,
) -> Tuple[List[ChangeEvent], pd.Series]:
    filled = before.isna() & after.notna()
    events = [
        ChangeEvent(op=op, row=int(row_ids.loc[idx]), column=column,
                    old=None, new=after.loc[idx])
        for idx in after.index[filled]
    ]
    return events, before.isna()


# --------------------------------------------------------------------------
# 5.1 DROP
# --------------------------------------------------------------------------

def drop_missing(
    df: pd.DataFrame,
    how: str = "any",
    subset: Optional[Sequence[str]] = None,
    thresh: Optional[int] = None,
    axis: str = "rows",
) -> Tuple[pd.DataFrame, List[ChangeEvent]]:
    """Remove rows (or columns) on the basis of missingness.

    * ``how="all"``   -- drop rows where every field is missing
    * ``how="any"``   -- drop rows with any missing field
    * ``subset=[...]``-- only consider these columns, i.e. rows missing a
      *critical* field. This is the common case: you cannot invent a respondent.
    * ``thresh=N``    -- keep rows with at least N non-null values
    * ``axis="columns"`` with ``thresh`` as a percentage -- drop columns above
      that null percentage

    Nothing is filled, so no indicator columns are produced.
    """
    if axis not in {"rows", "columns"}:
        raise ValueError(f"axis must be 'rows' or 'columns', got {axis!r}")

    data_cols = [c for c in df.columns if c != ROW_ID]

    if axis == "columns":
        limit = 100.0 if thresh is None else float(thresh)
        victims = [c for c in data_cols if 100.0 * df[c].isna().mean() >= limit]
        if not victims:
            return df, []
        events = [
            ChangeEvent(op="missing.drop_column", row=None, column=c,
                        old=f"{100.0 * df[c].isna().mean():.1f}% null", new=None)
            for c in victims
        ]
        return df.drop(columns=victims), events

    considered = list(subset) if subset else data_cols
    unknown = [c for c in considered if c not in df.columns]
    if unknown:
        raise KeyError(f"column(s) not in frame: {unknown}")

    block = df[considered]
    if thresh is not None:
        doomed = block.notna().sum(axis=1) < thresh
        reason = f"fewer than {thresh} non-null values"
    elif how == "all":
        doomed = block.isna().all(axis=1)
        reason = "all considered fields missing"
    elif how == "any":
        doomed = block.isna().any(axis=1)
        reason = f"missing one of {considered}"
    else:
        raise ValueError(f"how must be 'any' or 'all', got {how!r}")

    if not doomed.any():
        return df, []

    row_ids = _row_ids(df)
    events = [
        ChangeEvent(op="missing.drop_row", row=int(row_ids.loc[idx]), column=None,
                    old=reason, new=None)
        for idx in df.index[doomed]
    ]
    return df.loc[~doomed].copy(), events


# --------------------------------------------------------------------------
# 5.2 / 5.3 FORWARD AND BACKWARD FILL
# --------------------------------------------------------------------------

def _directional_fill(
    df: pd.DataFrame,
    method: str,
    columns: Optional[Iterable[str]],
    limit: Optional[int],
    sort_by: Optional[Sequence[str]],
    group_by: Optional[Sequence[str]],
) -> Tuple[pd.DataFrame, List[ChangeEvent]]:
    op = f"missing.{'ffill' if method == 'ffill' else 'bfill'}"
    targets = _target_columns(df, columns)
    for col in targets:
        _guard_id_column(df, col)

    ordered, original_index = _sorted_view(df, sort_by, op)
    out = ordered.copy()
    row_ids = _row_ids(out)
    events: List[ChangeEvent] = []

    for col in targets:
        before = out[col].copy()
        if group_by:
            grouper = out[list(group_by)]
            # A group key that is itself missing would silently pool unrelated
            # rows together, so those rows are excluded from the fill entirely.
            valid = grouper.notna().all(axis=1)
            filled = before.copy()
            if valid.any():
                filled.loc[valid] = (
                    before.loc[valid]
                    .groupby([grouper.loc[valid, k] for k in group_by], sort=False)
                    .transform(lambda s: s.ffill(limit=limit) if method == "ffill"
                               else s.bfill(limit=limit))
                )
        else:
            filled = before.ffill(limit=limit) if method == "ffill" else before.bfill(limit=limit)

        evs, was_missing = _log_fills(before, filled, row_ids, col, op)
        if not evs:
            continue
        out[col] = filled
        _add_indicator(out, col, was_missing)
        events.extend(evs)

    if original_index is not None:
        out = out.reindex(original_index)
    return out, events


def forward_fill(
    df: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,
    sort_by: Optional[Sequence[str]] = None,
    group_by: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, List[ChangeEvent]]:
    """Carry the last observed value forward.

    The right choice when blanks beneath a value literally mean "same as above"
    -- merged-cell report exports, grouped listings. It recovers the author's
    intent rather than guessing.

    ``group_by`` confines the fill to a group so one region's value can never
    leak into the next one. ``limit`` stops a single value propagating across
    hundreds of rows.
    """
    return _directional_fill(df, "ffill", columns, limit, sort_by, group_by)


def backward_fill(
    df: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,
    sort_by: Optional[Sequence[str]] = None,
    group_by: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, List[ChangeEvent]]:
    """Carry the next observed value backward.

    Its distinct job is the **leading edge** -- the rows before the first
    observed value, which :func:`forward_fill` structurally cannot reach. The
    classic case is metadata that only gets written once a device or session
    registers, but which applies retroactively to earlier rows.
    """
    return _directional_fill(df, "bfill", columns, limit, sort_by, group_by)


# --------------------------------------------------------------------------
# 5.4 STATISTICAL
# --------------------------------------------------------------------------

def fill_statistic(
    df: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
    strategy: str = "median",
    group_by: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, List[ChangeEvent]]:
    """Fill with a column statistic.

    * ``mean``   -- numeric; sensitive to outliers
    * ``median`` -- numeric; the default, robust to skew
    * ``mode``   -- categorical; first mode on ties, chosen deterministically

    ``group_by`` computes the statistic *within* a group -- median salary per
    department rather than one global median. That is usually far more accurate
    and costs nothing extra.
    """
    if strategy not in VALID_STATISTICS:
        raise ValueError(f"strategy must be one of {VALID_STATISTICS}, got {strategy!r}")

    targets = _target_columns(df, columns)
    out = df.copy()
    row_ids = _row_ids(out)
    events: List[ChangeEvent] = []

    for col in targets:
        _guard_id_column(out, col)
        before = out[col].copy()
        if not before.isna().any():
            continue

        if strategy in {"mean", "median"} and not _is_numeric(before):
            raise TypeError(
                f"cannot apply {strategy!r} to non-numeric column {col!r} "
                f"(dtype {before.dtype}); use strategy='mode' or fill_placeholder()"
            )

        if group_by:
            filled = _grouped_statistic(out, col, strategy, list(group_by))
        else:
            value = _statistic(before, strategy)
            filled = before if value is None else before.fillna(value)

        evs, was_missing = _log_fills(before, filled, row_ids, col, f"missing.{strategy}")
        if not evs:
            continue
        out[col] = filled
        _add_indicator(out, col, was_missing)
        events.extend(evs)

    return out, events


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _statistic(series: pd.Series, strategy: str):
    non_null = series.dropna()
    if non_null.empty:
        return None
    if strategy == "mean":
        return non_null.mean()
    if strategy == "median":
        return non_null.median()
    modes = non_null.mode()
    # `.mode()` returns every tied value sorted; taking the first makes the
    # result deterministic across runs.
    return modes.iloc[0] if len(modes) else None


def _grouped_statistic(df: pd.DataFrame, col: str, strategy: str, group_by: List[str]) -> pd.Series:
    """Fill within each group, then use the global statistic as a backstop.

    A group whose values are *all* missing has no statistic of its own; falling
    back to the global one is better than leaving the cell empty, and the
    indicator column still marks it as imputed.
    """
    series = df[col]
    grouper = df[group_by]
    valid = grouper.notna().all(axis=1)

    filled = series.copy()
    if valid.any():
        keys = [grouper.loc[valid, k] for k in group_by]
        filled.loc[valid] = series.loc[valid].groupby(keys, sort=False).transform(
            lambda s: s.fillna(_statistic(s, strategy)) if s.notna().any() else s
        )

    fallback = _statistic(series, strategy)
    if fallback is not None:
        filled = filled.fillna(fallback)
    return filled


# --------------------------------------------------------------------------
# 5.5 PLACEHOLDER
# --------------------------------------------------------------------------

TYPE_DEFAULTS = {
    "string": "UNKNOWN",
    "numeric": 0,
    "boolean": False,
}


def fill_placeholder(
    df: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
    value=None,
    per_type: bool = True,
) -> Tuple[pd.DataFrame, List[ChangeEvent]]:
    """Fill with an explicit sentinel.

    The right call for free-text and categorical columns where no statistic is
    meaningful and dropping would discard otherwise-valid records. Pass an
    explicit ``value``, or leave it ``None`` and let ``per_type`` supply
    ``"UNKNOWN"`` / ``0`` / ``False`` by dtype. Dates are left as ``NaT`` --
    there is no honest placeholder for a date.
    """
    targets = _target_columns(df, columns)
    out = df.copy()
    row_ids = _row_ids(out)
    events: List[ChangeEvent] = []

    for col in targets:
        before = out[col].copy()
        if not before.isna().any():
            continue

        if value is not None:
            placeholder = value
        elif per_type:
            placeholder = _default_for(before)
        else:
            placeholder = TYPE_DEFAULTS["string"]

        if placeholder is None:  # dates: nothing honest to put here
            continue

        filled = before.astype(object).fillna(placeholder) if before.dtype.kind not in "biufc" \
            else before.fillna(placeholder)

        evs, was_missing = _log_fills(before, filled, row_ids, col, "missing.placeholder")
        if not evs:
            continue
        out[col] = filled
        _add_indicator(out, col, was_missing)
        events.extend(evs)

    return out, events


def _default_for(series: pd.Series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return None
    if pd.api.types.is_bool_dtype(series):
        return TYPE_DEFAULTS["boolean"]
    if pd.api.types.is_numeric_dtype(series):
        return TYPE_DEFAULTS["numeric"]
    return TYPE_DEFAULTS["string"]
