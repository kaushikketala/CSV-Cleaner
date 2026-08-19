"""FUNCTIONALITY 4 -- check data types.

Two deliberately separate jobs:

* :func:`infer_types` -- *checking*. Always safe, never modifies anything.
* :func:`coerce_types` -- *coercing*. Opt-in, and every conversion is logged.

Everything arrives here as strings (the reader uses ``dtype=str``), so typing is
an explicit decision rather than an accident of the CSV parser. That is what
stops zip code ``01234`` silently becoming ``1234``.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .types import ROW_ID, ChangeEvent, ColumnType

TRUE_TOKENS = frozenset({"true", "t", "yes", "y", "1", "on"})
FALSE_TOKENS = frozenset({"false", "f", "no", "n", "0", "off"})
BOOL_TOKENS = TRUE_TOKENS | FALSE_TOKENS

_INT_RE = re.compile(r"^[+-]?\d+$")
_LEADING_ZERO_RE = re.compile(r"^0\d+$")

# Date formats we accept, most specific first. We do not fall back to a
# free-for-all parser -- guessing is how CSV tools corrupt data.
_DATE_FORMATS = (
    "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
    "%Y-%m-%d", "%Y/%m/%d", "%d-%b-%Y", "%d %b %Y", "%b %d, %Y", "%Y%m%d",
)
_AMBIGUOUS_DATE_RE = re.compile(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})$")

DEFAULT_THRESHOLD = 0.95
CATEGORICAL_MAX_RATIO = 0.5
CATEGORICAL_MAX_DISTINCT = 20


def _non_null(series: pd.Series) -> pd.Series:
    return series.dropna().astype(str).str.strip()


def _ratio(matches: int, total: int) -> float:
    return matches / total if total else 0.0


def _try_bool(values: pd.Series) -> float:
    return _ratio(int(values.str.lower().isin(BOOL_TOKENS).sum()), len(values))


def _try_int(values: pd.Series) -> float:
    return _ratio(int(values.str.match(_INT_RE).sum()), len(values))


def _try_float(values: pd.Series) -> float:
    parsed = pd.to_numeric(values, errors="coerce")
    return _ratio(int(parsed.notna().sum()), len(values))


def _try_date(values: pd.Series) -> Tuple[float, Optional[str], bool]:
    """Return (best ratio, format used, is_ambiguous).

    ``is_ambiguous`` is True when the column looks like ``d/m/y`` or ``m/d/y``
    but nothing in it settles which -- i.e. no component anywhere exceeds 12.
    """
    best_ratio, best_fmt = 0.0, None
    for fmt in _DATE_FORMATS:
        parsed = pd.to_datetime(values, format=fmt, errors="coerce")
        ratio = _ratio(int(parsed.notna().sum()), len(values))
        if ratio > best_ratio:
            best_ratio, best_fmt = ratio, fmt

    slashed = values[values.str.match(_AMBIGUOUS_DATE_RE).fillna(False)]
    ambiguous = False
    if len(slashed) and _ratio(len(slashed), len(values)) >= DEFAULT_THRESHOLD:
        # Scan the whole column: any first-or-second component > 12 settles it.
        settled = False
        for value in slashed:
            m = _AMBIGUOUS_DATE_RE.match(value)
            if m and (int(m.group(1)) > 12 or int(m.group(2)) > 12):
                settled = True
                break
        ambiguous = not settled
        if not ambiguous:
            best_ratio = max(best_ratio, _ratio(len(slashed), len(values)))
    return best_ratio, best_fmt, ambiguous


def infer_types(
    df: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
) -> Dict[str, ColumnType]:
    """Infer a type for every column without changing anything."""
    report: Dict[str, ColumnType] = {}

    for col in df.columns:
        if col == ROW_ID:
            continue
        series = df[col]
        values = _non_null(series)
        null_count = int(series.isna().sum())
        distinct = int(values.nunique())
        notes: List[str] = []

        if len(values) == 0:
            report[col] = ColumnType(col, "string", 0.0, True, null_count, 0,
                                     notes=["column is entirely null"])
            continue

        inferred, confidence = "string", 1.0
        fmt = None

        bool_ratio = _try_bool(values)
        int_ratio = _try_int(values)
        float_ratio = _try_float(values)
        date_ratio, date_fmt, date_ambiguous = _try_date(values)

        has_leading_zeros = bool(values.str.match(_LEADING_ZERO_RE).any())

        if bool_ratio >= threshold:
            inferred, confidence = "boolean", bool_ratio
        elif int_ratio >= threshold:
            if has_leading_zeros:
                # Zip codes, SKUs, account numbers. Converting destroys them.
                inferred, confidence = "string", 1.0
                notes.append("numeric-looking but has leading zeros; kept as string")
            else:
                inferred, confidence = "integer", int_ratio
        elif float_ratio >= threshold:
            inferred, confidence = "float", float_ratio
        elif date_ratio >= threshold:
            if date_ambiguous:
                inferred, confidence = "string", 1.0
                notes.append(
                    "ambiguous date order (DD/MM vs MM/DD) -- no value exceeds 12; "
                    "kept as string rather than guessed"
                )
            else:
                inferred, confidence, fmt = "date", date_ratio, date_fmt
        elif distinct <= CATEGORICAL_MAX_DISTINCT and distinct / len(values) <= CATEGORICAL_MAX_RATIO:
            inferred, confidence = "categorical", 1.0

        failures = _failures_for(values, inferred, fmt)
        if failures:
            notes.append(f"{len(failures)} value(s) do not parse as {inferred}")

        if fmt:
            notes.append(f"date format: {fmt}")

        report[col] = ColumnType(
            name=col,
            inferred=inferred,
            confidence=confidence,
            nullable=null_count > 0,
            null_count=null_count,
            distinct_count=distinct,
            failures=failures[:10],
            notes=notes,
        )

    return report


def _failures_for(values: pd.Series, inferred: str, fmt: Optional[str]) -> List[str]:
    """The actual values that do not parse -- the most useful part of the report."""
    if inferred == "boolean":
        bad = values[~values.str.lower().isin(BOOL_TOKENS)]
    elif inferred == "integer":
        bad = values[~values.str.match(_INT_RE).fillna(False)]
    elif inferred == "float":
        bad = values[pd.to_numeric(values, errors="coerce").isna()]
    elif inferred == "date" and fmt:
        bad = values[pd.to_datetime(values, format=fmt, errors="coerce").isna()]
    else:
        return []
    return [str(v) for v in bad.unique()]


def coerce_types(
    df: pd.DataFrame,
    types: Optional[Dict[str, ColumnType]] = None,
    threshold: float = DEFAULT_THRESHOLD,
    on_error: str = "leave",
) -> Tuple[pd.DataFrame, List[ChangeEvent]]:
    """Convert columns to their inferred types.

    ``on_error``:
      * ``leave``  -- if any value fails, keep the whole column as string (default)
      * ``coerce`` -- convert what parses, turn the rest into NA, log each one
      * ``raise``  -- raise on the first failure
    """
    if on_error not in {"leave", "coerce", "raise"}:
        raise ValueError(f"on_error must be leave/coerce/raise, got {on_error!r}")

    types = types or infer_types(df, threshold=threshold)
    out = df.copy()
    events: List[ChangeEvent] = []

    for col, info in types.items():
        if col not in out.columns or info.inferred in {"string", "categorical"}:
            continue
        if info.failures and on_error == "leave":
            continue
        if info.failures and on_error == "raise":
            raise ValueError(
                f"column {col!r}: cannot convert to {info.inferred}; "
                f"offending values: {info.failures[:5]}"
            )

        converted = _convert(out[col], info)
        newly_na = converted.isna() & out[col].notna()
        row_ids = out[ROW_ID] if ROW_ID in out.columns else pd.Series(out.index, index=out.index)
        for idx in out.index[newly_na]:
            events.append(
                ChangeEvent(op=f"dtypes.coerce_failed", row=int(row_ids.loc[idx]),
                            column=col, old=out[col].loc[idx], new=None)
            )
        events.append(
            ChangeEvent(op="dtypes.coerce", row=None, column=col,
                        old="string", new=info.inferred)
        )
        out[col] = converted

    return out, events


def _convert(series: pd.Series, info: ColumnType) -> pd.Series:
    values = series.astype("string").str.strip()
    if info.inferred == "boolean":
        lowered = values.str.lower()
        return lowered.map(
            lambda v: True if v in TRUE_TOKENS else (False if v in FALSE_TOKENS else pd.NA)
        ).astype("boolean")
    if info.inferred == "integer":
        return pd.to_numeric(values, errors="coerce").astype("Int64")
    if info.inferred == "float":
        return pd.to_numeric(values, errors="coerce").astype("Float64")
    if info.inferred == "date":
        fmt = next((n.split("date format: ")[1] for n in info.notes if n.startswith("date format: ")), None)
        return pd.to_datetime(values, format=fmt, errors="coerce")
    return series


def type_report(types: Dict[str, ColumnType]) -> str:
    """Render the inference result as a console table."""
    if not types:
        return "(no columns)"
    rows = [("COLUMN", "TYPE", "CONF", "NULLS", "DISTINCT", "NOTES")]
    for info in types.values():
        note = info.notes[0] if info.notes else ""
        if len(info.notes) > 1:
            note += f" (+{len(info.notes) - 1} more)"
        rows.append((
            info.name, info.inferred, f"{info.confidence:.0%}",
            str(info.null_count), str(info.distinct_count), note,
        ))

    widths = [max(len(r[i]) for r in rows) for i in range(6)]
    widths[5] = min(widths[5], 58)
    lines = []
    for i, row in enumerate(rows):
        cells = [str(c)[:widths[j]].ljust(widths[j]) for j, c in enumerate(row)]
        lines.append("  ".join(cells).rstrip())
        if i == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)
