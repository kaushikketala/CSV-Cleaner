"""Shared data structures.

Every functionality in this package follows the same signature shape::

    fn(df, **params) -> tuple[pd.DataFrame, list[ChangeEvent]]

which is what makes each one independently usable and trivially composable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

# Column added alongside the original row index so we can always point a
# ChangeEvent back at the line it came from in the source file, even after
# rows have been dropped or reordered.
ROW_ID = "_row_order"

# Suffix for the indicator columns emitted whenever a value is filled.
INDICATOR_SUFFIX = "__was_missing"


@dataclass(frozen=True)
class ChangeEvent:
    """One recorded modification.

    ``row`` is the original source row number; ``None`` means the change was
    column-level (a rename, a dropped column) rather than cell-level.
    """

    op: str
    row: Optional[int] = None
    column: Optional[str] = None
    old: Any = None
    new: Any = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "op": self.op,
            "row": self.row,
            "column": self.column,
            "old": self.old,
            "new": self.new,
        }


@dataclass
class ColumnType:
    """What we believe a column holds, and how sure we are."""

    name: str
    inferred: str  # integer | float | boolean | date | categorical | string
    confidence: float  # ratio of non-null values that parse as `inferred`
    nullable: bool
    null_count: int
    distinct_count: int
    failures: List[str] = field(default_factory=list)  # up to 10 real values that did not parse
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "column": self.name,
            "inferred": self.inferred,
            "confidence": round(self.confidence, 4),
            "nullable": self.nullable,
            "null_count": self.null_count,
            "distinct_count": self.distinct_count,
            "failures": self.failures,
            "notes": self.notes,
        }


@dataclass
class CleanResult:
    """Everything a pipeline run produced."""

    df: pd.DataFrame
    changes: List[ChangeEvent] = field(default_factory=list)
    dropped_rows: Optional[pd.DataFrame] = None
    duplicates: Optional[pd.DataFrame] = None
    type_report: Dict[str, ColumnType] = field(default_factory=dict)
    stats: Dict[str, Any] = field(default_factory=dict)

    def changes_frame(self) -> pd.DataFrame:
        if not self.changes:
            return pd.DataFrame(columns=["op", "row", "column", "old", "new"])
        frame = pd.DataFrame([c.as_dict() for c in self.changes])
        # Column-level events carry row=None; without a nullable integer dtype
        # pandas widens the whole column to float and prints "7.0".
        frame["row"] = frame["row"].astype("Int64")
        return frame
