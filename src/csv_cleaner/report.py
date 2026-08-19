"""Output writing and reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from .config import Config
from .dtypes import type_report
from .types import ROW_ID, CleanResult


def write_outputs(result: CleanResult, config: Config, dry_run: bool = False) -> List[Path]:
    """Write cleaned.csv, dropped_rows.csv, duplicates.csv, changes.csv, report.json."""
    out_dir = Path(config.output_dir)
    written: List[Path] = []

    if dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "report.json"
        path.write_text(json.dumps(build_report(result), indent=2, default=str), encoding="utf-8")
        return [path]

    out_dir.mkdir(parents=True, exist_ok=True)

    cleaned = result.df.drop(columns=[ROW_ID], errors="ignore")
    cleaned.to_csv(out_dir / "cleaned.csv", index=False, lineterminator="\n")
    written.append(out_dir / "cleaned.csv")

    for name, frame in (
        ("dropped_rows.csv", result.dropped_rows),
        ("duplicates.csv", result.duplicates),
    ):
        if frame is not None and not frame.empty:
            frame.to_csv(out_dir / name, index=False, lineterminator="\n")
            written.append(out_dir / name)

    changes = result.changes_frame()
    changes.to_csv(out_dir / "changes.csv", index=False, lineterminator="\n")
    written.append(out_dir / "changes.csv")

    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(build_report(result), indent=2, default=str), encoding="utf-8")
    written.append(report_path)

    return written


def build_report(result: CleanResult) -> Dict[str, Any]:
    stats = {k: v for k, v in result.stats.items() if k != "raw"}
    ops: Dict[str, int] = {}
    for change in result.changes:
        ops[change.op] = ops.get(change.op, 0) + 1

    return {
        "file": stats.get("file"),
        "missing_value_method": stats.get("missing_method"),
        "shape": {
            "rows_in": stats.get("rows_in"),
            "rows_out": stats.get("rows_out"),
            "columns_in": stats.get("columns_in"),
            "columns_out": stats.get("columns_out"),
        },
        "operations": ops,
        "stats": stats,
        "types": {name: info.as_dict() for name, info in result.type_report.items()},
    }


def console_summary(result: CleanResult) -> str:
    """A human-readable block for one file."""
    s = result.stats
    lines = [
        f"  rows      {s.get('rows_in')} -> {s.get('rows_out')}",
        f"  columns   {s.get('columns_in')} -> {s.get('columns_out')}",
        f"  headers renamed        {s.get('headers_renamed', 0)}",
        f"  null tokens normalized {s.get('null_tokens_normalized', 0)}",
        f"  whitespace cells fixed {s.get('whitespace_cells_cleaned', 0)}",
        f"  empty rows dropped     {s.get('empty_rows_dropped', 0)}",
        f"  empty columns dropped  {s.get('empty_columns_dropped', []) or 'none'}",
        f"  duplicates removed     {s.get('duplicates_removed', 0)}",
        f"  MISSING METHOD         {s.get('missing_method')}",
        f"    cells filled         {s.get('cells_filled', 0)}",
        f"    rows dropped         {s.get('rows_dropped_missing', 0)}",
        f"    indicator columns    {s.get('indicator_columns', []) or 'none'}",
    ]
    before = s.get("nulls_before", {}).get("per_column", {})
    after = s.get("nulls_after", {}).get("per_column", {})
    changed = [
        f"{c}: {before.get(c, {}).get('null_count', 0)} -> {after[c]['null_count']}"
        for c in after
        if before.get(c, {}).get("null_count", 0) != after[c]["null_count"]
    ]
    if changed:
        lines.append("  nulls per column       " + "; ".join(changed))
    return "\n".join(lines)


def profile_text(df: pd.DataFrame, types, nulls: dict, dup_count: int) -> str:
    """The `csvclean profile` output."""
    parts = [
        f"rows: {len(df)}   columns: {len([c for c in df.columns if c != ROW_ID])}",
        "",
        type_report(types),
        "",
        f"duplicate rows (exact): {dup_count}",
    ]
    sentinels = nulls.get("suspicious_sentinels")
    if sentinels:
        parts += ["", "suspicious numeric sentinels (reported, never converted):"]
        for col, hits in sentinels.items():
            for hit in hits:
                parts.append(f"  {col}: value {hit['value']} appears {hit['count']} times")
    return "\n".join(parts)
