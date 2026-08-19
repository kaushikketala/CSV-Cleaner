"""YAML configuration.

Every demo config shares a byte-identical ``pipeline:`` block -- that is the
shared pipeline. Only the ``missing:`` block differs between files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

STRATEGIES = ("leave", "drop", "ffill", "bfill", "statistic", "placeholder")

DEFAULT_PIPELINE: Dict[str, Any] = {
    "normalize_nulls": True,
    "clean_headers": {"style": "snake"},
    "clean_whitespace": True,
    "drop_empties": {"rows": True, "columns": True, "constants": False},
    "coerce_types": {"enabled": True, "on_error": "leave"},
    "drop_duplicates": {"subset": None, "keep": "most_complete"},
}


@dataclass
class ColumnRule:
    column: str
    strategy: str = "leave"
    method: str = "median"          # statistic only
    value: Any = None               # placeholder only
    limit: Optional[int] = None     # ffill / bfill only
    sort_by: Optional[List[str]] = None
    group_by: Optional[List[str]] = None

    def __post_init__(self):
        if self.strategy not in STRATEGIES:
            raise ValueError(
                f"column {self.column!r}: unknown strategy {self.strategy!r}; "
                f"expected one of {STRATEGIES}"
            )


@dataclass
class Config:
    input_file: Path
    output_dir: Path
    pipeline: Dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_PIPELINE))
    missing_default: str = "leave"
    missing_method: Optional[str] = None      # the headline method, for reporting
    missing_drop: Optional[Dict[str, Any]] = None
    columns: Dict[str, ColumnRule] = field(default_factory=dict)
    extra_null_tokens: Optional[List[str]] = None
    name: str = ""

    def stage(self, key: str) -> Any:
        return self.pipeline.get(key, DEFAULT_PIPELINE.get(key))


def load_config(path, root: Optional[Path] = None) -> Config:
    """Read a YAML config. Relative paths resolve against the config's parent."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = Path(root) if root else path.parent.parent

    inp = raw.get("input") or {}
    out = raw.get("output") or {}
    if "file" not in inp:
        raise ValueError(f"{path}: missing required key input.file")

    input_file = Path(inp["file"])
    if not input_file.is_absolute():
        input_file = base / input_file

    output_dir = Path(out.get("dir", f"output/{input_file.stem}"))
    if not output_dir.is_absolute():
        output_dir = base / output_dir

    pipeline = dict(DEFAULT_PIPELINE)
    for key, value in (raw.get("pipeline") or {}).items():
        if isinstance(value, dict) and isinstance(pipeline.get(key), dict):
            merged = dict(pipeline[key])
            merged.update(value)
            pipeline[key] = merged
        else:
            pipeline[key] = value

    missing = raw.get("missing") or {}
    rules = {
        col: ColumnRule(column=col, **(spec or {}))
        for col, spec in (missing.get("columns") or {}).items()
    }

    return Config(
        input_file=input_file,
        output_dir=output_dir,
        pipeline=pipeline,
        missing_default=missing.get("default", "leave"),
        missing_method=missing.get("method"),
        missing_drop=missing.get("drop"),
        columns=rules,
        extra_null_tokens=raw.get("null_tokens"),
        name=input_file.stem,
    )
