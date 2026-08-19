"""The shared pipeline.

Steps 1-7 and 9 are **identical for every file**. Only step 8 -- missing values
-- is parameterised per file. That is the whole point of the demo set.

    1. read                all columns as str, keep_default_na=False
    2. normalize_nulls     "NA", "-", "  " -> pd.NA
    3. clean_headers       before any column is referenced by name
    4. clean_whitespace    before dedupe, so " Ada " and "Ada" match
    5. drop_empties        rows + columns, now that nulls are normalised
    6. coerce_types        before statistical fills
    7. drop_duplicates     before filling, so most_complete stays meaningful
    8. handle_missing      <-- THE ONLY STAGE THAT VARIES
    9. write + report

One ordering subtlety worth naming: because dedupe runs before filling, two rows
that only become identical *after* a forward fill are not treated as duplicates.
That is deliberate -- the alternative silently collapses distinct records.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from . import duplicates as dup_mod
from . import missing as missing_mod
from .config import Config, ColumnRule
from .dtypes import coerce_types, infer_types
from .empties import drop_empties
from .headers import clean_headers, normalize_header
from .nulls import missing_report, normalize_nulls
from .types import INDICATOR_SUFFIX, ROW_ID, ChangeEvent, CleanResult
from .whitespace import clean_whitespace


# --------------------------------------------------------------------------
# step 1 -- read
# --------------------------------------------------------------------------

def read_csv(path) -> pd.DataFrame:
    """Read every column as a string.

    ``keep_default_na=False`` stops pandas turning ``"NA"`` into a float NaN
    behind our back, and ``dtype=str`` keeps ``01234`` from becoming ``1234``.
    Typing is a later, explicit, logged decision.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    df.insert(0, ROW_ID, range(1, len(df) + 1))  # 1-based, matches the data lines
    return df


# --------------------------------------------------------------------------
# step 8 -- the varying stage
# --------------------------------------------------------------------------

def _rule_order(rules: Dict[str, ColumnRule]) -> List[ColumnRule]:
    """Fill group-by keys before the columns that group on them.

    ``salary_usd`` grouped by ``department`` needs ``department`` to already be
    filled, otherwise the rows with a missing department fall outside every
    group and quietly get the global fallback instead.
    """
    ordered: List[ColumnRule] = []
    placed = set()

    def place(rule: ColumnRule, seen: frozenset) -> None:
        if rule.column in placed or rule.column in seen:
            return
        for key in rule.group_by or ():
            dep = rules.get(key)
            if dep is not None:
                place(dep, seen | {rule.column})
        if rule.column not in placed:
            ordered.append(rule)
            placed.add(rule.column)

    for rule in rules.values():
        place(rule, frozenset())
    return ordered


def handle_missing(
    df: pd.DataFrame,
    config: Config,
) -> tuple[pd.DataFrame, List[ChangeEvent], pd.DataFrame]:
    """Apply this file's missing-value strategy. The only per-file stage."""
    events: List[ChangeEvent] = []
    dropped_frames: List[pd.DataFrame] = []

    # A table-level drop (e.g. "drop rows where everything is missing").
    if config.missing_drop:
        spec = dict(config.missing_drop)
        before = df
        df, evs = missing_mod.drop_missing(df, **spec)
        events.extend(evs)
        dropped_frames.append(_removed(before, df, "missing: " + str(spec)))

    for rule in _rule_order(config.columns):
        if rule.column not in df.columns:
            continue  # e.g. the column was dropped as entirely empty
        if rule.strategy == "leave":
            continue

        if rule.strategy == "drop":
            before = df
            df, evs = missing_mod.drop_missing(df, how="any", subset=[rule.column])
            dropped_frames.append(_removed(before, df, f"missing: {rule.column}"))
        elif rule.strategy == "ffill":
            df, evs = missing_mod.forward_fill(
                df, columns=[rule.column], limit=rule.limit,
                sort_by=rule.sort_by, group_by=rule.group_by)
        elif rule.strategy == "bfill":
            df, evs = missing_mod.backward_fill(
                df, columns=[rule.column], limit=rule.limit,
                sort_by=rule.sort_by, group_by=rule.group_by)
        elif rule.strategy == "statistic":
            df, evs = missing_mod.fill_statistic(
                df, columns=[rule.column], strategy=rule.method, group_by=rule.group_by)
        elif rule.strategy == "placeholder":
            df, evs = missing_mod.fill_placeholder(
                df, columns=[rule.column], value=rule.value)
        else:  # pragma: no cover -- ColumnRule validates on construction
            raise ValueError(f"unhandled strategy {rule.strategy!r}")
        events.extend(evs)

    return df, events, _concat(dropped_frames)


def _concat(frames: List[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate the non-empty frames, keeping today's dtype behaviour.

    Dropped-row frames routinely contain all-NA columns, which pandas 2.x warns
    about deprecating. The current behaviour is the one we want and every frame
    here already shares a schema, so the warning is noise.
    """
    live = [f for f in frames if not f.empty]
    if not live:
        return pd.DataFrame()
    if len(live) == 1:
        return live[0].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return pd.concat(live, ignore_index=True)


def _removed(before: pd.DataFrame, after: pd.DataFrame, reason: str) -> pd.DataFrame:
    gone = before.loc[before.index.difference(after.index)].copy()
    if not gone.empty:
        gone["_drop_reason"] = reason
    return gone


# --------------------------------------------------------------------------
# the orchestrator
# --------------------------------------------------------------------------

def run_pipeline(config: Config) -> CleanResult:
    """Run all nine steps and return everything they produced."""
    changes: List[ChangeEvent] = []
    dropped: List[pd.DataFrame] = []
    stats: Dict[str, Any] = {"file": str(config.input_file), "name": config.name}

    # 1. read
    df = read_csv(config.input_file)
    raw = df.copy()
    stats["rows_in"] = len(df)
    stats["columns_in"] = len(df.columns) - 1  # minus ROW_ID

    # 2. normalise nulls
    if config.stage("normalize_nulls"):
        df, evs = normalize_nulls(df, extra_tokens=config.extra_null_tokens)
        changes.extend(evs)
        stats["null_tokens_normalized"] = len(evs)

    # 3. headers
    header_cfg = config.stage("clean_headers")
    if header_cfg:
        style = header_cfg.get("style", "snake") if isinstance(header_cfg, dict) else "snake"
        df, evs = clean_headers(df, style=style)
        changes.extend(evs)
        stats["headers_renamed"] = len(evs)
        stats["header_map"] = df.attrs.get("header_map", {})

    # Captured after renaming so the before/after comparison keys line up.
    stats["nulls_before"] = missing_report(df)

    # 4. whitespace
    if config.stage("clean_whitespace"):
        df, evs = clean_whitespace(df)
        changes.extend(evs)
        stats["whitespace_cells_cleaned"] = len(evs)

    # 5. empties
    empties_cfg = config.stage("drop_empties") or {}
    if empties_cfg:
        before = df
        df, evs = drop_empties(
            df,
            rows=empties_cfg.get("rows", True),
            columns=empties_cfg.get("columns", True),
            constants=empties_cfg.get("constants", False),
        )
        changes.extend(evs)
        dropped.append(_removed(before, df, "empty row"))
        stats["empty_rows_dropped"] = sum(1 for e in evs if e.op == "empties.drop_row")
        stats["empty_columns_dropped"] = [
            e.column for e in evs if e.op in {"empties.drop_column", "empties.drop_constant"}
        ]

    # 6. types
    types = infer_types(df)
    coerce_cfg = config.stage("coerce_types") or {}
    if coerce_cfg.get("enabled", True):
        df, evs = coerce_types(df, types=types, on_error=coerce_cfg.get("on_error", "leave"))
        changes.extend(evs)
        stats["columns_coerced"] = [e.column for e in evs if e.op == "dtypes.coerce"]

    # 7. duplicates
    dup_cfg = config.stage("drop_duplicates") or {}
    removed_dups = pd.DataFrame()
    if dup_cfg:
        df, evs, removed_dups = dup_mod.drop_duplicates(
            df,
            subset=_resolve_subset(dup_cfg.get("subset"), header_cfg),
            keep=dup_cfg.get("keep", "first"),
        )
        changes.extend(evs)
        stats["duplicates_removed"] = len(removed_dups)

    # 8. missing values -- the only stage that varies
    df, evs, missing_dropped = handle_missing(df, config)
    changes.extend(evs)
    if not missing_dropped.empty:
        dropped.append(missing_dropped)
    stats["missing_method"] = config.missing_method or "leave"
    stats["cells_filled"] = sum(1 for e in evs if e.op.startswith("missing.")
                                and e.op not in {"missing.drop_row", "missing.drop_column"})
    stats["rows_dropped_missing"] = sum(1 for e in evs if e.op == "missing.drop_row")
    stats["indicator_columns"] = [c for c in df.columns if c.endswith(INDICATOR_SUFFIX)]
    stats["nulls_after"] = missing_report(df)
    stats["rows_out"] = len(df)
    stats["columns_out"] = len([c for c in df.columns if c != ROW_ID])

    dropped_frame = _concat(dropped)

    stats["raw"] = raw  # kept for the conservation check in the demo runner
    return CleanResult(
        df=df,
        changes=changes,
        dropped_rows=dropped_frame,
        duplicates=removed_dups,
        type_report=infer_types(df),
        stats=stats,
    )


def _resolve_subset(subset, header_cfg) -> Optional[List[str]]:
    """Config names dedupe keys in original form; headers have been normalised."""
    if not subset:
        return None
    style = header_cfg.get("style", "snake") if isinstance(header_cfg, dict) else "snake"
    return [normalize_header(c, style=style) for c in subset]


def clean_file(config_path, root: Optional[Path] = None) -> CleanResult:
    """Convenience wrapper: load a YAML config and run the pipeline."""
    from .config import load_config

    return run_pipeline(load_config(config_path, root=root))
