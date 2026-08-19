"""FUNCTIONALITY 2 -- clean column headers."""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .types import ROW_ID, ChangeEvent

_NON_ALNUM = re.compile(r"[^0-9a-zA-Z]+")
_MULTI_UNDERSCORE = re.compile(r"_{2,}")
_WS = re.compile(r"\s+")


def _to_snake(name: str) -> str:
    name = _NON_ALNUM.sub("_", name)
    name = _MULTI_UNDERSCORE.sub("_", name).strip("_")
    return name.lower()


def _to_camel(name: str) -> str:
    parts = [p for p in _NON_ALNUM.split(name) if p]
    if not parts:
        return ""
    return parts[0].lower() + "".join(p.capitalize() for p in parts[1:])


def normalize_header(name: str, style: str = "snake", index: int = 0) -> str:
    """Normalise one header. See :func:`clean_headers` for the full contract."""
    text = "" if name is None else str(name)

    # 1-3. trim, unicode-normalise, collapse internal whitespace
    text = text.strip()
    text = unicodedata.normalize("NFKC", text)
    text = _WS.sub(" ", text).strip()

    # 4-6. style
    if style == "snake":
        text = _to_snake(text)
    elif style == "camel":
        text = _to_camel(text)
    elif style == "lower":
        text = text.lower()
    elif style == "upper":
        text = text.upper()
    elif style == "none":
        pass
    else:
        raise ValueError(f"unknown header style: {style!r}")

    # 7. must be a valid Python identifier -- a leading digit is not
    if text and text[0].isdigit():
        text = "col_" + text

    # 8. an empty result still needs a name
    if not text:
        text = f"column_{index}"

    return text


def clean_headers(
    df: pd.DataFrame,
    style: str = "snake",
    max_length: Optional[int] = None,
) -> Tuple[pd.DataFrame, List[ChangeEvent]]:
    """Normalise every column header and resolve collisions.

    ``"Revenue (USD)"`` -> ``revenue_usd``, ``" Respondent ID "`` ->
    ``respondent_id``, ``"2024 Sales"`` -> ``col_2024_sales``. Two headers that
    normalise to the same name become ``name`` and ``name_1``.
    """
    out = df.copy()
    events: List[ChangeEvent] = []
    mapping: Dict[str, str] = {}
    seen: Dict[str, int] = {}
    new_names: List[str] = []

    for i, original in enumerate(out.columns):
        if original == ROW_ID:  # internal bookkeeping column, left alone
            new_names.append(original)
            continue

        name = normalize_header(original, style=style, index=i)
        if max_length:
            name = name[:max_length].rstrip("_")

        # 9. deduplicate collisions
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
            seen[name] = 0
        else:
            seen[name] = 0

        new_names.append(name)
        mapping[str(original)] = name
        if str(original) != name:
            events.append(
                ChangeEvent(op="headers.rename", row=None, column=name,
                            old=str(original), new=name)
            )

    out.columns = new_names
    out.attrs["header_map"] = mapping
    return out, events
