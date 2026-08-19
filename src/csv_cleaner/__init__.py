"""csv_cleaner -- a focused CSV cleaner.

Six functionalities, each a standalone pure function of the shape
``fn(df, **params) -> (df, [ChangeEvent])``:

1. whitespace   -- :func:`clean_whitespace`
2. headers      -- :func:`clean_headers`
3. empties      -- :func:`drop_empties`
4. dtypes       -- :func:`infer_types` / :func:`coerce_types`
5. missing      -- :func:`drop_missing`, :func:`forward_fill`, :func:`backward_fill`,
                   :func:`fill_statistic`, :func:`fill_placeholder`
6. duplicates   -- :func:`drop_duplicates`

:func:`run_pipeline` composes 1-4 and 6 identically for every file; only the
missing-value stage is parameterised per file.
"""

from .config import Config, load_config
from .dtypes import coerce_types, infer_types, type_report
from .duplicates import drop_duplicates, find_duplicates
from .empties import (
    drop_constant_columns,
    drop_empties,
    drop_empty_columns,
    drop_empty_rows,
)
from .headers import clean_headers, normalize_header
from .missing import (
    backward_fill,
    drop_missing,
    fill_placeholder,
    fill_statistic,
    forward_fill,
)
from .nulls import missing_report, normalize_nulls
from .pipeline import clean_file, read_csv, run_pipeline
from .types import INDICATOR_SUFFIX, ROW_ID, ChangeEvent, CleanResult, ColumnType
from .whitespace import (
    clean_whitespace,
    collapse_spaces,
    normalize_unicode_spaces,
    strip_whitespace,
)

__version__ = "0.1.0"

__all__ = [
    "Config", "load_config",
    "ChangeEvent", "CleanResult", "ColumnType", "ROW_ID", "INDICATOR_SUFFIX",
    "normalize_nulls", "missing_report",
    "clean_whitespace", "strip_whitespace", "collapse_spaces", "normalize_unicode_spaces",
    "clean_headers", "normalize_header",
    "drop_empties", "drop_empty_rows", "drop_empty_columns", "drop_constant_columns",
    "infer_types", "coerce_types", "type_report",
    "drop_missing", "forward_fill", "backward_fill", "fill_statistic", "fill_placeholder",
    "find_duplicates", "drop_duplicates",
    "read_csv", "run_pipeline", "clean_file",
]
