# CSV Cleaner

A focused CSV cleaning tool — a CLI plus an importable Python library, built on pandas.

Six functionalities. Five of them form a **shared pipeline that every file goes through
identically**; only missing-value handling varies per file. Every change is logged, nothing
is filled unless you ask, and the input file is never modified.

```
1. Strip whitespace and extra spaces
2. Clean column headers
3. Drop entirely vacant rows and columns
4. Check data types
5. Handle missing values      <-- the only stage that varies
6. Remove duplicates
```

---

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
```

Dependencies are just `pandas` and `pyyaml`.

---

## Quick start

```bash
# inspect a file without changing it
.venv/bin/csvclean profile data/employee_records.csv

# run the full pipeline
.venv/bin/csvclean clean data/employee_records.csv -c configs/employee_records.yaml

# see what would change, write nothing
.venv/bin/csvclean clean data/employee_records.csv -c configs/employee_records.yaml --dry-run

# run all five demo files and print a comparison table
.venv/bin/python run_demo.py
```

---

## The five missing-value methods

Missing values ship as five independent functions. Each demo file in `data/` is a data shape
where **one of them is the method you would actually reach for** in practice.

| Demo file | Method | Why it is the natural choice there |
|---|---|---|
| `survey_responses.csv` | **drop** | You cannot invent a respondent. A response with no ID or no score is not salvageable. |
| `quarterly_sales_report.csv` | **forward fill** | A merged-cell BI export: blanks beneath a label literally mean "same as above". |
| `sensor_readings.csv` | **backward fill** | Firmware/calibration is written only once a device registers, so the *leading* rows are blank — `ffill` structurally cannot reach them. |
| `employee_records.csv` | **statistical** | Real central tendency. A planted salary outlier makes mean ≠ median, which is the argument for median as the default. |
| `customer_contacts.csv` | **placeholder** | Optional contact fields. A mean email is nonsense and dropping would discard valid customers. |

Every file also carries the same background mess — dirty headers, padded whitespace, a fully
blank row, an all-empty column, an exact duplicate, assorted null tokens — so the shared
stages visibly do the same work on all five.

Running `run_demo.py` prints:

```
FILE                    MISSING METHOD  ROWS        COLS        WS  HDR  DUP  FILLED  DROPPED  CONSERVED
survey_responses        DROP            15 -> 7     6 -> 5       7    6    1       0        5        yes
quarterly_sales_report  FORWARD FILL    16 -> 14    6 -> 7       3    6    1      19        0        yes
sensor_readings         BACKWARD FILL   14 -> 12    7 -> 8       2    7    1      12        0        yes
employee_records        STATISTICAL     17 -> 15    7 -> 10      2    7    1       9        0        yes
customer_contacts       PLACEHOLDER     13 -> 11    7 -> 10      3    7    1      18        0        yes
```

`WS`/`HDR`/`DUP` come from the shared stages and behave identically everywhere.
`FILLED`/`DROPPED` come from the one stage that differs.

---

## Pipeline order

The ordering is load-bearing — each step depends on the one before it.

```
1. read                all columns as str, keep_default_na=False
2. normalize_nulls     "NA", "-", "  " -> pd.NA
3. clean_headers       before any column is referenced by name
4. clean_whitespace    before dedupe, so " Ada " and "Ada" match
5. drop_empties        rows + columns, now that nulls are normalized
6. coerce_types        before statistical fills
7. drop_duplicates     before filling, so most_complete stays meaningful
8. handle_missing      <-- the only stage that varies
9. write + report
```

Why it matters:

- **Nulls before empties.** A row of `NA,-,""` does not look empty until the tokens are
  normalized, so it would otherwise survive.
- **Whitespace before dedupe**, so `" Ada "` and `"Ada"` are recognised as the same value.
- **Types before statistical fills**, or the "median" is computed over strings.
- **Dedupe before filling.** `keep="most_complete"` picks the row with the fewest nulls; fill
  first and every candidate looks equally complete, quietly reducing the rule to "keep the
  first one".

One consequence worth knowing: because dedupe runs before filling, two rows that only become
identical *after* a forward fill are not treated as duplicates. That is deliberate — the
alternative silently collapses distinct records.

---

## Configuration

One YAML per file. The `pipeline:` block is **identical across all five demo configs** —
that is the shared pipeline. Only `missing:` differs.

```yaml
input:  {file: data/employee_records.csv}
output: {dir: output/employee_records}

pipeline:                 # identical in all five configs
  normalize_nulls: true
  clean_headers: {style: snake}
  clean_whitespace: true
  drop_empties: {rows: true, columns: true, constants: false}
  coerce_types: {enabled: true, on_error: leave}
  drop_duplicates: {subset: null, keep: most_complete}

missing:                  # the only section that varies
  default: leave
  method: statistic
  columns:
    salary_usd:         {strategy: statistic, method: median, group_by: [department]}
    age:                {strategy: statistic, method: median}
    department:         {strategy: statistic, method: mode}
    performance_rating: {strategy: statistic, method: mode}
```

Strategies: `leave` (default), `drop`, `ffill`, `bfill`, `statistic` (`mean`/`median`/`mode`),
`placeholder`. `ffill`/`bfill`/`statistic` accept `group_by`; `ffill`/`bfill` also accept
`sort_by` and `limit`.

---

## Output

Each run writes to `output/<name>/`:

| File | Contents |
|---|---|
| `cleaned.csv` | the result, including `<column>__was_missing` indicator columns |
| `dropped_rows.csv` | every removed row, with a `_drop_reason` |
| `duplicates.csv` | removed duplicates, with `_duplicate_of` pointing at the survivor |
| `changes.csv` | full audit trail: `op, row, column, old, new` |
| `report.json` | per-stage counts, before/after shape, type report, null report |

### Indicator columns

Any column that gets filled gains a `<column>__was_missing` boolean. Imputation destroys
information; the indicator puts it back, so a filled value stays distinguishable from an
observed one downstream.

```csv
employee_id,department,age,salary_usd,salary_usd__was_missing
E03,Sales,45,60000,True
E08,Sales,27,58000,False
```

---

## Design guarantees

- **Nothing is filled unless asked.** Every column defaults to `leave`. Silent imputation is
  the most dangerous thing a cleaner can do.
- **The input file is never modified.** All writes go to the output directory.
- **Every change is logged** — operation, row, column, old value, new value.
- **Idempotent.** Two runs over the same input produce byte-identical output.
- **Conservation.** `rows_out + dropped_rows + duplicates == rows_in`, checked by `run_demo.py`.
- **Row order is never assumed.** `ffill`/`bfill` warn when no `sort_by` is given, because
  filling an arbitrarily ordered export fabricates data.
- **Identifiers are never imputed.** A column that looks like a unique key raises rather than
  inventing values.
- **Leading zeros survive.** Everything is read as a string; typing is a deliberate, logged
  step, so `01234` does not become `1234`.

---

## Library API

Every functionality is a standalone pure function of the shape
`fn(df, **params) -> (df, [ChangeEvent])`, usable without the pipeline.

```python
from csv_cleaner import (
    normalize_nulls,
    clean_whitespace, clean_headers, drop_empties,
    infer_types, coerce_types,
    drop_missing, forward_fill, backward_fill, fill_statistic, fill_placeholder,
    find_duplicates, drop_duplicates,
    read_csv, run_pipeline, load_config,
)

df = read_csv("data/employee_records.csv")
df, _ = normalize_nulls(df)
df, _ = clean_headers(df, style="snake")
df, events = fill_statistic(df, columns=["salary_usd"],
                            strategy="median", group_by=["department"])

for e in events:
    print(e.op, e.row, e.column, e.old, "->", e.new)
```

---

## Project layout

```
csv_cleaner/
├── run_demo.py                 # runs all five files, prints the comparison table
├── data/                       # five demo CSVs, one per missing-value method
├── configs/                    # one YAML per file; shared pipeline, varying missing block
├── output/                     # generated
└── src/csv_cleaner/
    ├── nulls.py                # shared null-token detection (runs first)
    ├── whitespace.py           # 1
    ├── headers.py              # 2
    ├── empties.py              # 3
    ├── dtypes.py               # 4
    ├── missing.py              # 5 -- the five strategies
    ├── duplicates.py           # 6
    ├── pipeline.py             # orchestrator
    ├── config.py               # YAML loader
    ├── report.py               # output writing + console summary
    └── cli.py                  # csvclean
```

---

## Known limitation

`dtypes._try_date` correctly determines whether a slash-date column is `DD/MM` or `MM/DD` by
scanning for a component greater than 12, but does not yet carry that decision through to
type coercion — so columns like `3/09/2016` are currently left to pandas to guess. None of
the demo files contain slash-dates. Fix pending in `_try_date`.
