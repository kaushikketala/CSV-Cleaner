#!/usr/bin/env python3
"""Run the identical shared pipeline over all five demo files.

Every file goes through the same stages 1-7 and 9. Only stage 8 -- missing
values -- differs, and the comparison table at the end makes that visible.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from csv_cleaner import load_config, run_pipeline  # noqa: E402
from csv_cleaner.report import console_summary, write_outputs  # noqa: E402

FILES = [
    ("survey_responses",       "DROP"),
    ("quarterly_sales_report", "FORWARD FILL"),
    ("sensor_readings",        "BACKWARD FILL"),
    ("employee_records",       "STATISTICAL"),
    ("customer_contacts",      "PLACEHOLDER"),
]


def main() -> int:
    rows = []
    for name, label in FILES:
        config = load_config(ROOT / "configs" / f"{name}.yaml", root=ROOT)
        result = run_pipeline(config)
        write_outputs(result, config)

        print(f"\n=== {name}  [missing-value method: {label}] " + "=" * max(0, 24 - len(name)))
        print(console_summary(result))

        s = result.stats
        # Conservation: every input row is either kept, dropped, or a duplicate.
        kept = s["rows_out"]
        dropped = len(result.dropped_rows) if result.dropped_rows is not None else 0
        dupes = len(result.duplicates) if result.duplicates is not None else 0
        conserved = (kept + dropped + dupes) == s["rows_in"]

        rows.append({
            "file": name,
            "method": label,
            "rows": f"{s['rows_in']} -> {s['rows_out']}",
            "cols": f"{s['columns_in']} -> {s['columns_out']}",
            "ws": s.get("whitespace_cells_cleaned", 0),
            "hdr": s.get("headers_renamed", 0),
            "dupes": s.get("duplicates_removed", 0),
            "filled": s.get("cells_filled", 0),
            "dropped": s.get("rows_dropped_missing", 0),
            "ok": "yes" if conserved else "NO",
        })

    print("\n" + "=" * 108)
    print("SHARED PIPELINE, ONE VARYING STAGE".center(108))
    print("=" * 108)
    header = (
        f"{'FILE':<24}{'MISSING METHOD':<16}{'ROWS':<12}{'COLS':<10}"
        f"{'WS':>4}{'HDR':>5}{'DUP':>5}{'FILLED':>8}{'DROPPED':>9}{'CONSERVED':>11}"
    )
    print(header)
    print("-" * 108)
    for r in rows:
        print(
            f"{r['file']:<24}{r['method']:<16}{r['rows']:<12}{r['cols']:<10}"
            f"{r['ws']:>4}{r['hdr']:>5}{r['dupes']:>5}{r['filled']:>8}"
            f"{r['dropped']:>9}{r['ok']:>11}"
        )
    print("-" * 108)
    print("WS/HDR/DUP come from the shared stages and behave identically everywhere.")
    print("FILLED and DROPPED come from stage 8, which is the only per-file difference.")
    print("\nOutputs written to output/<file>/")
    return 0 if all(r["ok"] == "yes" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
