"""Command line interface: ``csvclean``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Config, load_config
from .duplicates import find_duplicates
from .dtypes import infer_types
from .nulls import missing_report, normalize_nulls
from .pipeline import read_csv, run_pipeline
from .report import console_summary, profile_text, write_outputs


def _profile(args) -> int:
    df = read_csv(args.file)
    df, _ = normalize_nulls(df)
    types = infer_types(df)
    nulls = missing_report(df)
    dups = len(find_duplicates(df.drop(columns=["_row_order"], errors="ignore")))
    print(profile_text(df, types, nulls, dups))
    return 0


def _clean(args) -> int:
    if args.config:
        config = load_config(args.config)
    else:
        # No config: run the shared pipeline with defaults and leave every
        # missing value alone. Filling is always an explicit opt-in.
        path = Path(args.file)
        config = Config(
            input_file=path,
            output_dir=Path(args.out_dir) if args.out_dir else Path("output") / path.stem,
            name=path.stem,
        )
    if args.out_dir:
        config.output_dir = Path(args.out_dir)

    result = run_pipeline(config)
    print(f"{config.name}")
    print(console_summary(result))

    written = write_outputs(result, config, dry_run=args.dry_run)
    print("  dry run -- no data written" if args.dry_run else "  wrote:")
    for path in written:
        print(f"    {path}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="csvclean",
        description="Clean a CSV: whitespace, headers, empties, dtypes, missing values, duplicates.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_profile = sub.add_parser("profile", help="inspect a file without changing it")
    p_profile.add_argument("file")
    p_profile.set_defaults(func=_profile)

    p_clean = sub.add_parser("clean", help="run the full pipeline")
    p_clean.add_argument("file", nargs="?", help="input CSV (omit if -c supplies it)")
    p_clean.add_argument("-c", "--config", help="YAML config")
    p_clean.add_argument("-o", "--out-dir", help="override the output directory")
    p_clean.add_argument("--dry-run", action="store_true", help="report only, write no data")
    p_clean.set_defaults(func=_clean)

    args = parser.parse_args(argv)
    if args.command == "clean" and not args.file and not args.config:
        parser.error("clean needs either a FILE or -c CONFIG")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
