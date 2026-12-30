"""Download HamLib physics/chemistry metadata and run the unified scaling pipeline."""

import argparse
import csv
from pathlib import Path

from export_benchmarks import export_benchmarks
from fit_scaling import add_fit_options, analyze
from render_report import render
from scrape_metadata import DATASET_URLS, add_scrape_options, scrape_from_args
from validate_chemistry import audit as audit_chemistry


def scrape_collections(args):
    selected = [args.dataset] if args.dataset else ["chemistry", "condensedmatter"]
    for name in selected:
        if name not in DATASET_URLS:
            raise ValueError(f"Unsupported collection: {name}")
        sub_args = argparse.Namespace(**(vars(args) | {"dataset": name}))
        if scrape_from_args(sub_args):
            raise ValueError(f"The {name} crawl failed or found no metadata. See the manifest.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_scrape_options(parser)
    add_fit_options(parser)
    parser.add_argument(
        "--offline", action="store_true",
        help="Analyze existing metadata without making HTTP requests.",
    )
    parser.add_argument(
        "--include-all-variants", action="store_true",
        help="Export all unique controlled variant families in benchmark_instances.csv.",
    )
    args = parser.parse_args()

    try:
        if not args.offline:
            scrape_collections(args)
        out = args.report_dir
        analysis, grouped = analyze(
            args.metadata_root, out,
            min_comparison_sizes=args.min_comparison_sizes,
            min_improvement=args.min_improvement,
        )
        export_benchmarks(
            analysis, grouped, out,
            include_all_variants=args.include_all_variants,
        )
        if (args.metadata_root / "chemistry").is_dir():
            (out / "chemistry_validation.md").write_text(
                audit_chemistry(args.metadata_root), encoding="utf-8"
            )
            print(f"Wrote {out / 'chemistry_validation.md'}")
        render(out)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
