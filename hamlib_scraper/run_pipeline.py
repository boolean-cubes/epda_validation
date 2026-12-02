"""Download HamLib metadata and generate scaling reports."""

import argparse
import csv

from fit_scaling import add_fit_options, analyze_from_args, report_directory
from render_report import render
from scrape_metadata import add_scrape_options, scrape_from_args


def run_collection(args):
    if not args.offline and scrape_from_args(args):
        raise ValueError(f"The {args.dataset or 'metadata'} crawl failed or found no metadata. See the manifest.")
    analyze_from_args(args)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="By default, run both collections. A dataset, metadata path, or root URL selects one collection.",
    )
    add_scrape_options(parser)
    add_fit_options(parser)
    parser.add_argument(
        "--offline", action="store_true",
        help="Analyze existing metadata without making HTTP requests.",
    )
    args = parser.parse_args()

    try:
        both = args.dataset is None and args.metadata_dir is None and args.root_url is None
        if both:
            out = report_directory(args)
            run_collection(argparse.Namespace(**(vars(args) | {"dataset": "chemistry", "report_dir": out})))
            run_collection(argparse.Namespace(**(vars(args) | {
                "dataset": "condensedmatter", "report_dir": out / "condensedmatter",
            })))
            render(out, include_condensedmatter=True)
        else:
            run_collection(args)
            render(report_directory(args))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
