"""Make slide-ready quartic scaling plots from HamLib electronic metadata."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np

from grouping import PRIMARY_HYDROGEN_ID, load_all_groups

METADATA_ROOT = Path(__file__).resolve().parent / "metadata"
STANDARD_CSV = Path("electronic/standard/chemistry_electronic_standard.csv")

# Presentation settings
FIGURE_SIZE = (12.8, 7.2)
HYDROGEN_SUBTITLE = (
    r"HamLib linear hydrogen ($\mathrm{H}_N$, $R=1.0\,\mathrm{\AA}$, STO-6G, JW)  •  "
    r"Theoretical upper bound  $O(n^4)$"
)
POOLED_SUBTITLE = (
    r"HamLib electronic/standard (heterogeneous cross-molecule pool, JW)  •  "
    r"Upper bound  $O(n^4)$"
)
POINT_COLOR = "#126d86"
FIT_COLOR = "#ad4b13"
TEXT_COLOR = "#12283c"
HYDROGEN_QUBIT_TICKS = [4, 8, 16, 32, 64, 120]
HYDROGEN_TERM_TICKS = [10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000]
POOLED_QUBIT_TICKS = [4, 8, 16, 32, 64]
POOLED_TERM_TICKS = [10, 100, 1_000, 10_000, 100_000, 1_000_000]
PNG_DPI = 200


def default_metadata():
    current = METADATA_ROOT / "chemistry" / STANDARD_CSV
    legacy = METADATA_ROOT / STANDARD_CSV
    return legacy if not current.is_file() and legacy.is_file() else current


def read_medians(metadata, *, dataset_matches=None):
    terms_by_size = defaultdict(list)
    seen = {}
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"nqubits", "terms"}.issubset(rows.fieldnames or []):
            raise ValueError(f"{metadata} must contain nqubits and terms columns.")
        for row in rows:
            if dataset_matches is not None and not dataset_matches(row.get("Dataset") or ""):
                continue
            n, m = int(row["nqubits"]), int(row["terms"])
            if n <= 0 or m < 0:
                raise ValueError(f"Invalid qubit or term count on line {rows.line_num}.")
            identity = (row.get("File"), row.get("Dataset"))
            if all(identity):
                if identity in seen:
                    if seen[identity] != (n, m):
                        raise ValueError(f"Conflicting counts for {identity} on line {rows.line_num}.")
                    continue
                seen[identity] = (n, m)
            if m > 0:
                terms_by_size[n].append(m)

    if len(terms_by_size) < 2:
        raise ValueError("Need positive term counts at two or more qubit sizes.")
    sizes = sorted(terms_by_size)
    return np.array(sizes), np.array([np.median(terms_by_size[n]) for n in sizes])


def load_group_series(metadata_root, group_id):
    grouped = load_all_groups(metadata_root)
    group = next((g for g in grouped.groups if g.group_id == group_id), None)
    if group is None:
        raise ValueError(f"Group {group_id!r} not found under {metadata_root}")
    if not group.is_unique_per_n:
        raise ValueError(f"Group {group_id!r} has duplicate nqubits instances.")
    ordered = sorted(group.records, key=lambda r: r.qubits)
    return np.array([r.qubits for r in ordered]), np.array([r.terms for r in ordered], dtype=float)


def plot(metadata_root, output_dir, *, mode="linear-hydrogen", metadata_csv=None):
    if mode == "linear-hydrogen":
        qubits, terms = load_group_series(metadata_root, PRIMARY_HYDROGEN_ID)
        save_scaling_plot(
            qubits, terms, output_dir / "hydrogen-linear-quartic",
            exponent=4, fit_name="Quartic fit", subtitle=HYDROGEN_SUBTITLE,
            qubit_ticks=HYDROGEN_QUBIT_TICKS, term_ticks=HYDROGEN_TERM_TICKS,
            point_label="Linear H$_N$ chain (1 instance per $n$)",
        )
    elif mode == "pooled-standard":
        if metadata_csv is not None:
            qubits, medians = read_medians(
                metadata_csv, dataset_matches=lambda d: d.startswith("/ham_JW")
            )
        else:
            grouped = load_all_groups(metadata_root)
            std = next((g for g in grouped.groups if g.group_id == "electronic_standard_jw"), None)
            if std is None:
                raise ValueError(f"electronic_standard_jw not found under {metadata_root}")
            by_n = defaultdict(list)
            for r in std.records:
                if r.terms > 0:
                    by_n[r.qubits].append(r.terms)
            sizes = sorted(by_n)
            qubits = np.array(sizes)
            medians = np.array([np.median(by_n[n]) for n in sizes])
        save_scaling_plot(
            qubits, medians, output_dir / "electronic-standard-quartic",
            exponent=4, fit_name="Quartic fit", subtitle=POOLED_SUBTITLE,
            qubit_ticks=POOLED_QUBIT_TICKS, term_ticks=POOLED_TERM_TICKS,
            point_label="Cross-molecule median (JW, heterogeneous)",
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")


def save_scaling_plot(
    qubits, medians, output, *, exponent, fit_name, subtitle, qubit_ticks, term_ticks,
    point_label="Median at each qubit count",
):
    # Fit log(M) = log(a) + exponent * log(n), weighting every qubit size equally.
    coefficient = np.exp(np.mean(np.log(medians) - exponent * np.log(qubits)))
    grid = np.geomspace(qubits[0], qubits[-1], 250)
    fitted = coefficient * grid ** exponent
    power = "n" if exponent == 1 else f"n^{{{exponent}}}"

    fig, ax = plt.subplots(figsize=FIGURE_SIZE, facecolor="white")
    fig.subplots_adjust(left=0.14, right=0.94, top=0.85, bottom=0.15)
    fig.text(0.14, 0.92, subtitle, fontsize=15, color="#40566a", va="top")
    ax.set(
        xscale="log", yscale="log",
        xlim=(qubits[0] / 1.13, qubits[-1] * 1.13),
        ylim=(min(medians.min(), fitted.min()) / 1.5, max(medians.max(), fitted.max()) * 1.8),
    )
    observed = ax.scatter(
        qubits, medians, s=76, color=POINT_COLOR, edgecolor="white",
        linewidth=1, zorder=3, label=point_label,
    )
    (fit,) = ax.plot(
        grid, fitted, color=FIT_COLOR, lw=3, zorder=2,
        label=rf"{fit_name}  $M = {coefficient:.3g}{power}$",
    )

    ax.xaxis.set_major_locator(FixedLocator(qubit_ticks))
    ax.yaxis.set_major_locator(FixedLocator(term_ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color="#dce4eb", linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#9aaebf")
    ax.tick_params(axis="both", labelsize=13, colors=TEXT_COLOR, length=0, pad=8)
    ax.set_xlabel("Qubits, $n$", fontsize=16, color=TEXT_COLOR, labelpad=10)
    ax.set_ylabel("Pauli terms, $M$", fontsize=16, color=TEXT_COLOR, labelpad=13)
    ax.legend(handles=[observed, fit], loc="upper left", frameon=False, fontsize=13.5)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=PNG_DPI)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("linear-hydrogen", "pooled-standard"), default="linear-hydrogen",
        help="Default plots controlled linear hydrogen R1.0 STO-6G (JW).",
    )
    parser.add_argument("--metadata-root", type=Path, default=METADATA_ROOT)
    parser.add_argument("--metadata", type=Path, default=None, help="Optional single CSV for --mode pooled-standard.")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    args = parser.parse_args()
    plot(args.metadata_root, args.output_dir, mode=args.mode, metadata_csv=args.metadata)
