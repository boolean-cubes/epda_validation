"""Render a Markdown summary and a PDF report from the scaling analysis."""

import argparse
from collections import Counter
import json
from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import numpy as np

from fit_scaling import best_by, predict_log

STATUS = {
    "superpolynomial_candidate": "Super-polynomial candidate",
    "inconclusive": "Inconclusive validation",
    "no_superpolynomial_signal": "No super-polynomial signal",
    "descriptive_fit": "Descriptive fit",
    "one_fitted_size": "One positive-term qubit size",
    "no_positive_data": "No positive term counts",
}
SCREENED = {"superpolynomial_candidate", "inconclusive", "no_superpolynomial_signal"}
OBSERVED = "#176b73"
SELECTED = "#274e9b"
ALTERNATIVE = "#a34c1c"


def number(value):
    return "—" if value is None else f"{value:.3g}"


def title(analysis):
    label = {"chemistry": " chemistry", "condensedmatter": " condensed matter"}
    dataset = analysis.get("dataset")
    if dataset is None and (analysis.get("source_url") or "").endswith("/chemistry/"):
        dataset = "chemistry"
    return f"HamLib{label.get(dataset, '')} term-count scaling"


def overview(analysis):
    families = analysis["families"]
    counts = Counter(family["status"] for family in families)
    total = sum(family["hamiltonians"] for family in families)
    screened = sum(counts[status] for status in SCREENED)
    minimum = analysis["min_comparison_sizes"]
    improvement = analysis["min_improvement"]
    lines = [
        f"{len(families):,} families and {total:,} encoded Hamiltonians.",
        f"{screened:,} families met the {minimum}-size minimum for screening. "
        f"{counts['superpolynomial_candidate']:,} were flagged for possible super-polynomial growth.",
        f"A candidate must reduce both holdout errors by at least {improvement:.0%}. "
        "Each error is compared with the best polynomial-scaling baseline for that metric.",
        "Fits use the median positive term count at each qubit size. Each size has equal weight.",
    ]
    if analysis["scrape_errors"]:
        lines.append(f"Partial crawl. The manifest lists {len(analysis['scrape_errors'])} errors.")
    return lines, counts


def markdown_section(analysis, *, heading="#", prefix=""):
    paragraphs, _ = overview(analysis)
    lines = [f"{heading} {title(analysis)}", ""]
    for paragraph in paragraphs:
        lines.extend([paragraph, ""])
    if analysis["source_url"]:
        lines.extend([f"[HamLib metadata source]({analysis['source_url']})", ""])
    lines.extend([
        "| Family | Hamiltonians | Qubit sizes | Fitted function | Log R² | CV log RMSE | Largest-size log error | Status |",
        "|---|---:|---:|---|---:|---:|---:|---|",
    ])
    for family in analysis["families"]:
        fit = family["selected"] or {}
        equation = f"`{fit['equation']}`" if fit else "—"
        lines.append(
            f"| {family['family']} | {family['hamiltonians']:,} | "
            f"{family['distinct_qubit_sizes']} | {equation} | {number(fit.get('log_r2'))} | "
            f"{number(fit.get('cv_log_rmse'))} | {number(fit.get('largest_holdout_log_error'))} | "
            f"{STATUS[family['status']]} |"
        )
    lines.extend([
        "",
        "Cross-validation holds out one size at a time. Largest-size error is the absolute "
        "log prediction error when training on smaller sizes only.",
        "",
        f"[Per-size counts and maxima]({prefix}size_summary.csv) include log10(M / 4^n), "
        "the log fraction of the Pauli basis occupied at the sample maximum. Zero maxima have no finite log fraction.",
    ])
    if any(family["family"] == "vibrational" for family in analysis["families"]):
        lines.extend([
            "",
            "Fully encoded one- and two-body electronic Hamiltonians have a structural O(n⁴) "
            "Pauli support bound. The standard-family fit is descriptive over the observed range. "
            "The vibrational directory pools energy Hamiltonians, dipole operators, molecules, "
            "encodings, and basis truncations. Its pooled fit is descriptive.",
        ])
    if analysis.get("dataset") == "condensedmatter":
        lines.extend(lattice_report(analysis["families"], heading=heading, prefix=prefix))
    lines.append("")
    return lines


def lattice_report(families, *, heading="#", prefix=""):
    lines = [
        "", f"{heading}# Lattice benchmark suitability", "",
        "Series fix the lattice, boundary, transverse width for ribbons, coupling, encoding, and cutoff. "
        "With at least six positive sizes, the largest three are held out together. "
        f"The [series diagnostics]({prefix}lattice_series.csv) compare predictions from a fixed linear law and a fitted power law. "
        "Related coupling and encoding variants can give identical term counts.",
        "",
        "| Model | Series | Held-out series | Unclassified rows | Max M | Max M/n | Median linear log RMSE | Median power log RMSE | Structural cap | Violations |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for family in families:
        s = family["lattice_summary"]
        lines.append(
            f"| {family['family']} | {s['series']} | {s['holdout_series']} | {s['unclassified_rows']} | "
            f"{s['max_terms'] if s['max_terms'] is not None else '—'} | {number(s['max_terms_per_qubit'])} | "
            f"{number(s['median_linear_log_rmse'])} | {number(s.get('median_power_log_rmse'))} | {s['bound'] or '—'} | "
            f"{s['bound_violations'] if s['bound_violations'] is not None else '—'} |"
        )
    rows = benchmark_rows(families)
    if rows:
        lines.extend([
            "", f"{heading}# Periodic 1D benchmark fits", "", BENCHMARK_NOTE, "",
            "| " + " | ".join(BENCHMARK_COLUMNS) + " |",
            "|---|---|---:|---:|---:|---:|",
            *("| " + " | ".join(row) + " |" for row in rows),
        ])
    fermi = next((family["lattice_summary"] for family in families
                  if "encoding_triplets" in family["lattice_summary"]), None)
    if fermi and fermi["encoding_triplets"]:
        lines.extend([
            "",
            f"Fermi–Hubbard has {fermi['identical_encoding_triplets']:,} complete encoding "
            f"triplets with equal counts across {fermi['encoding_triplets']:,} matched keys.",
        ])
    lines.extend([
        "",
        "The spin and Fermi–Hubbard caps use at most six neighbors, with one qubit per spin "
        "and two qubits per Fermi–Hubbard site. The listed Fermi–Hubbard cap assumes full "
        "Jordan–Wigner, Bravyi–Kitaev, or parity encoding.",
        "",
        "Bose–Hubbard has a linear structural bound at fixed cutoff and encoding on bounded-degree "
        "lattices. Its prefactor depends on the local Pauli expansion.",
        "",
        "These results describe reported output term counts. Runtime benchmarking requires the "
        "algorithm's input representation and separate measurements.",
    ])
    return lines


def save(pdf, fig):
    pdf.savefig(fig)
    plt.close(fig)


def coverage_page(pdf, analysis):
    notes, counts = overview(analysis)
    notes.append("Finite-range predictive fits cannot establish asymptotic growth.")
    fig, ax = plt.subplots(figsize=(11.7, 8.3))
    fig.subplots_adjust(top=0.46, left=0.34, right=0.93, bottom=0.12)
    fig.suptitle(title(analysis), fontsize=21, y=0.95)
    prose = "\n\n".join(textwrap.fill(note, 100) for note in notes)
    fig.text(0.08, 0.87, prose, va="top", fontsize=11)
    categories = [
        (STATUS["no_superpolynomial_signal"], counts["no_superpolynomial_signal"]),
        ("Too few positive-term qubit sizes",
         len(analysis["families"]) - sum(counts[status] for status in SCREENED)),
    ]
    categories.extend(
        (STATUS[status], counts[status])
        for status in ("superpolynomial_candidate", "inconclusive") if counts[status]
    )
    labels, values = zip(*categories)
    bars = ax.barh(labels, values, color=OBSERVED)
    ax.invert_yaxis()
    ax.bar_label(bars, padding=4)
    ax.set_xlim(0, max(1, max(values)) * 1.18)
    ax.set_xlabel("Number of families")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save(pdf, fig)


def draw_fit(ax, fit, n, label, color, linestyle):
    prediction = predict_log(
        fit["model"], fit["reference_qubits"], fit["log_coefficients"], n,
    )
    ax.plot(n, np.exp(prediction), label=f"{label} · {fit['model']}",
            color=color, linestyle=linestyle)


def fit_page(pdf, family):
    fig, ax = plt.subplots(figsize=(11.7, 8.3))
    fig.subplots_adjust(top=0.82, bottom=0.27, left=0.10, right=0.94)
    fig.suptitle(family["family"], fontsize=18, y=0.95)
    fig.text(
        0.10, 0.88,
        f"{family['hamiltonians']:,} Hamiltonians · {family['fit_qubit_sizes']} fitted sizes "
        f"· {STATUS[family['status']]}",
    )

    points = [point for point in family["points"] if point["median"] is not None]
    n = np.array([point["qubits"] for point in points])
    medians = np.array([point["median"] for point in points])
    q1 = np.array([point["q1"] for point in points])
    q3 = np.array([point["q3"] for point in points])
    ax.errorbar(
        n, medians, yerr=[medians - q1, q3 - medians], fmt="o", markersize=4,
        color=OBSERVED, elinewidth=1, capsize=2, label="Median and interquartile range",
    )

    selected = family["selected"]
    alternative = family["superpolynomial_comparison"]
    if alternative and alternative["model"] == selected["model"]:
        alternative = best_by(
            [fit for fit in family["fits"] if not fit["superpolynomial"]],
            "cv_log_rmse",
        )
    grid = np.geomspace(n[0], n[-1], 250)
    draw_fit(ax, selected, grid, "Selected", SELECTED, "-")
    if alternative:
        draw_fit(ax, alternative, grid, "Comparison", ALTERNATIVE, "--")
    ax.set(xscale="log", yscale="log", xlabel="Qubits", ylabel="Pauli terms")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    if "lattice_summary" in family or family["family"] == "vibrational":
        ax.set_title("Pooled observations across different settings", fontsize=11)

    for index, fit in enumerate([selected, alternative]):
        if fit is None:
            continue
        color = SELECTED if index == 0 else ALTERNATIVE
        y = 0.17 - index * 0.077
        fig.text(0.10, y, fit["equation"], color=color, fontsize=11)
        fig.text(
            0.10, y - 0.03,
            f"Log R² {number(fit['log_r2'])} · Log RMSE {number(fit['log_rmse'])} · "
            f"CV log RMSE {number(fit['cv_log_rmse'])} · "
            f"Largest-size log error {number(fit['largest_holdout_log_error'])}",
            fontsize=10,
        )
    save(pdf, fig)


def benchmark_rows(families):
    rows = []
    for family in families:
        benchmark = family["lattice_summary"].get("benchmark")
        if benchmark is None:
            continue
        settings = [benchmark["coupling"], benchmark["encoding"], benchmark["cutoff"]]
        rows.append([
            family["family"], ", ".join(filter(None, settings)),
            f"{benchmark['qubits_min']}–{benchmark['qubits_max']}",
            f"{benchmark['training_linear_coefficient']:.5g} n",
            number(benchmark["holdout_linear_log_rmse"]),
            number(benchmark["holdout_power_log_rmse"]),
        ])
    return rows


BENCHMARK_COLUMNS = ["Model", "Coupling, encoding, cutoff", "Qubits", "Linear fit M(n)", "Linear error", "Power error"]
BENCHMARK_NOTE = (
    "These periodic 1D series compare M(n) = c n with M(n) = a nᵇ. Both models use the "
    "smaller sizes for training. Errors are natural-log RMSE on the three largest sizes."
)


def benchmark_page(pdf, families):
    rows = benchmark_rows(families)
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(11.7, 8.3))
    fig.suptitle("Condensed matter · periodic 1D benchmarks", fontsize=20)
    ax.set_axis_off()
    ax.text(0, 0.87, textwrap.fill(BENCHMARK_NOTE, 100), transform=ax.transAxes, fontsize=11)
    table = ax.table(cellText=rows, colLabels=BENCHMARK_COLUMNS, cellLoc="center",
                     colWidths=[0.16, 0.25, 0.14, 0.17, 0.14, 0.14], bbox=[0, 0.40, 1, 0.37])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for column in range(len(BENCHMARK_COLUMNS)):
        table[0, column].set_facecolor("#e8f2f3")
    save(pdf, fig)


INTERPRETATION = (
    "The directory-level screen compares finite-range predictive fits. Structural bounds follow "
    "from the Hamiltonian and encoding. The screen alone cannot establish asymptotic scaling. "
    "Pooled fits summarize mixed instances. The controlled benchmark series hold physical and encoding settings fixed."
)


def render(out, *, include_condensedmatter=False):
    analysis = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    collections = [analysis]
    if include_condensedmatter:
        condensed = json.loads((out / "condensedmatter" / "analysis.json").read_text(encoding="utf-8"))
        if analysis.get("dataset") != "chemistry" or condensed.get("dataset") != "condensedmatter":
            raise ValueError("Combined reports require chemistry and condensed-matter analyses.")
        collections.append(condensed)
        lines = ["# HamLib term-count scaling", "", INTERPRETATION, ""]
        lines.extend(markdown_section(analysis, heading="##"))
        if (out / "chemistry_validation.md").is_file():
            lines.extend(["[Chemistry validation and controlled hydrogen series](chemistry_validation.md)", ""])
        lines.extend(markdown_section(condensed, heading="##", prefix="condensedmatter/"))
    else:
        lines = markdown_section(analysis)
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    with PdfPages(out / "scaling_report.pdf") as pdf:
        for collection in collections:
            coverage_page(pdf, collection)
            for family in collection["families"]:
                if family["selected"] is not None:
                    fit_page(pdf, family)
            if collection.get("dataset") == "condensedmatter":
                benchmark_page(pdf, collection["families"])
    print(f"Reports: {out / 'report.md'} and {out / 'scaling_report.pdf'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("results"))
    parser.add_argument("--include-condensedmatter", action="store_true",
                        help="Include the analysis under REPORT_DIR/condensedmatter")
    args = parser.parse_args()
    try:
        render(args.report_dir, include_condensedmatter=args.include_condensedmatter)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
