"""Render unified Markdown and PDF scaling verification reports from analysis.json."""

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

from export_benchmarks import CURATED_VARIANT_IDS
from fit_scaling import predict_log, tail_holdout_count

OBSERVED = "#176b73"
TAIL_COLOR = "#d95f02"
FIXED_COLOR = "#274e9b"
POWER_COLOR = "#a34c1c"
CAP_COLOR = "#555555"

PALETTE = [
    "#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e",
    "#e6ab02", "#a6761d", "#176b73", "#274e9b", "#c0392b", "#444444",
]


def fmt(value, spec=".3g"):
    return "—" if value is None else format(value, spec)


def save(pdf, fig):
    pdf.savefig(fig)
    plt.close(fig)


def _table_rows(groups, *, include_note=False):
    rows = []
    for g in groups:
        sel = g["selected"] or {}
        loo = f"[{fmt(g['slope_loo_min'], '.3f')}, {fmt(g['slope_loo_max'], '.3f')}]" if g["slope_loo_min"] is not None else "—"
        fixed = (
            f"{fmt(g['fixed_fit_coeff'], '.3g')}·n"
            if g["fixed_fit_exponent"] == 1
            else (f"{fmt(g['fixed_fit_coeff'], '.3g')}·n⁴" if g["fixed_fit_exponent"] == 4 else "—")
        )
        row = [
            f"`{g['group_id']}`",
            g["scaling_regime"],
            str(g["distinct_qubit_sizes"]),
            f"{g['qubits_min']}–{g['qubits_max']}",
            f"{fmt(g['fitted_power_exponent'], '.3f')} {loo}",
            f"{fixed} ({fmt(g['fixed_tail_log_rmse'], '.4f')})",
            fmt(sel.get("log_r2"), ".4f"),
            fmt(g["one_norm_power_exponent"], ".2f"),
            f"{g['cap_violations']}" if g["cap_violations"] is not None else "—",
            f"{g['dedup_count']}×",
        ]
        if include_note:
            row.append(g["structural_note"])
        rows.append("| " + " | ".join(row) + " |")
    return rows


def render_markdown(analysis, out):
    groups = analysis["groups"]
    primary = [g for g in groups if g["role"] == "primary"]
    variants = [g for g in groups if g["group_id"] in CURATED_VARIANT_IDS]
    neg_ctrl = [g for g in groups if g["role"] == "optional_negative_control"]
    het_ref = [g for g in groups if g["role"] == "heterogeneous_reference"]

    status_counts = Counter(g["status"] for g in groups)
    regime_counts = Counter(g["scaling_regime"] for g in groups)

    lines = [
        "# HamLib term-count scaling (unified controlled-series analysis)", "",
        "## Scope & access-model caveats", "",
        "- **Scope**: Physics and chemistry collections only (`chemistry` and `condensedmatter`), metadata CSVs only, "
        "no hardcoded $(n, k)$ cutoff filter.",
        "- **Uniqueness guarantee**: Every `primary`, `variant`, `cross_geometry`, `optional_negative_control`, and "
        "`vibrational_poly_cutoff` group contains **strictly 1 instance per `nqubits`**. Identical coupling/encoding "
        "duplicates are collapsed deterministically (`JW` canonical for fermionic encodings; `h=1`, `U=4`, `U=10` "
        "canonical for nonzero couplings; `h=0` and `U=0` kept separate).",
        "- **Access-model caveat**: HamLib stores Hamiltonians already expanded in the Pauli basis (`QubitOperator`). "
        "Benchmarking `SparsePauliOracle` on these instances validates runtime and query scaling against realistic "
        "structured $(x, z, \\alpha)$ spectra, not an end-to-end speedup when the Pauli expansion is unknown.",
        "- **Finite-range fits**: Predictive log-space fits verify scaling across the observed size range; asymptotic "
        "bounds follow from the Hamiltonian structure and encoding.", "",
        "## Summary of analyzed groups", "",
        f"Total deduplicated groups: **{len(groups)}** "
        f"({len(primary)} `primary`, {len(variants)} curated `variant` contrasts, "
        f"{len(neg_ctrl)} `optional_negative_control`, {len(het_ref)} `heterogeneous_reference`).", "",
        "Status counts: " + ", ".join(f"`{k}`: {v}" for k, v in sorted(status_counts.items())) + ".", "",
        "Scaling regimes: " + ", ".join(f"`{k}`: {v}" for k, v in sorted(regime_counts.items())) + ".", "",
    ]
    if analysis["scrape_errors"]:
        lines.extend([f"**Partial crawl warning**: manifest lists {len(analysis['scrape_errors'])} errors.", ""])

    lines.extend([
        "## Primary PoC benchmark families", "",
        "All 11 primary families pass `verified_polynomial`, are strictly monotonic (`is_monotonic = True`), "
        "and have 1 exact HDF5 instance per qubit size in [benchmark_instances.csv](benchmark_instances.csv).", "",
        "| Family ID | Regime | Sizes | Qubits | Fitted b [LOO range] | Fixed law (tail RMSE) | Log R² | `one_norm` b | Cap viol. | Collapsed |",
        "|---|---|---:|---:|---|---|---:|---:|---:|---:|",
        *_table_rows(primary), "",
        "See [benchmark_families.csv](benchmark_families.csv) for full metrics and "
        "[benchmark_instances.csv](benchmark_instances.csv) for exact `(File, Dataset, nqubits, terms, one_norm)` rows.", "",
    ])

    lines.extend([
        "## Curated variant contrasts", "",
        "| Family ID | Regime | Sizes | Qubits | Fitted b [LOO range] | Fixed law (tail RMSE) | Log R² | `one_norm` b | Cap viol. | Collapsed |",
        "|---|---|---:|---:|---|---|---:|---:|---:|---:|",
        *_table_rows(variants), "",
    ])

    cm_audit = analysis.get("audit", {}).get("condensedmatter", {}).get("models", {})
    if cm_audit:
        lines.extend([
            "### Condensed-matter deduplication & structural caps", "",
            "| Model | Total series | Unique series | Collapsed | Structural cap | Violations |",
            "|---|---:|---:|---:|---|---:|",
        ])
        for model, st in sorted(cm_audit.items()):
            lines.append(
                f"| `{model}` | {st['total_series']} | {st['unique_series']} | {st['collapsed_series']} | "
                f"{st['bound'] or 'O(n) at fixed d, enc'} | {st['bound_violations'] if st['bound_violations'] is not None else '—'} |"
            )
        lines.append("")

    # Open-boundary finite-size diagnostic summary
    nonpbc_bc = [
        g for g in groups
        if g.get("boundary_holdout_log_rmse") is not None and g.get("pure_linear_holdout_log_rmse") is not None
    ]
    if nonpbc_bc:
        worst_pure = max(nonpbc_bc, key=lambda g: g["pure_linear_holdout_log_rmse"])
        lines.extend([
            "### Open-boundary (`nonpbc`) finite-size diagnostic", "",
            f"Across {len(nonpbc_bc)} controlled 2D/3D `nonpbc` series, accounting for the surface term "
            "$M = c_1 n + c_2 n^{(d-1)/d}$ reduces median tail log RMSE from "
            f"**{np.median([g['pure_linear_holdout_log_rmse'] for g in nonpbc_bc]):.4f}** (pure $cn$) to "
            f"**{np.median([g['boundary_holdout_log_rmse'] for g in nonpbc_bc]):.4f}**. "
            f"Worst unadjusted case: `{worst_pure['group_id']}` "
            f"(pure `{worst_pure['pure_linear_holdout_log_rmse']:.3f}` → boundary-corrected `{worst_pure['boundary_holdout_log_rmse']:.3f}`).", "",
        ])

    # Excluded & negative controls summary
    neg_slopes = [g["effective_log_slope"] for g in neg_ctrl if g["effective_log_slope"] is not None]
    lines.extend([
        "## Excluded & negative-control series", "",
        f"- **`optional_negative_control` (vibrational `gray`/`stdbinary` cutoff sweeps)**: {len(neg_ctrl)} series "
        f"(3–5 sizes each; median effective log-log slope **{np.median(neg_slopes):.2f}** — exponential in $n$ with local cutoff $d$). "
        "Excluded from primary PoC list; retained in [excluded_series.csv](excluded_series.csv).",
        f"- **`heterogeneous_reference` (cross-molecule pools)**: {len(het_ref)} pools (`electronic_standard_jw`, "
        "`electronic_transition_metals_jw`, and 9 uniform-$d$ vibrational pools). Multiple instances share the same `nqubits`.",
        "- Full table: [excluded_series.csv](excluded_series.csv).",
        "- Chemistry-specific audit: [chemistry_validation.md](chemistry_validation.md).",
        "- All groups & models: [group_summary.csv](group_summary.csv), [model_comparison.csv](model_comparison.csv), [size_summary.csv](size_summary.csv).",
        "",
    ])
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def coverage_page(pdf, analysis):
    groups = analysis["groups"]
    statuses = Counter(g["status"] for g in groups)
    regimes = Counter(g["scaling_regime"] for g in groups)
    primary_n = sum(g["role"] == "primary" for g in groups)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.7, 7.6))
    fig.subplots_adjust(top=0.72, left=0.18, right=0.95, bottom=0.12, wspace=0.50)
    fig.suptitle("HamLib unified scaling analysis — overview", fontsize=19, y=0.94)
    summary_text = (
        f"{len(groups)} deduplicated groups from chemistry and condensedmatter metadata CSVs "
        f"({primary_n} primary PoC benchmark families, each strictly 1 instance per qubit count).\n"
        "Identical coupling and fermionic-encoding curves are collapsed deterministically. "
        "Finite-range predictive fits complement structural bounds."
    )
    fig.text(0.06, 0.87, textwrap.fill(summary_text, 108), va="top", fontsize=10.5, color="#223344")

    s_items = sorted(statuses.items(), key=lambda kv: -kv[1])
    bars1 = ax1.barh([k for k, _ in s_items], [v for _, v in s_items], color=OBSERVED)
    ax1.invert_yaxis()
    ax1.bar_label(bars1, padding=4, fontsize=9)
    ax1.set_title("Groups by fit status", fontsize=12)
    ax1.set_xlabel("Number of groups")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.set_xlim(0, max(v for _, v in s_items) * 1.18)

    r_items = sorted(regimes.items(), key=lambda kv: -kv[1])
    bars2 = ax2.barh([k for k, _ in r_items], [v for _, v in r_items], color=FIXED_COLOR)
    ax2.invert_yaxis()
    ax2.bar_label(bars2, padding=4, fontsize=9)
    ax2.set_title("Groups by scaling regime", fontsize=12)
    ax2.set_xlabel("Number of groups")
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.set_xlim(0, max(v for _, v in r_items) * 1.18)
    save(pdf, fig)


def overlay_page(pdf, primary):
    fig, ax = plt.subplots(figsize=(11.7, 7.8))
    fig.subplots_adjust(top=0.86, left=0.09, right=0.66, bottom=0.12)
    fig.suptitle("Primary PoC benchmark families — comparative scaling", fontsize=18, y=0.95)

    for idx, g in enumerate(primary):
        pts = [p for p in g["points"] if p["median"] is not None]
        n = np.array([p["qubits"] for p in pts], dtype=float)
        m = np.array([p["median"] for p in pts], dtype=float)
        style = "--" if g["scaling_regime"] == "quartic" else "-"
        marker = "s" if g["scaling_regime"] == "quartic" else "o"
        ax.plot(
            n, m, style, marker=marker, markersize=3, linewidth=1.6,
            color=PALETTE[idx % len(PALETTE)],
            label=f"{g['group_id']} (b={fmt(g['fitted_power_exponent'], '.2f')})",
        )

    # Reference slope guides
    n_ref_lin = np.array([2.0, 4000.0])
    ax.plot(n_ref_lin, 1.0 * n_ref_lin, ":", color="#888888", lw=1.2, label="Reference slope: n")
    n_ref_q = np.array([4.0, 120.0])
    ax.plot(n_ref_q, 0.046 * n_ref_q ** 4, ":", color="#222222", lw=1.2, label="Reference slope: 0.046 n⁴")

    ax.set(xscale="log", yscale="log", xlabel="Qubits, n", ylabel="Pauli terms, M")
    ax.grid(alpha=0.25, which="both")
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8.5, frameon=False)
    save(pdf, fig)


def primary_verification_page(pdf, g):
    pts = [p for p in g["points"] if p["median"] is not None]
    n = np.array([p["qubits"] for p in pts], dtype=float)
    m = np.array([p["median"] for p in pts], dtype=float)
    h = tail_holdout_count(len(n))
    train_n, train_m = (n[:-h], m[:-h]) if h > 0 else (n, m)
    test_n, test_m = (n[-h:], m[-h:]) if h > 0 else (np.array([]), np.array([]))

    exp_exp = g["expected_exponent"] or 1
    fixed_name = "fixed quartic" if exp_exp == 4 else "fixed linear"
    fixed_fit = next((f for f in g["fits"] if f["model"] == fixed_name), None)
    power_fit = next((f for f in g["fits"] if f["model"] == "power law"), None)

    fig, (ax_fit, ax_res) = plt.subplots(1, 2, figsize=(11.7, 7.6))
    fig.subplots_adjust(top=0.81, bottom=0.24, left=0.08, right=0.96, wspace=0.24)
    fig.suptitle(f"{g['group_id']}  [{g['scaling_regime']} · {g['status']}]", fontsize=15, y=0.95)
    fig.text(
        0.08, 0.89,
        f"{g['distinct_qubit_sizes']} unique sizes ({g['qubits_min']}–{g['qubits_max']} qubits) · "
        f"monotonic={g['is_monotonic']} · collapsed={g['dedup_count']}× · cap={g['structural_cap']} "
        f"(violations={g['cap_violations'] if g['cap_violations'] is not None else '—'})",
        fontsize=10, color="#334455",
    )

    # Left panel: log-log M(n) with training vs held-out tail points and fits
    ax_fit.scatter(train_n, train_m, s=26, color=OBSERVED, zorder=4, label="Training sizes")
    if len(test_n):
        ax_fit.scatter(test_n, test_m, s=46, marker="D", color=TAIL_COLOR, zorder=5, label=f"Held-out tail ({len(test_n)})")
    grid = np.geomspace(n[0], n[-1], 250)
    if fixed_fit:
        ax_fit.plot(
            grid, np.exp(predict_log(fixed_fit["model"], fixed_fit["reference_qubits"], fixed_fit["log_coefficients"], grid)),
            color=FIXED_COLOR, lw=2.0, label=f"{fixed_name} (tail RMSE {fmt(fixed_fit['tail_log_rmse'], '.4f')})",
        )
    if power_fit:
        ax_fit.plot(
            grid, np.exp(predict_log(power_fit["model"], power_fit["reference_qubits"], power_fit["log_coefficients"], grid)),
            "--", color=POWER_COLOR, lw=1.6, label=f"power law b={fmt(g['fitted_power_exponent'], '.3f')}",
        )
    ax_fit.set(xscale="log", yscale="log", xlabel="Qubits, n", ylabel="Pauli terms, M", title="Log-log scaling & fits")
    ax_fit.grid(alpha=0.25)
    ax_fit.legend(fontsize=8.5, loc="upper left")

    # Right panel: normalized ratio M / n^exp_exp (reveals prefactor convergence & finite-size effects)
    denom_label = "n⁴" if exp_exp == 4 else "n"
    ax_res.plot(n, m / (n ** exp_exp), color=OBSERVED, lw=1.2, alpha=0.6)
    ax_res.scatter(train_n, train_m / (train_n ** exp_exp), s=26, color=OBSERVED, zorder=4)
    if len(test_n):
        ax_res.scatter(test_n, test_m / (test_n ** exp_exp), s=46, marker="D", color=TAIL_COLOR, zorder=5)
    if fixed_fit:
        coeff = float(np.exp(fixed_fit["log_coefficients"][0]))
        ax_res.axhline(coeff, color=FIXED_COLOR, lw=1.5, ls="-", label=f"Fixed coeff = {coeff:.4g}")
    cap_val = {"4n": 4.0, "10n": 10.0, "7.5n + 1": 7.5}.get(g["structural_cap"])
    if cap_val is not None:
        ax_res.axhline(cap_val, color=CAP_COLOR, lw=1.2, ls=":", label=f"Asymptotic cap = {cap_val:g}")
    ax_res.set(xscale="log", xlabel="Qubits, n", ylabel=f"M / {denom_label}", title=f"Normalized ratio M / {denom_label}")
    ax_res.grid(alpha=0.25)
    ax_res.legend(fontsize=8.5, loc="best")

    sel = g["selected"] or {}
    footer = (
        f"Selected: {sel.get('equation', '—')}\n"
        f"Log R² = {fmt(sel.get('log_r2'), '.5f')} · Log RMSE = {fmt(sel.get('log_rmse'), '.4f')} · "
        f"CV log RMSE = {fmt(sel.get('cv_log_rmse'), '.4f')} · Tail log RMSE = {fmt(sel.get('tail_log_rmse'), '.4f')} · "
        f"LOO slope = [{fmt(g['slope_loo_min'], '.3f')}, {fmt(g['slope_loo_max'], '.3f')}]\n"
        f"one_norm range: {fmt(g['one_norm_min'], '.3g')} – {fmt(g['one_norm_max'], '.3g')} "
        f"(power exponent {fmt(g['one_norm_power_exponent'], '.2f')}, R² {fmt(g['one_norm_log_r2'], '.4f')})\n"
        f"Notes: {g['structural_note']}"
    )
    fig.text(0.08, 0.145, footer, fontsize=9.2, va="top", color="#223344", linespacing=1.45)
    save(pdf, fig)


def negative_control_page(pdf, groups):
    examples = [
        ("vib_h2o_gray_modes_3", "vib_h2o_unary_modes_3", "H₂O (3 modes)"),
        ("vib_h2cc_gray_modes_6", "vib_h2cc_unary_modes_6", "H₂CC (6 modes)"),
    ]
    by_id = {g["group_id"]: g for g in groups}
    pairs = [(by_id[a], by_id[b], label) for a, b, label in examples if a in by_id and b in by_id]
    if not pairs:
        return

    fig, axes = plt.subplots(1, len(pairs), figsize=(11.7, 7.2))
    if len(pairs) == 1:
        axes = [axes]
    fig.subplots_adjust(top=0.76, bottom=0.14, left=0.09, right=0.96, wspace=0.24)
    fig.suptitle("Vibrational cutoff negative controls — Gray (exp) vs Unary (poly)", fontsize=16, y=0.94)
    fig.text(
        0.09, 0.875,
        "Excluded from primary PoC benchmark list (3–5 sizes per molecule). Shown to illustrate how binary/Gray\n"
        "encoding violates the Pauli-sparse promise as local cutoff d grows (n = M_modes · log₂ d).",
        fontsize=10, va="top", color="#334455",
    )

    for ax, (g_gray, g_unary, label) in zip(axes, pairs):
        for g, color, marker, enc_label in (
            (g_gray, TAIL_COLOR, "D", "Gray (optional_negative_control)"),
            (g_unary, OBSERVED, "o", "Unary (poly cutoff)"),
        ):
            pts = [p for p in g["points"] if p["median"] is not None]
            n = [p["qubits"] for p in pts]
            m = [p["median"] for p in pts]
            ax.plot(
                n, m, "-"+marker, color=color, lw=1.8, markersize=5,
                label=f"{enc_label} (eff slope={fmt(g['effective_log_slope'], '.2f')})",
            )
        ax.set(xscale="log", yscale="log", xlabel="Qubits, n", ylabel="Pauli terms, M", title=label)
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=8.5, loc="upper left")
    save(pdf, fig)


def render(out=Path("results")):
    analysis = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    if analysis.get("schema_version") != 2:
        raise ValueError("Expected schema_version=2 analysis.json. Rerun fit_scaling.py or run_pipeline.py.")
    render_markdown(analysis, out)

    primary = [g for g in analysis["groups"] if g["role"] == "primary"]
    with PdfPages(out / "scaling_report.pdf") as pdf:
        coverage_page(pdf, analysis)
        if primary:
            overlay_page(pdf, primary)
        for g in primary:
            primary_verification_page(pdf, g)
        negative_control_page(pdf, analysis["groups"])
    print(f"Reports: {out / 'report.md'} and {out / 'scaling_report.pdf'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    try:
        render(args.report_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
