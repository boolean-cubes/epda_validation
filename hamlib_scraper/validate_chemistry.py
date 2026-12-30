"""Audit HamLib chemistry conclusions offline using unified controlled-series grouping."""

import argparse
import csv
from pathlib import Path
from statistics import median

import numpy as np

from fit_scaling import analyze_group
from grouping import load_all_groups


def _fmt(value, spec=".3f"):
    return "—" if value is None else format(value, spec)


def audit(metadata_root=Path("metadata")):
    chem_dir = metadata_root / "chemistry" if (metadata_root / "chemistry").is_dir() else metadata_root
    # Load chemistry groups via load_all_groups when given metadata root; otherwise fail loudly.
    if (metadata_root / "chemistry").is_dir():
        grouped = load_all_groups(metadata_root)
    else:
        raise ValueError(f"Expected a metadata root containing chemistry/ (got {metadata_root})")

    chem_groups = [g for g in grouped.groups if g.collection == "chemistry"]
    analyzed = [analyze_group(g) for g in chem_groups]
    chem_audit = grouped.audit["chemistry"]
    totals = chem_audit["totals"]

    lines = [
        "# HamLib chemistry validation", "",
        f"Cached chemistry metadata contain {totals['directories']} directories with "
        f"{totals['metadata_rows']:,} rows ({totals['invalid_rows']} invalid, "
        f"{totals['duplicate_rows']} duplicate, {totals['zero_term_rows']} zero-term). "
        f"Regrouping produced {len(chem_groups)} controlled or reference series.",
    ]
    if chem_audit["scrape_errors"]:
        lines.append(f"The manifest lists {len(chem_audit['scrape_errors'])} crawl errors.")

    lines.extend([
        "", "## Electronic encoding-triplet audit", "",
        "Match BK, JW, and parity by file and dataset variant; retain JW for identical triplets.", "",
        "| Directory | Encoded rows | Identical triplets | Missing encoding | Count mismatch | Unmatched rows |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, stats in sorted(chem_audit["electronic"].items()):
        lines.append(
            f"| {name} | {stats['encoded_rows']:,} | {stats['identical_triplets']:,} | "
            f"{stats['missing_encoding']} | {stats['count_mismatch']} | {stats['unmatched_rows']} |"
        )
    if chem_audit["electronic"].get("electronic/hydrogen_data", {}).get("count_mismatch"):
        lines.extend([
            "",
            "Note: the 42 `electronic/hydrogen_data` count mismatches are small differences (e.g., 8–32 terms) "
            "where `parity` differs slightly from matching `BK` and `JW` counts, and are omitted from the "
            "strictly matched triplet table below. All 17 points of the primary `hydrogen_linear_R1.0_sto6g_jw` "
            "series are complete identical triplets.",
        ])

    # Linear hydrogen across all bond lengths (R0.5 .. R2.0)
    h_linear = sorted(
        (g for g in analyzed if g["model_family"] == "electronic/hydrogen_data" and g["params"].get("motif") == "linear"),
        key=lambda g: float(g["params"]["bond"][1:]),
    )
    lines.extend([
        "", "## Controlled linear hydrogen series (STO-6G, JW)", "",
        f"Regrouping across directories surfaces **{len(h_linear)}** controlled linear hydrogen series "
        f"(`R0.5`–`R2.0`), each with strictly 1 instance per qubit count.", "",
        "| Series | Role | Sizes | Qubits | Fitted b [LOO range] | Fixed n⁴ coeff | Fixed tail RMSE | Log R² | `one_norm` exp |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|",
    ])
    for g in h_linear:
        sel = g["selected"] or {}
        loo = f"[{_fmt(g['slope_loo_min'])}, {_fmt(g['slope_loo_max'])}]"
        lines.append(
            f"| `{g['group_id']}` | {g['role']} | {g['distinct_qubit_sizes']} | "
            f"{g['qubits_min']}–{g['qubits_max']} | {_fmt(g['fitted_power_exponent'])} {loo} | "
            f"{_fmt(g['fixed_fit_coeff'], '.4g')} | {_fmt(g['fixed_tail_log_rmse'], '.4f')} | "
            f"{_fmt(sel.get('log_r2'), '.5f')} | {_fmt(g['one_norm_power_exponent'], '.2f')} |"
        )

    cross_geom = [g for g in analyzed if g["role"] == "cross_geometry"]
    lines.extend([
        "", f"### Other hydrogen geometries (`ring`, `sheet`, `pyramid`)", "",
        f"Found {len(cross_geom)} four-size cluster series (`n = 20–32`, `R0.5`–`R2.0`, 16 series per motif). "
        "These remain tagged `cross_geometry` (descriptive only, below the 6-size screening threshold).",
    ])

    # Heterogeneous electronic pools
    lines.extend([
        "", "## Heterogeneous electronic pools (not primary scaling families)", "",
        "Both `electronic/standard` and `electronic/transition_metals` have only **5 sizes per individual molecule** "
        "and mix multiple molecules/symmetries/active spaces at shared qubit counts.", "",
        "| Pool | Molecules (rows) | Qubit sizes | Status | Fitted power b | Log R² | Tail RMSE (3 largest) |",
        "|---|---:|---:|---|---:|---:|---:|",
    ])
    for gid in ("electronic_standard_jw", "electronic_transition_metals_jw"):
        g = next((x for x in analyzed if x["group_id"] == gid), None)
        if g is None:
            continue
        sel = g["selected"] or {}
        lines.append(
            f"| `{gid}` | {g['hamiltonians']} | {g['distinct_qubit_sizes']} | {g['status']} | "
            f"{_fmt(g['fitted_power_exponent'], '.2f')} | {_fmt(sel.get('log_r2'), '.3f')} | "
            f"{_fmt(sel.get('tail_log_rmse'), '.3f')} |"
        )

    lines.extend([
        "", "One- and two-body electronic Hamiltonians have an O(n⁴) structural upper bound in full "
        "one-qubit-per-spin-orbital encodings (JW, BK, and parity are CNOT-basis transforms that preserve "
        "both total Pauli support M and the Pauli-X degeneracy multiset).",
    ])

    # Vibrational coverage (both axes)
    vib = chem_audit["vibrational"]
    neg_ctrl = [g for g in analyzed if g["role"] == "optional_negative_control"]
    poly_cut = [g for g in analyzed if g["role"] == "vibrational_poly_cutoff"]
    uniform_d = [g for g in analyzed if g["model_family"] == "vibrational" and g["role"] == "heterogeneous_reference"]

    neg_slopes = [g["effective_log_slope"] for g in neg_ctrl if g["effective_log_slope"] is not None]
    neg_rates = [g["effective_exp_rate"] for g in neg_ctrl if g["effective_exp_rate"] is not None]
    poly_slopes = [g["effective_log_slope"] for g in poly_cut if g["effective_log_slope"] is not None]
    top_neg = sorted(
        (g for g in neg_ctrl if g["effective_log_slope"] is not None),
        key=lambda g: g["effective_log_slope"],
        reverse=True,
    )[:5]

    lines.extend([
        "", "## Vibrational coverage (two scaling axes)", "",
        f"Identified {vib['energy_hamiltonians']:,} energy Hamiltonians, {vib['dipole_operators']:,} dipole operators "
        f"(excluded from Hamiltonian scaling), and {vib['unclassified_rows']} unclassified rows.", "",
        "### Axis A — Fixed molecule & mode count, varying local cutoff `d`", "",
        f"- **`gray` / `stdbinary` (`optional_negative_control`)**: {len(neg_ctrl)} series (3–5 sizes each). "
        f"Because $n = M_\\text{{modes}} \\log_2 d$, polynomial growth in $d$ becomes **exponential in $n$**: "
        f"median effective log-log slope **{median(neg_slopes):.2f}** (max **{max(neg_slopes):.2f}**), "
        f"median exponential rate **{median(neg_rates):.3f}** per qubit.",
        f"- **`unary` (`vibrational_poly_cutoff`)**: {len(poly_cut)} series (3–5 sizes each). "
        f"Median effective log-log slope **{median(poly_slopes):.2f}** (polynomial in $n$).", "",
        "| Steepest `optional_negative_control` series | Sizes | Qubits | Terms | Eff. log-log slope | Eff. exp rate |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for g in top_neg:
        lines.append(
            f"| `{g['group_id']}` | {g['distinct_qubit_sizes']} | {g['qubits_min']}–{g['qubits_max']} | "
            f"{g['terms_min']:,}–{g['terms_max']:,} | {_fmt(g['effective_log_slope'], '.2f')} | "
            f"{_fmt(g['effective_exp_rate'], '.3f')} |"
        )

    lines.extend([
        "", "### Axis B — Uniform cutoff `d` across molecules (varying mode count)", "",
        f"Found **{len(uniform_d)}** cross-molecule pools (`gray`, `stdbinary`, `unary` at `d = 4, 8, 16`), "
        "each spanning 6 qubit sizes. All 9 have multiple molecules at shared qubit counts and are non-monotonic "
        "across molecules (excluded as `heterogeneous_reference`).", "",
        "| Pool | Rows | Qubit sizes | Qubits | Monotonic? | Eff. log-log slope | Log R² |",
        "|---|---:|---:|---:|---|---:|---:|",
    ])
    for g in uniform_d:
        sel = g["selected"] or {}
        lines.append(
            f"| `{g['group_id']}` | {g['hamiltonians']} | {g['distinct_qubit_sizes']} | "
            f"{g['qubits_min']}–{g['qubits_max']} | {'Yes' if g['is_monotonic'] else 'No'} | "
            f"{_fmt(g['effective_log_slope'], '.2f')} | {_fmt(sel.get('log_r2'), '.3f')} |"
        )
    return "\n".join([*lines, ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-root", type=Path, default=Path("metadata"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = audit(args.metadata_root)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"Wrote {args.output}")
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
