"""Audit HamLib chemistry conclusions offline using the cached metadata."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
from statistics import median

import numpy as np

from fit_scaling import (
    MODELS, MODEL_BY_NAME, fit_model, input_files, predict_log, read_instances, rmse,
    summarize_sizes,
)
from scrape_metadata import METADATA_ROOT

ENCODED = re.compile(r"/ham_(BK|JW|parity)(.*)")
ENERGY = re.compile(r"/enc_(gray|stdbinary|unary)_dvalues_(d-level-\d+|\d+(?:-\d+)*)")
LINEAR_HYDROGEN = re.compile(r"ES_H\d+_linear_R1\.0_sto-6g(?:_ham)?\.hdf5")


def matched_encodings(records):
    groups = defaultdict(dict)
    unmatched = 0
    for record in records:
        match = ENCODED.fullmatch(record.dataset)
        if not record.file or not match:
            unmatched += 1
            continue
        encoding, variant = match.groups()
        groups[record.file, variant][encoding] = record
    matched = []
    incomplete = inconsistent = 0
    for encodings in groups.values():
        if encodings.keys() != {"BK", "JW", "parity"}:
            incomplete += 1
        elif len({(r.qubits, r.terms) for r in encodings.values()}) != 1:
            inconsistent += 1
        else:
            matched.append(encodings["JW"])
    return matched, incomplete, inconsistent, unmatched


def log_medians(records):
    points = [point for point in summarize_sizes(records) if point["median"] is not None]
    return np.array([point["qubits"] for point in points]), np.log([point["median"] for point in points])


def tail_predictions(records):
    n, y = log_medians(records)
    if len(n) < 7:
        return []
    x_train, y_train = n[:-3], y[:-3]
    x_test, y_test = n[-3:], y[-3:]
    intercept = np.mean(y_train - 4 * np.log(x_train))
    predictions = [("fixed quartic", intercept + 4 * np.log(x_test))]
    for model in MODELS:
        fitted = fit_model(model, x_train, y_train)
        if fitted is not None:
            predictions.append((model.name, predict_log(model.name, *fitted, x_test)))
    return [
        f"| {name} | {rmse(y_test - y_hat):.3f} | {np.exp(y_hat[-1] - y_test[-1]):.3g} |"
        for name, y_hat in predictions
    ]


def electronic_series(label, records, sensitivity_model=None):
    n, _ = log_medians(records)
    if not len(n):
        return []
    lines = [
        "", f"### {label}", "",
        f"{len(records):,} matched representations across {len(n)} positive sizes "
        f"({n[0]}–{n[-1]} qubits).",
    ]
    maximum = max(records, key=lambda r: r.terms / r.qubits**4)
    largest = max((record for record in records if record.qubits == n[-1]), key=lambda r: r.terms)
    log_fraction = np.log10(largest.terms) - largest.qubits * np.log10(4)
    lines.extend([
        "",
        f"The maximum observed M/n⁴ was {maximum.terms / maximum.qubits**4:.4g} at "
        f"{maximum.qubits} qubits. At {largest.qubits} qubits the maximum M was {largest.terms:,}, "
        f"with M/n⁴ = {largest.terms / largest.qubits**4:.4g} "
        f"and log₁₀(M/4ⁿ) = {log_fraction:.2f}.",
    ])
    if sensitivity_model:
        model = MODEL_BY_NAME[sensitivity_model]
        slopes = []
        for molecule in sorted({record.file for record in records}):
            x, y = log_medians([record for record in records if record.file != molecule])
            if len(x) < 1 + len(model.basis):
                continue
            fit = fit_model(model, x, y)
            if fit is not None:
                slopes.append(fit[1][1])
        if slopes:
            lines.extend([
                "",
                f"Omitting one molecule at a time gave exponents {min(slopes):.3f}–{max(slopes):.3f} "
                f"over {len(slopes)} fitted subsets using the {sensitivity_model}. "
                "This measures sensitivity to sample composition.",
            ])
    predictions = tail_predictions(records)
    if predictions:
        lines.extend([
            "", f"Held-out qubit sizes were {', '.join(map(str, n[-3:]))}.", "",
            "| Model | Tail log RMSE | Predicted / observed median at largest n |",
            "|---|---:|---:|", *predictions,
        ])
    return lines


def audit(root):
    groups, manifest = input_files(root)
    required = {"electronic/standard", "electronic/transition_metals", "vibrational"}
    if missing := required - groups.keys():
        raise ValueError(f"Chemistry audit needs these metadata directories: {', '.join(sorted(missing))}")
    data = {family: read_instances(paths) for family, paths in groups.items()}
    totals = Counter()
    for counts, _ in data.values():
        totals.update(counts)
    size_counts = [len({r.qubits for r in records}) for _, records in data.values()]
    h6 = data.get("electronic/hydrogen_data/H6_linear", ({}, []))[1]
    lines = [
        "# HamLib chemistry validation", "",
        f"Cached metadata contain {len(data)} directories with {totals['hamiltonians']:,} encoded records. "
        f"{size_counts.count(1)} directories contain a single qubit size. "
        f"Excluded {totals['invalid_rows']} invalid and {totals['duplicate_rows']} duplicate rows. "
        f"Retained {totals['zero_term_rows']} zero-term records for coverage.",
    ]
    if manifest and manifest["errors"]:
        lines.append(f"The manifest lists {len(manifest['errors'])} crawl errors.")
    if h6 and len({r.qubits for r in h6}) == 1:
        lines.extend([
            "", f"H6 linear has {len(h6)} encoded records at {h6[0].qubits} qubits "
            f"with a median of {median(r.terms for r in h6):g} terms.",
        ])
    lines.extend([
        "", "## Electronic scaling", "",
        "Match BK, JW, and parity by file and dataset variant. For complete triplets with equal "
        "qubit and term counts, keep JW. The tail check trains on all smaller qubit sizes and "
        "holds out the three largest together. Fits minimize squared log error with equal weight "
        "per size. The fixed quartic fit estimates its prefactor from the training sizes. "
        "The tail is a retrospective extrapolation check on the available benchmark.",
        "",
        "| Family | Encoded rows | Identical triplets | Missing encoding | Count mismatch | Unmatched rows | Same median curve |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    matched_by_family = {}
    for family, (_, records) in data.items():
        if not family.startswith("electronic/"):
            continue
        matched, incomplete, inconsistent, unmatched = matched_encodings(records)
        matched_by_family[family] = matched
        if family in required:
            original, deduplicated = log_medians(records), log_medians(matched)
            equal = all(np.array_equal(x, y) for x, y in zip(original, deduplicated))
            lines.append(
                f"| {family} | {len(records)} | {len(matched)} | {incomplete} | {inconsistent} | "
                f"{unmatched} | {'Yes' if equal else 'No'} |"
            )
    for family, model in (
        ("electronic/standard", "power law with finite-size correction"),
        ("electronic/transition_metals", "power law"),
    ):
        lines.extend(electronic_series(family, matched_by_family[family], model))
    hydrogen = [
        record for family, records in matched_by_family.items() for record in records
        if family.startswith("electronic/hydrogen_data/") and LINEAR_HYDROGEN.fullmatch(record.file)
    ]
    lines.extend(electronic_series("Linear hydrogen series at R1.0, STO-6G", hydrogen))
    lines.extend([
        "", "The matched hydrogen series holds geometry type, spacing label, basis, and encoding fixed across chain lengths.",
        "",
        "The one- and two-body electronic Hamiltonians have an O(n⁴) structural upper bound in "
        "full one-qubit-per-spin-orbital encodings. O(n⁴) fermionic monomials each produce at most "
        "16 Pauli strings under Jordan–Wigner. Full Bravyi–Kitaev and parity preserve the support size "
        "under a Clifford change of basis. The unconstrained fitted exponent describes the sampled "
        "range. The sample maximum and normalized counts characterize observed benchmark cases.",
        "",
        "## Vibrational coverage", "",
    ])
    energy_groups = defaultdict(list)
    dipoles = unrecognized = 0
    for record in data["vibrational"][1]:
        match = ENERGY.fullmatch(record.dataset)
        if match and record.file:
            encoding, truncations = match.groups()
            scheme = "d-level" if truncations.startswith("d-level-") else len(truncations.split("-"))
            energy_groups[record.file, encoding, scheme].append(record)
        elif record.dataset.startswith("/mu_"):
            dipoles += 1
        else:
            unrecognized += 1
    sizes = Counter(len(log_medians(records)[0]) for records in energy_groups.values())
    coverage = ", ".join(f"{count} with {n} sizes" for n, count in sorted(sizes.items()))
    lines.extend([
        f"Identified {sum(map(len, energy_groups.values())):,} energy Hamiltonians, "
        f"{dipoles:,} dipole operators, and {unrecognized:,} unclassified rows.",
        "",
        f"Grouping by molecule, encoding, and retained mode count or separate d-level labeling "
        f"gives {len(energy_groups)} energy series ({coverage or 'no energy coverage'}). "
        f"{sum(count for n, count in sizes.items() if n >= 6)} meet the six-size screen minimum. "
        "Scaling within a controlled vibrational series remains unresolved.",
    ])
    return "\n".join([*lines, ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, default=METADATA_ROOT / "chemistry")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = audit(args.metadata_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
