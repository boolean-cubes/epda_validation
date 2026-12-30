"""Lattice classification, structural bounds, and boundary diagnostics for HamLib condensed matter."""

from collections import defaultdict
import re
from typing import NamedTuple

import numpy as np


class LatticeSeries(NamedTuple):
    lattice: str
    boundary: str
    shape: str
    coupling: str
    encoding: str
    cutoff: str


DATASET_NAME = re.compile(
    r"(?:bh_|fh-)?graph-(?P<lattice>[123]D-(?:grid|triag|hex))"
    r"-(?P<boundary>nonpbc|pbc)-qubitnodes"
    r"(?P<axes>_Lx-\d+(?:_Ly-\d+)?(?:_Lz-\d+)?)"
    r"_(?P<coupling>[hU]-\d+(?:\.\d+)?)"
    r"(?:_enc-(?P<encoding>[a-z]+))?(?:_d-(?P<cutoff>\d+))?"
)
LINEAR_BOUNDS = {
    "tfim": ("4n", lambda n, m: m <= 4 * n),
    "heisenberg": ("10n", lambda n, m: m <= 10 * n),
    "fermihubbard": ("7.5n + 1", lambda n, m: 2 * m <= 15 * n + 2),
}
CANONICAL_COUPLING = {
    "tfim": "h-1",
    "heisenberg": "h-1",
    "fermihubbard": "U-4",
    "bosehubbard": "U-10",
}
BENCHMARK_SERIES = {
    "tfim": ("h-1", "", ""),
    "heisenberg": ("h-1", "", ""),
    "fermihubbard": ("U-4", "jw", ""),
    "bosehubbard": ("U-10", "gray", "8"),
}


def classify(dataset):
    match = DATASET_NAME.fullmatch(dataset.lstrip("/"))
    if match is None:
        return None
    lattice, boundary, axes, coupling, encoding, cutoff = match.groups()
    dimensions = [int(value) for value in re.findall(r"-(\d+)", axes)]
    if len(dimensions) != int(lattice[0]):
        return None
    if len(dimensions) == 1:
        shape = "chain"
    elif len(set(dimensions)) == 1:
        shape = "equal sides"
    else:
        shape = "fixed width " + "x".join(map(str, sorted(dimensions)[:-1]))
    return LatticeSeries(lattice, boundary, shape, coupling, encoding or "", cutoff or "")


def lattice_dimension(lattice, shape):
    """Effective spatial dimension for open-boundary finite-size scaling."""
    if shape.startswith("fixed width "):
        return 1
    return int(lattice[0])


def boundary_corrected_linear_holdout(sizes, terms, dimension):
    """Compare M = c*n against M = c1*n + c2*n^((d-1)/d) on the largest 3 sizes.

    Fits are computed in linear space (for the boundary term) and log space (for pure linear),
    and both are evaluated by natural-log RMSE on the held-out largest 3 qubit sizes.
    Returns None if fewer than 6 sizes, dimension < 2, or predictions are non-positive.
    """
    if dimension < 2 or len(sizes) < 6:
        return None
    n = np.asarray(sizes, dtype=float)
    m = np.asarray(terms, dtype=float)
    n_train, m_train = n[:-3], m[:-3]
    n_test, m_test = n[-3:], m[-3:]
    exponent = (dimension - 1) / dimension
    design_train = np.column_stack([n_train, n_train**exponent])
    coeffs, _, rank, _ = np.linalg.lstsq(design_train, m_train, rcond=None)
    if rank != 2:
        return None
    pred_test = np.column_stack([n_test, n_test**exponent]) @ coeffs
    if np.any(pred_test <= 0) or np.any(m_test <= 0):
        return None
    log_c = np.mean(np.log(m_train) - np.log(n_train))
    pure_log_rmse = float(np.sqrt(np.mean((np.log(m_test) - (log_c + np.log(n_test))) ** 2)))
    boundary_log_rmse = float(np.sqrt(np.mean((np.log(m_test) - np.log(pred_test)) ** 2)))
    return dict(
        boundary_dimension=dimension,
        boundary_bulk_coeff=float(coeffs[0]),
        boundary_surface_coeff=float(coeffs[1]),
        boundary_holdout_log_rmse=boundary_log_rmse,
        pure_linear_holdout_log_rmse=pure_log_rmse,
    )


def holdout(by_qubits):
    positive = [(n, float(np.median(terms))) for n, terms in sorted(by_qubits.items())]
    if len(positive) < 6:
        return {}
    sizes, medians = np.array(positive).T
    x, y = np.log(sizes), np.log(medians)
    x_train, y_train = x[:-3], y[:-3]
    slope, intercept = np.polyfit(x_train, y_train, 1)
    linear_intercept = np.mean(y_train - x_train)
    linear_error = y[-3:] - (linear_intercept + x[-3:])
    power_error = y[-3:] - (intercept + slope * x[-3:])
    return dict(
        training_linear_coefficient=float(np.exp(linear_intercept)),
        training_power_exponent=float(slope),
        holdout_linear_log_rmse=float(np.sqrt(np.mean(linear_error**2))),
        holdout_power_log_rmse=float(np.sqrt(np.mean(power_error**2))),
    )


def deduplicate_lattice_series(model, groups):
    """Collapse identical (nqubits, terms) curves across couplings and fermionic encodings.

    Preserves distinct (lattice, boundary, shape, cutoff) configurations and keeps structurally
    distinct zero-coupling cases (h=0, U=0) separate whenever their counts differ.
    Returns (canonical_groups, audit_dict).
    """
    canonical_coupling = CANONICAL_COUPLING.get(model)

    def encoding_priority(series):
        if model == "fermihubbard":
            return {"jw": 0, "bk": 1, "parity": 2}.get(series.encoding, 3)
        return 0

    def coupling_priority(series):
        if series.coupling == canonical_coupling:
            return (0, series.coupling)
        if series.coupling in {"h-0", "U-0"}:
            return (2, series.coupling)
        return (1, series.coupling)

    # First audit complete BK/JW/parity triplets for Fermi-Hubbard.
    encoding_triplets = 0
    identical_encoding_triplets = 0
    if model == "fermihubbard":
        triplets = defaultdict(dict)
        for members in groups.values():
            for record in members:
                stem, _, enc = record.dataset.rpartition("_enc-")
                if enc in {"bk", "jw", "parity"}:
                    triplets[record.file, stem][enc] = (record.qubits, record.terms)
        encoding_triplets = len(triplets)
        identical_encoding_triplets = sum(
            entry.keys() == {"bk", "jw", "parity"} and len(set(entry.values())) == 1
            for entry in triplets.values()
        )

    buckets = defaultdict(list)
    for series, members in sorted(groups.items()):
        signature = tuple(sorted((r.qubits, r.terms) for r in members))
        enc_key = "" if model == "fermihubbard" else series.encoding
        key = (series.lattice, series.boundary, series.shape, enc_key, series.cutoff, signature)
        buckets[key].append((series, members))

    canonical = []
    for candidates in buckets.values():
        candidates.sort(key=lambda item: (encoding_priority(item[0]), coupling_priority(item[0])))
        chosen_series, chosen_members = candidates[0]
        collapsed = [
            f"{s.coupling}" + (f"/{s.encoding}" if s.encoding else "")
            for s, _ in candidates[1:]
        ]
        canonical.append((chosen_series, chosen_members, collapsed))

    canonical.sort(key=lambda item: item[0])
    audit = dict(
        total_series=len(groups),
        unique_series=len(canonical),
        collapsed_series=len(groups) - len(canonical),
        encoding_triplets=encoding_triplets,
        identical_encoding_triplets=identical_encoding_triplets,
    )
    return canonical, audit


def summarize_lattices(family, records):
    model = family.rsplit("/", 1)[-1].removeprefix("condensedmatter_")
    bound = LINEAR_BOUNDS.get(model)
    groups = defaultdict(list)
    unclassified = 0
    for record in records:
        series = classify(record.dataset)
        if series is None:
            unclassified += 1
        else:
            groups[series].append(record)

    canonical, audit = deduplicate_lattice_series(model, groups)
    rows = []
    for series, members, collapsed in canonical:
        by_qubits = defaultdict(list)
        for record in members:
            if record.terms > 0:
                by_qubits[record.qubits].append(record.terms)
        sizes = {record.qubits for record in members}
        row = dict(
            family=family, **series._asdict(), hamiltonians=len(members),
            dedup_count=1 + len(collapsed),
            qubit_sizes=len(sizes), qubits_min=min(sizes), qubits_max=max(sizes),
            max_terms=max(record.terms for record in members),
            max_terms_per_qubit=max(record.terms / record.qubits for record in members),
            **holdout(by_qubits),
        )
        if series.boundary == "nonpbc" and len(sizes) >= 6:
            ordered = sorted((n, float(np.median(ts))) for n, ts in by_qubits.items())
            dim = lattice_dimension(series.lattice, series.shape)
            bc = boundary_corrected_linear_holdout(
                [p[0] for p in ordered], [p[1] for p in ordered], dim
            )
            if bc:
                row["boundary_holdout_log_rmse"] = bc["boundary_holdout_log_rmse"]
        rows.append(row)

    tested = [row for row in rows if "holdout_linear_log_rmse" in row]
    benchmark = next((
        row for row in tested
        if row["lattice"] == "1D-grid" and row["boundary"] == "pbc"
        and (row["coupling"], row["encoding"], row["cutoff"]) == BENCHMARK_SERIES.get(model)
    ), None)
    summary = dict(
        series=audit["total_series"],
        unique_series=audit["unique_series"],
        holdout_series=len(tested),
        unclassified_rows=unclassified,
        max_terms=max((record.terms for record in records), default=None),
        max_terms_per_qubit=max((record.terms / record.qubits for record in records), default=None),
        median_linear_log_rmse=float(np.median([row["holdout_linear_log_rmse"] for row in tested]))
        if tested else None,
        median_power_log_rmse=float(np.median([row["holdout_power_log_rmse"] for row in tested]))
        if tested else None,
        benchmark=benchmark,
        bound=bound[0] if bound else None,
        bound_violations=sum(
            not bound[1](record.qubits, record.terms)
            for members in groups.values() for record in members
        ) if bound else None,
    )
    if model == "fermihubbard":
        summary["encoding_triplets"] = audit["encoding_triplets"]
        summary["identical_encoding_triplets"] = audit["identical_encoding_triplets"]
    return summary, rows
