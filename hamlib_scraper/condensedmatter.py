"""Summarize comparable HamLib lattice sequences and check structural bounds."""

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

    rows = []
    for series, members in sorted(groups.items()):
        by_qubits = defaultdict(list)
        for record in members:
            if record.terms > 0:
                by_qubits[record.qubits].append(record.terms)
        sizes = {record.qubits for record in members}
        rows.append(dict(
            family=family, **series._asdict(), hamiltonians=len(members),
            qubit_sizes=len(sizes), qubits_min=min(sizes), qubits_max=max(sizes),
            max_terms=max(record.terms for record in members),
            max_terms_per_qubit=max(record.terms / record.qubits for record in members),
            **holdout(by_qubits),
        ))
    tested = [row for row in rows if "holdout_linear_log_rmse" in row]
    benchmark = next((
        row for row in tested
        if row["lattice"] == "1D-grid" and row["boundary"] == "pbc"
        and (row["coupling"], row["encoding"], row["cutoff"]) == BENCHMARK_SERIES.get(model)
    ), None)
    summary = dict(
        series=len(rows), holdout_series=len(tested), unclassified_rows=unclassified,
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
        encodings = defaultdict(dict)
        for members in groups.values():
            for record in members:
                stem, _, encoding = record.dataset.rpartition("_enc-")
                if encoding in {"bk", "jw", "parity"}:
                    encodings[record.file, stem][encoding] = (record.qubits, record.terms)
        summary["encoding_triplets"] = len(encodings)
        summary["identical_encoding_triplets"] = sum(
            group.keys() == {"bk", "jw", "parity"} and len(set(group.values())) == 1
            for group in encodings.values()
        )
    return summary, rows
