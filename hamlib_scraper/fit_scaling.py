"""Fit and validate Hamiltonian term-count scaling across controlled HamLib groups."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from condensedmatter import boundary_corrected_linear_holdout
from grouping import load_all_groups
from scrape_metadata import atomic_write

MIN_COMPARISON_SIZES = 6
SCORE_TOLERANCE = 1e-8
POOR_FIT_R2 = 0.80
POOR_FIT_TAIL_RMSE = 1.0


@dataclass(frozen=True)
class Model:
    name: str
    basis: tuple
    expression: str
    superpolynomial: bool = False
    fixed_exponent: float | None = None


MODELS = (
    Model("constant", (), "{a:.6g}"),
    Model("fixed linear", (), "{a:.6g} n", fixed_exponent=1.0),
    Model("fixed quartic", (), "{a:.6g} n^4", fixed_exponent=4.0),
    Model("power law", (np.log,), "{a:.6g} x^({b:.6g})"),
    Model(
        "power law with finite-size correction",
        (np.log, lambda x: 1 / x - 1),
        "{a:.6g} x^({b:.6g}) exp({c:.6g} (1/x - 1))",
    ),
    Model("exponential", (lambda x: x - 1,), "{a:.6g} exp({b:.6g} (x - 1))", True),
    Model(
        "stretched exponential", (lambda x: np.sqrt(x) - 1,),
        "{a:.6g} exp({b:.6g} (sqrt(x) - 1))", True,
    ),
    Model(
        "quasipolynomial", (np.log, lambda x: np.log(x) ** 2),
        "{a:.6g} exp({b:.6g} ln(x) {c:+.6g} ln(x)^2)", True,
    ),
)
MODEL_BY_NAME = {model.name: model for model in MODELS}

FREE_BASELINE_NAMES = {"constant", "power law", "power law with finite-size correction"}

FIT_COLUMNS = [
    "model", "equation", "log_r2", "log_rmse", "cv_log_rmse",
    "tail_log_rmse", "pred_over_obs_largest", "max_abs_log_residual",
]

GROUP_SUMMARY_COLUMNS = [
    "group_id", "collection", "model_family", "role", "status", "scaling_regime",
    "hamiltonians", "distinct_qubit_sizes", "fit_qubit_sizes",
    "qubits_min", "qubits_max", "terms_min", "terms_max",
    "is_unique_per_n", "is_monotonic", "dedup_count", "collapsed_variants",
    "structural_cap", "cap_violations", "expected_exponent",
    "fitted_power_exponent", "slope_loo_min", "slope_loo_max",
    "fixed_fit_exponent", "fixed_fit_coeff", "fixed_log_r2", "fixed_tail_log_rmse",
    "effective_log_slope", "effective_exp_rate",
    "one_norm_min", "one_norm_max", "one_norm_power_exponent", "one_norm_log_r2",
    "boundary_holdout_log_rmse", "pure_linear_holdout_log_rmse",
    "tail_qubits",
    "selected_model", "equation", "log_r2", "log_rmse", "cv_log_rmse",
    "tail_log_rmse", "pred_over_obs_largest", "max_abs_log_residual",
    "structural_note",
]


def tail_holdout_count(size_count):
    """Number of largest qubit sizes held out together for tail extrapolation."""
    if size_count >= 7:
        return 3
    if size_count >= 4:
        return 1
    return 0


def summarize_sizes(records):
    by_qubits = defaultdict(list)
    norms_by_qubits = defaultdict(list)
    for record in records:
        by_qubits[record.qubits].append(record)
        if record.one_norm is not None and record.one_norm > 0:
            norms_by_qubits[record.qubits].append(record.one_norm)

    points = []
    for qubits, members in sorted(by_qubits.items()):
        terms = [r.terms for r in members]
        positive = [count for count in terms if count > 0]
        q1 = median = q3 = None
        if positive:
            q1, median, q3 = map(float, np.percentile(positive, (25, 50, 75)))
        maximum = max(terms)
        norm_vals = norms_by_qubits.get(qubits, [])
        one_norm_median = float(np.median(norm_vals)) if norm_vals else None
        rep = members[0] if len(members) == 1 else None
        points.append(dict(
            qubits=qubits,
            count=len(terms),
            positive_count=len(positive),
            q1=q1,
            median=median,
            q3=q3,
            max_terms=maximum,
            m_over_n=maximum / qubits,
            m_over_n4=maximum / (qubits ** 4),
            one_norm=one_norm_median,
            max_log10_pauli_fraction=float(np.log10(maximum) - qubits * np.log10(4))
            if maximum else None,
            file=rep.file if rep is not None else "",
            dataset=rep.dataset if rep is not None else "",
        ))
    return points


def design(model, n, reference):
    x = n / reference
    if model.fixed_exponent is not None:
        return np.ones((len(x), 1), dtype=float)
    return np.column_stack([np.ones_like(x), *(basis(x) for basis in model.basis)])


def _offset(model, n):
    if model.fixed_exponent is None:
        return 0.0
    return model.fixed_exponent * np.log(n)


def fit_model(model, n, y):
    n = np.asarray(n, dtype=float)
    y = np.asarray(y, dtype=float)
    reference = float(np.exp(np.mean(np.log(n))))
    if model.fixed_exponent is not None:
        log_c = float(np.mean(y - model.fixed_exponent * np.log(n)))
        if abs(log_c) > 700:
            return None
        return reference, np.array([log_c], dtype=float)

    matrix = design(model, n, reference)
    beta, _, rank, _ = np.linalg.lstsq(matrix, y, rcond=None)
    if rank != matrix.shape[1] or abs(beta[0]) > 700:
        return None
    if model.superpolynomial:
        growth = beta[-1]
        if growth <= SCORE_TOLERANCE:
            return None
        if model.name == "quasipolynomial":
            largest_log_slope = beta[1] + 2 * growth * np.log(n[-1] / reference)
            if largest_log_slope <= 0:
                return None
    return reference, beta


def predict_log(name, reference, coefficients, n):
    model = MODEL_BY_NAME[name]
    n_arr = np.asarray(n, dtype=float)
    return _offset(model, n_arr) + design(model, n_arr, reference) @ coefficients


def rmse(residuals):
    return float(np.sqrt(np.mean(np.square(residuals))))


def _log_r2(y, residuals):
    total = float(np.sum((y - y.mean()) ** 2))
    if total <= SCORE_TOLERANCE ** 2:
        return None
    return float(1 - np.sum(residuals ** 2) / total)


def score_model(model, n, y):
    parameters = 1 + len(model.basis)
    if len(n) < parameters:
        return None
    fitted = fit_model(model, n, y)
    if fitted is None:
        return None
    reference, beta = fitted
    residuals = y - predict_log(model.name, reference, beta, n)

    cv = None
    if len(n) >= parameters + 2:
        errors = []
        for index in range(len(n)):
            train = np.arange(len(n)) != index
            heldout = fit_model(model, n[train], y[train])
            if heldout is None:
                continue
            pred = predict_log(model.name, *heldout, n[index:index + 1])[0]
            errors.append(float(y[index] - pred))
        if len(errors) == len(n):
            cv = rmse(errors)

    tail = None
    pred_over_obs_largest = None
    tail_n = []
    h = tail_holdout_count(len(n))
    if h > 0 and len(n) - h >= parameters + 1:
        x_train, y_train = n[:-h], y[:-h]
        x_test, y_test = n[-h:], y[-h:]
        heldout = fit_model(model, x_train, y_train)
        if heldout is not None:
            preds = predict_log(model.name, *heldout, x_test)
            tail = rmse(y_test - preds)
            pred_over_obs_largest = float(np.exp(np.clip(preds[-1] - y_test[-1], -700, 700)))
            tail_n = [int(v) for v in x_test]

    a = float(np.exp(beta[0]))
    b, c = (*beta[1:], 0, 0)[:2]
    equation = f"T(n) = {model.expression.format(a=a, b=b, c=c)}"
    if model.fixed_exponent is None and model.basis:
        equation += f", x = n / {reference:.6g}"

    return dict(
        model=model.name,
        superpolynomial=model.superpolynomial,
        fixed_exponent=model.fixed_exponent,
        parameters=parameters,
        equation=equation,
        reference_qubits=reference,
        log_coefficients=beta.tolist(),
        log_r2=_log_r2(y, residuals),
        log_rmse=rmse(residuals),
        cv_log_rmse=cv,
        tail_log_rmse=tail,
        tail_qubits=tail_n,
        pred_over_obs_largest=pred_over_obs_largest,
        max_abs_log_residual=float(np.max(np.abs(residuals))),
    )


def best_by(fits, metric):
    scored = [fit for fit in fits if fit.get(metric) is not None]
    if not scored:
        return None
    minimum = min(fit[metric] for fit in scored)
    return min(
        (fit for fit in scored if fit[metric] <= minimum + SCORE_TOLERANCE),
        key=lambda fit: (fit["parameters"], fit[metric]),
    )


def wins_by(candidate, baseline, fraction):
    return (
        candidate is not None
        and baseline is not None
        and baseline - candidate > SCORE_TOLERANCE
        and candidate <= (1 - fraction) * baseline
    )


def power_law_loo_slopes(n, y):
    model = MODEL_BY_NAME["power law"]
    if len(n) < 4:
        return None, None
    slopes = []
    for i in range(len(n)):
        mask = np.arange(len(n)) != i
        fitted = fit_model(model, n[mask], y[mask])
        if fitted is not None:
            slopes.append(float(fitted[1][1]))
    if not slopes:
        return None, None
    return min(slopes), max(slopes)


def one_norm_stats(points):
    valid = [(p["qubits"], p["one_norm"]) for p in points if p["one_norm"] is not None and p["one_norm"] > 0]
    if not valid:
        return dict(one_norm_min=None, one_norm_max=None, one_norm_power_exponent=None, one_norm_log_r2=None)
    vals = [v[1] for v in valid]
    exponent = r2 = None
    if len(valid) >= 2:
        n = np.array([v[0] for v in valid], dtype=float)
        y = np.log(vals)
        if np.ptp(n) > 0:
            fitted = fit_model(MODEL_BY_NAME["power law"], n, y)
            if fitted is not None:
                ref, beta = fitted
                res = y - predict_log("power law", ref, beta, n)
                exponent = float(beta[1])
                r2 = _log_r2(y, res)
    return dict(
        one_norm_min=float(min(vals)),
        one_norm_max=float(max(vals)),
        one_norm_power_exponent=exponent,
        one_norm_log_r2=r2,
    )


def classify_regime(role, status, power_exponent):
    if role == "optional_negative_control":
        return "exponential_control"
    if status == "insufficient_sizes":
        return "unknown"
    if power_exponent is None:
        return "unknown"
    if abs(power_exponent) < 0.05:
        return "constant"
    if 0.85 <= power_exponent <= 1.15:
        return "linear"
    if 1.7 <= power_exponent <= 2.3:
        return "quadratic"
    if 2.7 <= power_exponent <= 3.3:
        return "cubic"
    if 3.7 <= power_exponent <= 4.3:
        return "quartic"
    if power_exponent > 4.3:
        return "high_poly"
    if power_exponent < 0.85:
        return "sublinear"
    return "power_law"


def assess(points, *, role="variant", expected_exponent=None, min_comparison_sizes=MIN_COMPARISON_SIZES, min_improvement=0.10):
    positive = [p for p in points if p["median"] is not None]
    if len(positive) < 2:
        return dict(
            status="insufficient_sizes",
            selected=None,
            fits=[],
            strongest_superpoly=None,
            fitted_power_exponent=None,
            slope_loo_min=None,
            slope_loo_max=None,
            effective_log_slope=None,
            effective_exp_rate=None,
            is_monotonic=True if positive else None,
            tail_qubits=[],
        )

    n = np.array([p["qubits"] for p in positive], dtype=float)
    medians = np.array([p["median"] for p in positive], dtype=float)
    y = np.log(medians)
    is_monotonic = bool(np.all(np.diff(medians) >= -SCORE_TOLERANCE))

    eff_log_slope = eff_exp_rate = None
    if n[-1] > n[0]:
        eff_log_slope = float((y[-1] - y[0]) / np.log(n[-1] / n[0]))
        eff_exp_rate = float((y[-1] - y[0]) / (n[-1] - n[0]))

    comparable = len(n) >= min_comparison_sizes
    models = MODELS if comparable else tuple(m for m in MODELS if not m.superpolynomial and m.name != "power law with finite-size correction")
    fits = [fit for model in models if (fit := score_model(model, n, y)) is not None]
    power_fit = next((f for f in fits if f["model"] == "power law"), None)
    power_exp = float(power_fit["log_coefficients"][1]) if power_fit is not None else None
    loo_min, loo_max = power_law_loo_slopes(n, y)

    if role == "heterogeneous_reference":
        selected = best_by([f for f in fits if not f["superpolynomial"]], "tail_log_rmse") or power_fit
        return dict(
            status="heterogeneous_pool",
            selected=selected,
            fits=fits,
            strongest_superpoly=best_by([f for f in fits if f["superpolynomial"]], "cv_log_rmse"),
            fitted_power_exponent=power_exp,
            slope_loo_min=loo_min,
            slope_loo_max=loo_max,
            effective_log_slope=eff_log_slope,
            effective_exp_rate=eff_exp_rate,
            is_monotonic=is_monotonic,
            tail_qubits=selected["tail_qubits"] if selected else [],
        )

    if not comparable:
        selected = power_fit or best_by(fits, "log_rmse")
        return dict(
            status="descriptive_only",
            selected=selected,
            fits=fits,
            strongest_superpoly=None,
            fitted_power_exponent=power_exp,
            slope_loo_min=loo_min,
            slope_loo_max=loo_max,
            effective_log_slope=eff_log_slope,
            effective_exp_rate=eff_exp_rate,
            is_monotonic=is_monotonic,
            tail_qubits=selected["tail_qubits"] if selected else [],
        )

    # Compare superpolynomial models against the best free polynomial baseline.
    baseline_pool = [f for f in fits if f["model"] in FREE_BASELINE_NAMES]
    if expected_exponent in (1, 4):
        fixed_name = "fixed linear" if expected_exponent == 1 else "fixed quartic"
        fixed_fit = next((f for f in fits if f["model"] == fixed_name), None)
        if fixed_fit is not None:
            baseline_pool.append(fixed_fit)

    best_cv = best_by(baseline_pool, "cv_log_rmse")
    best_tail = best_by(baseline_pool, "tail_log_rmse")
    screened = [f for f in fits if f["superpolynomial"] and f["cv_log_rmse"] is not None]
    passed = [
        f for f in screened
        if best_cv is not None
        and best_tail is not None
        and wins_by(f["cv_log_rmse"], best_cv["cv_log_rmse"], min_improvement)
        and wins_by(f["tail_log_rmse"], best_tail["tail_log_rmse"], min_improvement)
    ]
    winner = best_by(passed, "cv_log_rmse")
    strongest = winner or best_by(screened, "cv_log_rmse")

    if winner is not None:
        status = "superpolynomial_candidate"
        selected = winner
    elif (
        best_cv is not None
        and (
            (best_cv["log_r2"] is not None and best_cv["log_r2"] < POOR_FIT_R2)
            or (best_cv["tail_log_rmse"] is not None and best_cv["tail_log_rmse"] > POOR_FIT_TAIL_RMSE)
        )
    ):
        status = "poor_fit"
        selected = best_cv
    elif strongest is not None and best_cv is not None and wins_by(strongest["cv_log_rmse"], best_cv["cv_log_rmse"], min_improvement):
        status = "inconclusive"
        selected = best_cv
    else:
        status = "verified_polynomial"
        selected = best_cv or power_fit

    return dict(
        status=status,
        selected=selected,
        fits=fits,
        strongest_superpoly=strongest,
        fitted_power_exponent=power_exp,
        slope_loo_min=loo_min,
        slope_loo_max=loo_max,
        effective_log_slope=eff_log_slope,
        effective_exp_rate=eff_exp_rate,
        is_monotonic=is_monotonic,
        tail_qubits=selected["tail_qubits"] if selected else [],
    )


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def analyze_group(group, *, min_comparison_sizes=MIN_COMPARISON_SIZES, min_improvement=0.10):
    points = summarize_sizes(group.records)
    result = assess(
        points,
        role=group.role,
        expected_exponent=group.expected_exponent,
        min_comparison_sizes=min_comparison_sizes,
        min_improvement=min_improvement,
    )
    norms = one_norm_stats(points)
    regime = classify_regime(group.role, result["status"], result["fitted_power_exponent"])

    # Surface the expected fixed-exponent fit (n^1 or n^4) directly for quick verification.
    fixed_fit = None
    if group.expected_exponent in (1, 4):
        fixed_name = "fixed linear" if group.expected_exponent == 1 else "fixed quartic"
        fixed_fit = next((f for f in result["fits"] if f["model"] == fixed_name), None)

    cap_violations = None
    if group.cap_fn is not None:
        cap_violations = sum(not group.cap_fn(r.qubits, r.terms) for r in group.records)

    boundary_info = dict(boundary_holdout_log_rmse=None, pure_linear_holdout_log_rmse=None)
    if group.boundary == "nonpbc" and group.dimension and group.dimension >= 2:
        positive_pts = [p for p in points if p["median"] is not None]
        if len(positive_pts) >= 6:
            bc = boundary_corrected_linear_holdout(
                [p["qubits"] for p in positive_pts],
                [p["median"] for p in positive_pts],
                group.dimension,
            )
            if bc:
                boundary_info["boundary_holdout_log_rmse"] = bc["boundary_holdout_log_rmse"]
                boundary_info["pure_linear_holdout_log_rmse"] = bc["pure_linear_holdout_log_rmse"]

    selected = result["selected"] or {}
    return dict(
        group_id=group.group_id,
        collection=group.collection,
        model_family=group.model,
        role=group.role,
        params=group.params,
        status=result["status"],
        scaling_regime=regime,
        hamiltonians=len(group.records),
        distinct_qubit_sizes=len(points),
        fit_qubit_sizes=sum(p["positive_count"] > 0 for p in points),
        qubits_min=points[0]["qubits"] if points else None,
        qubits_max=points[-1]["qubits"] if points else None,
        terms_min=min((r.terms for r in group.records), default=None),
        terms_max=max((r.terms for r in group.records), default=None),
        is_unique_per_n=group.is_unique_per_n,
        is_monotonic=result["is_monotonic"],
        dedup_count=group.dedup_count,
        collapsed_variants=group.collapsed_variants,
        structural_cap=group.structural_cap,
        cap_violations=cap_violations,
        expected_exponent=group.expected_exponent,
        fitted_power_exponent=result["fitted_power_exponent"],
        slope_loo_min=result["slope_loo_min"],
        slope_loo_max=result["slope_loo_max"],
        fixed_fit_exponent=fixed_fit["fixed_exponent"] if fixed_fit else None,
        fixed_fit_coeff=float(np.exp(fixed_fit["log_coefficients"][0])) if fixed_fit else None,
        fixed_log_r2=fixed_fit["log_r2"] if fixed_fit else None,
        fixed_tail_log_rmse=fixed_fit["tail_log_rmse"] if fixed_fit else None,
        effective_log_slope=result["effective_log_slope"],
        effective_exp_rate=result["effective_exp_rate"],
        **norms,
        **boundary_info,
        tail_qubits=result["tail_qubits"],
        selected_model=selected.get("model"),
        selected=result["selected"],
        superpolynomial_comparison=result["strongest_superpoly"],
        fits=result["fits"],
        points=points,
        structural_note=group.structural_note,
    )


def analyze(metadata_root=Path("metadata"), out=Path("results"), *, min_comparison_sizes=MIN_COMPARISON_SIZES, min_improvement=0.10):
    grouped = load_all_groups(metadata_root)
    group_results = [
        analyze_group(g, min_comparison_sizes=min_comparison_sizes, min_improvement=min_improvement)
        for g in grouped.groups
    ]

    analysis = dict(
        schema_version=2,
        source_urls=grouped.source_urls,
        scrape_errors=grouped.scrape_errors,
        min_comparison_sizes=min_comparison_sizes,
        min_improvement=min_improvement,
        audit=grouped.audit,
        groups=group_results,
    )
    out.mkdir(parents=True, exist_ok=True)
    atomic_write(out / "analysis.json", (json.dumps(analysis, indent=2, allow_nan=False) + "\n").encode())

    def summary_row(g):
        sel = g["selected"] or {}
        return {
            **g,
            "collapsed_variants": ";".join(g["collapsed_variants"]),
            "tail_qubits": ",".join(map(str, g["tail_qubits"])),
            "equation": sel.get("equation"),
            "log_r2": sel.get("log_r2"),
            "log_rmse": sel.get("log_rmse"),
            "cv_log_rmse": sel.get("cv_log_rmse"),
            "tail_log_rmse": sel.get("tail_log_rmse"),
            "pred_over_obs_largest": sel.get("pred_over_obs_largest"),
            "max_abs_log_residual": sel.get("max_abs_log_residual"),
        }

    write_csv(out / "group_summary.csv", GROUP_SUMMARY_COLUMNS, (summary_row(g) for g in group_results))
    write_csv(
        out / "model_comparison.csv",
        ["group_id", "role", "superpolynomial", "parameters", *FIT_COLUMNS],
        (
            {"group_id": g["group_id"], "role": g["role"], **fit}
            for g in group_results for fit in g["fits"]
        ),
    )
    write_csv(
        out / "size_summary.csv",
        [
            "group_id", "role", "qubits", "count", "positive_count",
            "q1", "median", "q3", "max_terms", "m_over_n", "m_over_n4",
            "one_norm", "max_log10_pauli_fraction", "file", "dataset",
        ],
        (
            {"group_id": g["group_id"], "role": g["role"], **point}
            for g in group_results for point in g["points"]
        ),
    )
    print(f"Analyzed {len(group_results)} groups. Tables: {out}")
    return analysis, grouped


def add_fit_options(parser):
    parser.add_argument("--metadata-root", type=Path, default=Path("metadata"))
    parser.add_argument("--report-dir", type=Path, default=Path("results"))
    parser.add_argument("--min-comparison-sizes", type=int, default=MIN_COMPARISON_SIZES)
    parser.add_argument("--min-improvement", type=float, default=0.10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_fit_options(parser)
    args = parser.parse_args()
    if args.min_comparison_sizes < 5:
        parser.exit(1, "Use at least five sizes for model comparison.\n")
    if not 0 < args.min_improvement < 1:
        parser.exit(1, "Minimum improvement must be between zero and one.\n")
    try:
        analyze(
            args.metadata_root, args.report_dir,
            min_comparison_sizes=args.min_comparison_sizes,
            min_improvement=args.min_improvement,
        )
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
