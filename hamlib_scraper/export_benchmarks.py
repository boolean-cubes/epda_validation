"""Export machine-readable PoC benchmark family and instance lists from the unified analysis."""

import argparse
import csv
import json
from pathlib import Path

from fit_scaling import write_csv
from grouping import load_all_groups

CURATED_VARIANT_IDS = {
    "tfim_2d_triag_pbc_h0",
    "heisenberg_1d_pbc_h0",
    "fermihubbard_1d_pbc_U0_jw",
    "bosehubbard_1d_pbc_U10_stdbinary_d4",
    "bosehubbard_1d_pbc_U10_unary_d8",
    "hydrogen_linear_R1.5_sto6g_jw",
}

BENCHMARK_FAMILY_COLUMNS = [
    "family_id", "role", "collection", "model_family", "status", "scaling_regime",
    "sizes", "qubits_min", "qubits_max", "terms_min", "terms_max",
    "one_norm_min", "one_norm_max", "one_norm_power_exponent",
    "fitted_power_exponent", "slope_loo_min", "slope_loo_max",
    "fixed_fit_exponent", "fixed_fit_coeff", "fixed_log_r2", "fixed_tail_log_rmse",
    "log_r2", "tail_log_rmse", "pred_over_obs_largest",
    "structural_cap", "cap_violations", "is_monotonic", "is_unique_per_n",
    "dedup_count", "collapsed_variants", "structural_note",
]

BENCHMARK_INSTANCE_COLUMNS = [
    "family_id", "role", "collection", "csv_path", "file", "dataset",
    "nqubits", "terms", "one_norm", "m_over_n", "m_over_n4",
]

EXCLUDED_SERIES_COLUMNS = [
    "group_id", "role", "collection", "model_family", "status", "scaling_regime",
    "hamiltonians", "distinct_qubit_sizes", "qubits_min", "qubits_max",
    "terms_min", "terms_max", "effective_log_slope", "effective_exp_rate",
    "fitted_power_exponent", "log_r2", "tail_log_rmse", "is_unique_per_n",
    "reason",
]


def _exclusion_reason(group_result):
    role = group_result["role"]
    if role == "optional_negative_control":
        return "Excluded from primary PoC list: 3-5 sizes, exponential-in-n cutoff scaling (gray/stdbinary)"
    if role == "vibrational_poly_cutoff":
        return "Excluded from primary PoC list: 3-5 sizes only (unary vibrational cutoff sweep)"
    if role == "heterogeneous_reference":
        return "Excluded from primary PoC list: multiple instances per nqubits (cross-molecule pool)"
    if role == "cross_geometry":
        return "Excluded from primary PoC list: 4 sizes only (hydrogen ring/sheet/pyramid cluster)"
    if role == "parameter_sweep":
        return "Excluded from primary PoC list: fixed-n bond-length parameter sweep"
    return group_result["structural_note"]


def export_benchmarks(analysis, grouped, out=Path("results"), *, include_all_variants=False):
    group_by_id = {g.group_id: g for g in grouped.groups}
    selected_family_rows = []
    instance_rows = []
    excluded_rows = []

    for g in analysis["groups"]:
        gid = g["group_id"]
        role = g["role"]
        sel = g["selected"] or {}

        if role in {"primary", "variant"}:
            if include_all_variants or role == "primary" or gid in CURATED_VARIANT_IDS:
                selected_family_rows.append(dict(
                    family_id=gid,
                    role=role,
                    collection=g["collection"],
                    model_family=g["model_family"],
                    status=g["status"],
                    scaling_regime=g["scaling_regime"],
                    sizes=g["distinct_qubit_sizes"],
                    qubits_min=g["qubits_min"],
                    qubits_max=g["qubits_max"],
                    terms_min=g["terms_min"],
                    terms_max=g["terms_max"],
                    one_norm_min=g["one_norm_min"],
                    one_norm_max=g["one_norm_max"],
                    one_norm_power_exponent=g["one_norm_power_exponent"],
                    fitted_power_exponent=g["fitted_power_exponent"],
                    slope_loo_min=g["slope_loo_min"],
                    slope_loo_max=g["slope_loo_max"],
                    fixed_fit_exponent=g["fixed_fit_exponent"],
                    fixed_fit_coeff=g["fixed_fit_coeff"],
                    fixed_log_r2=g["fixed_log_r2"],
                    fixed_tail_log_rmse=g["fixed_tail_log_rmse"],
                    log_r2=sel.get("log_r2"),
                    tail_log_rmse=sel.get("tail_log_rmse"),
                    pred_over_obs_largest=sel.get("pred_over_obs_largest"),
                    structural_cap=g["structural_cap"],
                    cap_violations=g["cap_violations"],
                    is_monotonic=g["is_monotonic"],
                    is_unique_per_n=g["is_unique_per_n"],
                    dedup_count=g["dedup_count"],
                    collapsed_variants=";".join(g["collapsed_variants"]),
                    structural_note=g["structural_note"],
                ))
                src = group_by_id[gid]
                if not src.is_unique_per_n:
                    raise ValueError(f"Benchmark family {gid} has duplicate nqubits entries.")
                ordered = sorted(src.records, key=lambda r: r.qubits)
                for rec in ordered:
                    instance_rows.append(dict(
                        family_id=gid,
                        role=role,
                        collection=src.collection,
                        csv_path=rec.csv_path,
                        file=rec.file,
                        dataset=rec.dataset,
                        nqubits=rec.qubits,
                        terms=rec.terms,
                        one_norm=rec.one_norm,
                        m_over_n=rec.terms / rec.qubits,
                        m_over_n4=rec.terms / (rec.qubits ** 4),
                    ))
        else:
            excluded_rows.append(dict(
                group_id=gid,
                role=role,
                collection=g["collection"],
                model_family=g["model_family"],
                status=g["status"],
                scaling_regime=g["scaling_regime"],
                hamiltonians=g["hamiltonians"],
                distinct_qubit_sizes=g["distinct_qubit_sizes"],
                qubits_min=g["qubits_min"],
                qubits_max=g["qubits_max"],
                terms_min=g["terms_min"],
                terms_max=g["terms_max"],
                effective_log_slope=g["effective_log_slope"],
                effective_exp_rate=g["effective_exp_rate"],
                fitted_power_exponent=g["fitted_power_exponent"],
                log_r2=sel.get("log_r2"),
                tail_log_rmse=sel.get("tail_log_rmse"),
                is_unique_per_n=g["is_unique_per_n"],
                reason=_exclusion_reason(g),
            ))

    write_csv(out / "benchmark_families.csv", BENCHMARK_FAMILY_COLUMNS, selected_family_rows)
    write_csv(out / "benchmark_instances.csv", BENCHMARK_INSTANCE_COLUMNS, instance_rows)
    write_csv(out / "excluded_series.csv", EXCLUDED_SERIES_COLUMNS, excluded_rows)
    print(
        f"Exported {len(selected_family_rows)} benchmark families "
        f"({len(instance_rows)} instances) and {len(excluded_rows)} excluded series to {out}"
    )
    return selected_family_rows, instance_rows, excluded_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-root", type=Path, default=Path("metadata"))
    parser.add_argument("--report-dir", type=Path, default=Path("results"))
    parser.add_argument("--include-all-variants", action="store_true")
    args = parser.parse_args()
    try:
        analysis = json.loads((args.report_dir / "analysis.json").read_text(encoding="utf-8"))
        grouped = load_all_groups(args.metadata_root)
        export_benchmarks(
            analysis, grouped, args.report_dir,
            include_all_variants=args.include_all_variants,
        )
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
