# HamLib term-count scaling (unified controlled-series analysis)

## Scope & access-model caveats

- **Scope**: Physics and chemistry collections only (`chemistry` and `condensedmatter`), metadata CSVs only, no hardcoded $(n, k)$ cutoff filter.
- **Uniqueness guarantee**: Every `primary`, `variant`, `cross_geometry`, `optional_negative_control`, and `vibrational_poly_cutoff` group contains **strictly 1 instance per `nqubits`**. Identical coupling/encoding duplicates are collapsed deterministically (`JW` canonical for fermionic encodings; `h=1`, `U=4`, `U=10` canonical for nonzero couplings; `h=0` and `U=0` kept separate).
- **Access-model caveat**: HamLib stores Hamiltonians already expanded in the Pauli basis (`QubitOperator`). Benchmarking `SparsePauliOracle` on these instances validates runtime and query scaling against realistic structured $(x, z, \alpha)$ spectra, not an end-to-end speedup when the Pauli expansion is unknown.
- **Finite-range fits**: Predictive log-space fits verify scaling across the observed size range; asymptotic bounds follow from the Hamiltonian structure and encoding.

## Summary of analyzed groups

Total deduplicated groups: **513** (11 `primary`, 6 curated `variant` contrasts, 71 `optional_negative_control`, 11 `heterogeneous_reference`).

Status counts: `descriptive_only`: 155, `heterogeneous_pool`: 11, `insufficient_sizes`: 19, `verified_polynomial`: 328.

Scaling regimes: `cubic`: 18, `exponential_control`: 71, `high_poly`: 2, `linear`: 312, `power_law`: 28, `quadratic`: 1, `quartic`: 62, `unknown`: 19.

## Primary PoC benchmark families

All 11 primary families pass `verified_polynomial`, are strictly monotonic (`is_monotonic = True`), and have 1 exact HDF5 instance per qubit size in [benchmark_instances.csv](benchmark_instances.csv).

| Family ID | Regime | Sizes | Qubits | Fitted b [LOO range] | Fixed law (tail RMSE) | Log R² | `one_norm` b | Cap viol. | Collapsed |
|---|---|---:|---:|---|---|---:|---:|---:|---:|
| `bosehubbard_1d_pbc_U10_gray_d4` | linear | 52 | 4–2000 | 1.015 [0.999, 1.016] | 17.3·n (0.0106) | 0.9973 | 1.00 | — | 5× |
| `bosehubbard_1d_pbc_U10_gray_d8` | linear | 52 | 6–3000 | 1.018 [1.000, 1.019] | 96.8·n (0.0135) | 0.9965 | 1.00 | — | 5× |
| `bosehubbard_1d_pbc_U10_unary_d4` | linear | 52 | 8–4000 | 1.017 [1.000, 1.019] | 18.3·n (0.0127) | 0.9967 | 1.00 | — | 5× |
| `fermihubbard_1d_pbc_U4_jw` | linear | 52 | 4–2000 | 1.002 [0.995, 1.003] | 3.51·n (0.0017) | 0.9995 | 1.00 | 0 | 15× |
| `fermihubbard_2d_triag_pbc_U4_jw` | linear | 40 | 30–1936 | 0.999 [0.999, 0.999] | 7.5·n (0.0006) | 1.0000 | 1.00 | 0 | 15× |
| `heisenberg_1d_pbc_h1` | linear | 52 | 2–1000 | 1.013 [1.000, 1.014] | 3.96·n (0.0096) | 0.9983 | 1.01 | 0 | 6× |
| `heisenberg_2d_triag_pbc_h1` | linear | 40 | 15–968 | 1.000 [1.000, 1.000] | 10·n (0.0000) | 1.0000 | 1.00 | 0 | 6× |
| `hydrogen_linear_R1.0_sto6g_jw` | quartic | 17 | 4–120 | 3.971 [3.963, 4.015] | 0.0461·n⁴ (0.0006) | 1.0000 | 2.18 | — | 3× |
| `tfim_1d_pbc_h0` | linear | 52 | 2–1000 | 1.019 [1.000, 1.020] | 0.987·n (0.0141) | 0.9963 | 1.02 | 0 | 1× |
| `tfim_1d_pbc_h1` | linear | 52 | 2–1000 | 1.008 [1.000, 1.008] | 1.99·n (0.0059) | 0.9993 | 1.01 | 0 | 8× |
| `tfim_2d_triag_pbc_h1` | linear | 40 | 15–968 | 1.000 [1.000, 1.000] | 4·n (0.0000) | 1.0000 | 1.00 | 0 | 8× |

See [benchmark_families.csv](benchmark_families.csv) for full metrics and [benchmark_instances.csv](benchmark_instances.csv) for exact `(File, Dataset, nqubits, terms, one_norm)` rows.

## Curated variant contrasts

| Family ID | Regime | Sizes | Qubits | Fitted b [LOO range] | Fixed law (tail RMSE) | Log R² | `one_norm` b | Cap viol. | Collapsed |
|---|---|---:|---:|---|---|---:|---:|---:|---:|
| `bosehubbard_1d_pbc_U10_stdbinary_d4` | linear | 52 | 4–2000 | 1.015 [0.999, 1.016] | 17.3·n (0.0106) | 0.9973 | 1.00 | — | 5× |
| `bosehubbard_1d_pbc_U10_unary_d8` | linear | 52 | 16–8000 | 1.018 [1.000, 1.020] | 49.1·n (0.0137) | 0.9965 | 1.00 | — | 5× |
| `fermihubbard_1d_pbc_U0_jw` | linear | 52 | 4–2000 | 1.019 [1.000, 1.020] | 1.97·n (0.0141) | 0.9963 | 1.02 | 0 | 3× |
| `heisenberg_1d_pbc_h0` | linear | 52 | 2–1000 | 1.019 [1.000, 1.020] | 2.96·n (0.0141) | 0.9963 | 1.02 | 0 | 1× |
| `hydrogen_linear_R1.5_sto6g_jw` | quartic | 14 | 4–72 | 3.956 [3.944, 4.015] | 0.0461·n⁴ (0.0051) | 1.0000 | 2.17 | — | 3× |
| `tfim_2d_triag_pbc_h0` | linear | 40 | 15–968 | 1.000 [1.000, 1.000] | 3·n (0.0000) | 1.0000 | 1.00 | 0 | 1× |

### Condensed-matter deduplication & structural caps

| Model | Total series | Unique series | Collapsed | Structural cap | Violations |
|---|---:|---:|---:|---|---:|
| `bosehubbard` | 840 | 168 | 672 | O(n) at fixed d, enc | — |
| `fermihubbard` | 504 | 56 | 448 | 7.5n + 1 | 0 |
| `heisenberg` | 182 | 52 | 130 | 10n | 0 |
| `tfim` | 234 | 52 | 182 | 4n | 0 |

### Open-boundary (`nonpbc`) finite-size diagnostic

Across 48 controlled 2D/3D `nonpbc` series, accounting for the surface term $M = c_1 n + c_2 n^{(d-1)/d}$ reduces median tail log RMSE from **0.0692** (pure $cn$) to **0.0001**. Worst unadjusted case: `bosehubbard_3d_grid_nonpbc_U120_unary_d8` (pure `0.245` → boundary-corrected `0.000`).

## Excluded & negative-control series

- **`optional_negative_control` (vibrational `gray`/`stdbinary` cutoff sweeps)**: 71 series (3–5 sizes each; median effective log-log slope **7.85** — exponential in $n$ with local cutoff $d$). Excluded from primary PoC list; retained in [excluded_series.csv](excluded_series.csv).
- **`heterogeneous_reference` (cross-molecule pools)**: 11 pools (`electronic_standard_jw`, `electronic_transition_metals_jw`, and 9 uniform-$d$ vibrational pools). Multiple instances share the same `nqubits`.
- Full table: [excluded_series.csv](excluded_series.csv).
- Chemistry-specific audit: [chemistry_validation.md](chemistry_validation.md).
- All groups & models: [group_summary.csv](group_summary.csv), [model_comparison.csv](model_comparison.csv), [size_summary.csv](size_summary.csv).
