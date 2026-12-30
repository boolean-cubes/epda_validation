# HamLib term-count scaling analysis

From this directory, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the unified physics & chemistry pipeline offline (using cached metadata under `metadata/`):

```bash
python run_pipeline.py --offline
```

Omit `--offline` to fetch/refresh metadata from HamLib's `chemistry` and `condensedmatter` collections (default: 1 worker, ≥ 0.5 s between request starts). Use `--include-all-variants` to include all unique controlled lattice/bond-length variants in `benchmark_instances.csv`.

## Scope & methodology

- **Collections**: Physics and chemistry only (`chemistry` and `condensedmatter`).
- **Source data**: Metadata CSVs only (`File`, `Dataset`, `nqubits`, `terms`, `one_norm`).
- **Controlled grouping** (`grouping.py`): Every controlled group (`primary`, `variant`, `cross_geometry`, `optional_negative_control`, `vibrational_poly_cutoff`) contains **strictly 1 instance per `nqubits`**.
  - Identical `(BK, JW, parity)` triplets are deduplicated to `JW`.
  - Identical nonzero-coupling condensed-matter curves are deduplicated deterministically (`h=1` for TFIM/Heisenberg, `U=4` for Fermi–Hubbard, `U=10` for Bose–Hubbard). Structurally distinct `h=0` and `U=0` cases stay separate (`tfim_1d_pbc_h0` is promoted to `primary` as a diagonal-only $x=0^n$ stress test).
  - Heterogeneous cross-molecule pools (`electronic/standard`, `electronic/transition_metals`, uniform-$d$ vibrational) and fixed-$n$ `bond_breaking` sweeps are excluded from the primary benchmark list.
- **No hardcoded $(n, k)$ cutoff**: Full ordered series are exported so runtime benchmark scripts can select their own runnable slice.
- **Access-model caveat**: HamLib stores Hamiltonians already expanded in the Pauli basis (`QubitOperator`). Benchmarking `SparsePauliOracle` validates runtime/query scaling on realistic structured spectra, not an end-to-end speedup when the Pauli expansion is unknown.

## Unified outputs (`results/`)

| File | Description |
|---|---|
| `benchmark_families.csv` | 11 primary PoC families + 6 curated variant contrasts, with fit verification metrics, `one_norm` scaling, caps, and deduplication counts. |
| `benchmark_instances.csv` | Exact ordered `(File, Dataset, nqubits, terms, one_norm)` rows for each selected family (1 row per `(family_id, nqubits)`). |
| `excluded_series.csv` | `optional_negative_control` (vibrational `gray`/`stdbinary` cutoff sweeps), `vibrational_poly_cutoff`, `heterogeneous_reference`, `cross_geometry`, and `parameter_sweep` groups. |
| `group_summary.csv` | Full summary across all 513 deduplicated groups. |
| `model_comparison.csv` | All fitted models (`constant`, `fixed linear`, `fixed quartic`, `power law`, finite-size corrected power law, and super-polynomial alternatives). |
| `size_summary.csv` | Per-group, per-qubit-size table including `one_norm`, `m_over_n`, and `m_over_n4`. |
| `chemistry_validation.md` | Encoding-triplet audit, all 16 linear hydrogen series (`R0.5`–`R2.0`), 48 cluster series, and both vibrational scaling axes. |
| `report.md` & `scaling_report.pdf` | Unified verification report with comparative overlay, 2-panel fit + normalized ratio ($M/n$ or $M/n^4$) pages for all 11 primary families, and vibrational `gray` vs. `unary` negative-control comparison. |

## Slide plots

Generate the controlled linear hydrogen quartic plot (default) and 1D Fermi–Hubbard linear plot:

```bash
python plot_standard_quartic.py --output-dir ./figures
python plot_standard_quartic.py --mode pooled-standard --output-dir ./figures  # heterogeneous caveat plot
python plot_fermi_hubbard_linear.py --output-dir ./figures
```

## Tests

```bash
python -m unittest discover -s tests -v
```
