# HamLib term-count scaling

The directory-level screen compares finite-range predictive fits. Structural bounds follow from the Hamiltonian and encoding. The screen alone cannot establish asymptotic scaling. Pooled fits summarize mixed instances. The controlled benchmark series hold physical and encoding settings fixed.

## HamLib chemistry term-count scaling

33 families and 3,678 encoded Hamiltonians.

3 families met the 6-size minimum for screening. 0 were flagged for possible super-polynomial growth.

A candidate must reduce both holdout errors by at least 10%. Each error is compared with the best polynomial-scaling baseline for that metric.

Fits use the median positive term count at each qubit size. Each size has equal weight.

[HamLib metadata source](https://portal.nersc.gov/cfs/m888/dcamps/hamlib/chemistry/)

| Family | Hamiltonians | Qubit sizes | Fitted function | Log R² | CV log RMSE | Largest-size log error | Status |
|---|---:|---:|---|---:|---:|---:|---|
| electronic/bond_breaking | 297 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H10_linear | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H10_pyramid | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H10_ring | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H10_sheet | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H12_linear | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H12_pyramid | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H12_ring | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H12_sheet | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H14_linear | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H14_pyramid | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H14_ring | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H14_sheet | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H16_linear | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H16_pyramid | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H16_ring | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H16_sheet | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H18_linear | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H20_linear | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H24_linear | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H28_linear | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H2_linear | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H32_linear | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H36_linear | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H40_linear | 3 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H4_linear | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H50_linear | 3 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H60_linear | 3 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H6_linear | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/hydrogen_data/H8_linear | 48 | 1 | — | — | — | — | One positive-term qubit size |
| electronic/standard | 270 | 18 | `T(n) = 3911.29 x^(4.47759) exp(0.513771 (1/x - 1)), x = n / 20.6619` | 0.995 | 0.261 | 0.235 | No super-polynomial signal |
| electronic/transition_metals | 165 | 18 | `T(n) = 256779 x^(3.287), x = n / 50.3009` | 0.966 | 0.316 | 0.0248 | No super-polynomial signal |
| vibrational | 1,689 | 70 | `T(n) = 334.423 x^(1.48895), x = n / 38.8878` | 0.196 | 3.47 | 9.01 | No super-polynomial signal |

Cross-validation holds out one size at a time. Largest-size error is the absolute log prediction error when training on smaller sizes only.

[Per-size counts and maxima](size_summary.csv) include log10(M / 4^n), the log fraction of the Pauli basis occupied at the sample maximum. Zero maxima have no finite log fraction.

Fully encoded one- and two-body electronic Hamiltonians have a structural O(n⁴) Pauli support bound. The standard-family fit is descriptive over the observed range. The vibrational directory pools energy Hamiltonians, dipole operators, molecules, encodings, and basis truncations. Its pooled fit is descriptive.

[Chemistry validation and controlled hydrogen series](chemistry_validation.md)

## HamLib condensed matter term-count scaling

4 families and 51,492 encoded Hamiltonians.

4 families met the 6-size minimum for screening. 0 were flagged for possible super-polynomial growth.

A candidate must reduce both holdout errors by at least 10%. Each error is compared with the best polynomial-scaling baseline for that metric.

Fits use the median positive term count at each qubit size. Each size has equal weight.

[HamLib metadata source](https://portal.nersc.gov/cfs/m888/dcamps/hamlib/condensedmatter/)

| Family | Hamiltonians | Qubit sizes | Fitted function | Log R² | CV log RMSE | Largest-size log error | Status |
|---|---:|---:|---|---:|---:|---:|---|
| bosehubbard | 23,780 | 913 | `T(n) = 86411.9 x^(1.03156) exp(-0.00559919 (1/x - 1)), x = n / 1219.54` | 0.76 | 0.765 | 1.14 | No super-polynomial signal |
| fermihubbard | 14,688 | 364 | `T(n) = 3225.59 x^(0.990827) exp(-0.00682882 (1/x - 1)), x = n / 615.376` | 0.974 | 0.212 | 0.219 | No super-polynomial signal |
| heisenberg | 5,698 | 364 | `T(n) = 2044.87 x^(0.984782) exp(-0.00955658 (1/x - 1)), x = n / 307.688` | 0.966 | 0.25 | 0.264 | No super-polynomial signal |
| tfim | 7,326 | 364 | `T(n) = 883.676 x^(0.991634) exp(-0.00652843 (1/x - 1)), x = n / 307.688` | 0.978 | 0.196 | 0.199 | No super-polynomial signal |

Cross-validation holds out one size at a time. Largest-size error is the absolute log prediction error when training on smaller sizes only.

[Per-size counts and maxima](condensedmatter/size_summary.csv) include log10(M / 4^n), the log fraction of the Pauli basis occupied at the sample maximum. Zero maxima have no finite log fraction.

### Lattice benchmark suitability

Series fix the lattice, boundary, transverse width for ribbons, coupling, encoding, and cutoff. With at least six positive sizes, the largest three are held out together. The [series diagnostics](condensedmatter/lattice_series.csv) compare predictions from a fixed linear law and a fitted power law. Related coupling and encoding variants can give identical term counts.

| Model | Series | Held-out series | Unclassified rows | Max M | Max M/n | Median linear log RMSE | Median power log RMSE | Structural cap | Violations |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| bosehubbard | 840 | 780 | 0 | 696001 | 290 | 0.0052 | 0.00411 | — | — |
| fermihubbard | 504 | 468 | 0 | 22425 | 7.56 | 0.00309 | 0.00295 | 7.5n + 1 | 0 |
| heisenberg | 182 | 182 | 0 | 13453 | 10 | 0.00492 | 0.00379 | 10n | 0 |
| tfim | 234 | 234 | 0 | 6279 | 4 | 0.00373 | 0.00285 | 4n | 0 |

### Periodic 1D benchmark fits

These periodic 1D series compare M(n) = c n with M(n) = a nᵇ. Both models use the smaller sizes for training. Errors are natural-log RMSE on the three largest sizes.

| Model | Coupling, encoding, cutoff | Qubits | Linear fit M(n) | Linear error | Power error |
|---|---|---:|---:|---:|---:|
| bosehubbard | U-10, gray, 8 | 6–3000 | 96.686 n | 0.0135 | 0.0512 |
| fermihubbard | U-4, jw | 4–2000 | 3.5064 n | 0.00166 | 0.0101 |
| heisenberg | h-1 | 2–1000 | 3.9618 n | 0.00959 | 0.0361 |
| tfim | h-1 | 2–1000 | 1.9883 n | 0.00587 | 0.0221 |

Fermi–Hubbard has 4,896 complete encoding triplets with equal counts across 4,896 matched keys.

The spin and Fermi–Hubbard caps use at most six neighbors, with one qubit per spin and two qubits per Fermi–Hubbard site. The listed Fermi–Hubbard cap assumes full Jordan–Wigner, Bravyi–Kitaev, or parity encoding.

Bose–Hubbard has a linear structural bound at fixed cutoff and encoding on bounded-degree lattices. Its prefactor depends on the local Pauli expansion.

These results describe reported output term counts. Runtime benchmarking requires the algorithm's input representation and separate measurements.
