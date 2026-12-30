# HamLib chemistry validation

Cached chemistry metadata contain 33 directories with 3,678 rows (0 invalid, 0 duplicate, 0 zero-term). Regrouping produced 185 controlled or reference series.

## Electronic encoding-triplet audit

Match BK, JW, and parity by file and dataset variant; retain JW for identical triplets.

| Directory | Encoded rows | Identical triplets | Missing encoding | Count mismatch | Unmatched rows |
|---|---:|---:|---:|---:|---:|
| electronic/bond_breaking | 297 | 99 | 0 | 0 | 0 |
| electronic/hydrogen_data | 1,257 | 377 | 0 | 42 | 0 |
| electronic/standard | 270 | 90 | 0 | 0 | 0 |
| electronic/transition_metals | 165 | 55 | 0 | 0 | 0 |

Note: the 42 `electronic/hydrogen_data` count mismatches are small differences (e.g., 8–32 terms) where `parity` differs slightly from matching `BK` and `JW` counts, and are omitted from the strictly matched triplet table below. All 17 points of the primary `hydrogen_linear_R1.0_sto6g_jw` series are complete identical triplets.

## Controlled linear hydrogen series (STO-6G, JW)

Regrouping across directories surfaces **16** controlled linear hydrogen series (`R0.5`–`R2.0`), each with strictly 1 instance per qubit count.

| Series | Role | Sizes | Qubits | Fitted b [LOO range] | Fixed n⁴ coeff | Fixed tail RMSE | Log R² | `one_norm` exp |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `hydrogen_linear_R0.5_sto6g_jw` | variant | 14 | 4–72 | 3.956 [3.944, 4.015] | 0.0461 | 0.0055 | 0.99997 | 2.16 |
| `hydrogen_linear_R0.6_sto6g_jw` | variant | 14 | 4–72 | 3.956 [3.944, 4.015] | 0.0461 | 0.0051 | 0.99997 | 2.18 |
| `hydrogen_linear_R0.7_sto6g_jw` | variant | 14 | 4–72 | 3.956 [3.944, 4.015] | 0.04611 | 0.0048 | 0.99997 | 2.19 |
| `hydrogen_linear_R0.8_sto6g_jw` | variant | 13 | 4–72 | 3.956 [3.944, 4.016] | 0.04617 | 0.0067 | 0.99997 | 2.18 |
| `hydrogen_linear_R0.9_sto6g_jw` | variant | 13 | 4–72 | 3.956 [3.943, 4.015] | 0.0462 | 0.0075 | 0.99997 | 2.18 |
| `hydrogen_linear_R1.0_sto6g_jw` | primary | 17 | 4–120 | 3.971 [3.963, 4.015] | 0.0461 | 0.0006 | 0.99997 | 2.18 |
| `hydrogen_linear_R1.1_sto6g_jw` | variant | 13 | 4–72 | 3.956 [3.944, 4.015] | 0.04618 | 0.0072 | 0.99997 | 2.16 |
| `hydrogen_linear_R1.2_sto6g_jw` | variant | 13 | 4–72 | 3.956 [3.944, 4.015] | 0.04618 | 0.0072 | 0.99997 | 2.16 |
| `hydrogen_linear_R1.3_sto6g_jw` | variant | 13 | 4–72 | 3.956 [3.944, 4.015] | 0.04618 | 0.0071 | 0.99997 | 2.16 |
| `hydrogen_linear_R1.4_sto6g_jw` | variant | 14 | 4–72 | 3.956 [3.944, 4.015] | 0.0461 | 0.0051 | 0.99997 | 2.17 |
| `hydrogen_linear_R1.5_sto6g_jw` | variant | 14 | 4–72 | 3.956 [3.944, 4.015] | 0.0461 | 0.0051 | 0.99997 | 2.17 |
| `hydrogen_linear_R1.6_sto6g_jw` | variant | 14 | 4–72 | 3.956 [3.944, 4.015] | 0.0461 | 0.0051 | 0.99997 | 2.17 |
| `hydrogen_linear_R1.7_sto6g_jw` | variant | 13 | 4–72 | 3.956 [3.944, 4.015] | 0.04617 | 0.0069 | 0.99997 | 2.18 |
| `hydrogen_linear_R1.8_sto6g_jw` | variant | 14 | 4–72 | 3.956 [3.944, 4.015] | 0.0461 | 0.0051 | 0.99997 | 2.18 |
| `hydrogen_linear_R1.9_sto6g_jw` | variant | 12 | 4–72 | 3.956 [3.943, 4.015] | 0.04627 | 0.0102 | 0.99997 | 2.18 |
| `hydrogen_linear_R2.0_sto6g_jw` | variant | 13 | 4–72 | 3.956 [3.944, 4.015] | 0.04618 | 0.0075 | 0.99997 | 2.18 |

### Other hydrogen geometries (`ring`, `sheet`, `pyramid`)

Found 48 four-size cluster series (`n = 20–32`, `R0.5`–`R2.0`, 16 series per motif). These remain tagged `cross_geometry` (descriptive only, below the 6-size screening threshold).

## Heterogeneous electronic pools (not primary scaling families)

Both `electronic/standard` and `electronic/transition_metals` have only **5 sizes per individual molecule** and mix multiple molecules/symmetries/active spaces at shared qubit counts.

| Pool | Molecules (rows) | Qubit sizes | Status | Fitted power b | Log R² | Tail RMSE (3 largest) |
|---|---:|---:|---|---:|---:|---:|
| `electronic_standard_jw` | 90 | 18 | heterogeneous_pool | 3.78 | 0.984 | 0.289 |
| `electronic_transition_metals_jw` | 55 | 18 | heterogeneous_pool | 3.29 | 0.966 | 0.113 |

One- and two-body electronic Hamiltonians have an O(n⁴) structural upper bound in full one-qubit-per-spin-orbital encodings (JW, BK, and parity are CNOT-basis transforms that preserve both total Pauli support M and the Pauli-X degeneracy multiset).

## Vibrational coverage (two scaling axes)

Identified 501 energy Hamiltonians, 1,188 dipole operators (excluded from Hamiltonian scaling), and 0 unclassified rows.

### Axis A — Fixed molecule & mode count, varying local cutoff `d`

- **`gray` / `stdbinary` (`optional_negative_control`)**: 71 series (3–5 sizes each). Because $n = M_\text{modes} \log_2 d$, polynomial growth in $d$ becomes **exponential in $n$**: median effective log-log slope **7.85** (max **8.78**), median exponential rate **0.674** per qubit.
- **`unary` (`vibrational_poly_cutoff`)**: 36 series (3–5 sizes each). Median effective log-log slope **3.20** (polynomial in $n$).

| Steepest `optional_negative_control` series | Sizes | Qubits | Terms | Eff. log-log slope | Eff. exp rate |
|---|---:|---:|---:|---:|---:|
| `vib_hc3h2cn_gray_modes_18` | 5 | 36–72 | 115,563–50,677,232 | 8.78 | 0.169 |
| `vib_hc3h2cn_stdbinary_modes_18` | 5 | 36–72 | 115,563–50,677,232 | 8.78 | 0.169 |
| `vib_allene_gray_modes_15` | 5 | 30–60 | 36,520–15,653,329 | 8.74 | 0.202 |
| `vib_allene_stdbinary_modes_15` | 5 | 30–60 | 36,520–15,653,329 | 8.74 | 0.202 |
| `vib_c2h4o_ethylene_oxide_gray_modes_15` | 5 | 30–60 | 28,336–11,864,681 | 8.71 | 0.201 |

### Axis B — Uniform cutoff `d` across molecules (varying mode count)

Found **9** cross-molecule pools (`gray`, `stdbinary`, `unary` at `d = 4, 8, 16`), each spanning 6 qubit sizes. All 9 have multiple molecules at shared qubit counts and are non-monotonic across molecules (excluded as `heterogeneous_reference`).

| Pool | Rows | Qubit sizes | Qubits | Monotonic? | Eff. log-log slope | Log R² |
|---|---:|---:|---:|---|---:|---:|
| `vib_uniform_d16_gray` | 30 | 6 | 12–72 | No | 4.03 | 0.961 |
| `vib_uniform_d16_stdbinary` | 29 | 6 | 12–72 | No | 4.03 | 0.961 |
| `vib_uniform_d16_unary` | 30 | 6 | 48–288 | No | 3.95 | 0.958 |
| `vib_uniform_d4_gray` | 30 | 6 | 6–36 | No | 3.51 | 0.936 |
| `vib_uniform_d4_stdbinary` | 29 | 6 | 6–36 | No | 3.51 | 0.936 |
| `vib_uniform_d4_unary` | 30 | 6 | 12–72 | No | 3.59 | 0.944 |
| `vib_uniform_d8_gray` | 30 | 6 | 9–54 | No | 3.86 | 0.958 |
| `vib_uniform_d8_stdbinary` | 29 | 6 | 9–54 | No | 3.86 | 0.958 |
| `vib_uniform_d8_unary` | 30 | 6 | 24–144 | No | 3.81 | 0.956 |
