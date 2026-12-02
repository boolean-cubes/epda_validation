# HamLib chemistry validation

Cached metadata contain 33 directories with 3,678 encoded records. 30 directories contain a single qubit size. Excluded 0 invalid and 0 duplicate rows. Retained 0 zero-term records for coverage.

H6 linear has 48 encoded records at 12 qubits with a median of 919 terms.

## Electronic scaling

Match BK, JW, and parity by file and dataset variant. For complete triplets with equal qubit and term counts, keep JW. The tail check trains on all smaller qubit sizes and holds out the three largest together. Fits minimize squared log error with equal weight per size. The fixed quartic fit estimates its prefactor from the training sizes. The tail is a retrospective extrapolation check on the available benchmark.

| Family | Encoded rows | Identical triplets | Missing encoding | Count mismatch | Unmatched rows | Same median curve |
|---|---:|---:|---:|---:|---:|---|
| electronic/standard | 270 | 90 | 0 | 0 | 0 | Yes |
| electronic/transition_metals | 165 | 55 | 0 | 0 | 0 | Yes |

### electronic/standard

90 matched representations across 18 positive sizes (4–78 qubits).

The maximum observed M/n⁴ was 0.1055 at 4 qubits. At 78 qubits the maximum M was 871,070, with M/n⁴ = 0.02353 and log₁₀(M/4ⁿ) = -41.02.

Omitting one molecule at a time gave exponents 4.375–4.557 over 18 fitted subsets using the power law with finite-size correction. This measures sensitivity to sample composition.

Held-out qubit sizes were 62, 68, 78.

| Model | Tail log RMSE | Predicted / observed median at largest n |
|---|---:|---:|
| fixed quartic | 0.289 | 1.11 |
| constant | 5.819 | 0.00209 |
| power law | 0.663 | 0.589 |
| power law with finite-size correction | 0.314 | 1.23 |
| exponential | 3.650 | 117 |
| stretched exponential | 1.537 | 7.31 |
| quasipolynomial | 0.440 | 1.66 |

### electronic/transition_metals

55 matched representations across 18 positive sizes (26–120 qubits).

The maximum observed M/n⁴ was 0.07648 at 70 qubits. At 120 qubits the maximum M was 4,559,059, with M/n⁴ = 0.02199 and log₁₀(M/4ⁿ) = -65.59.

Omitting one molecule at a time gave exponents 3.248–3.655 over 11 fitted subsets using the power law. This measures sensitivity to sample composition.

Held-out qubit sizes were 88, 90, 120.

| Model | Tail log RMSE | Predicted / observed median at largest n |
|---|---:|---:|
| fixed quartic | 0.590 | 2.01 |
| constant | 2.690 | 0.0362 |
| power law | 0.113 | 0.978 |
| power law with finite-size correction | 0.115 | 1.03 |
| exponential | 0.726 | 3.26 |
| stretched exponential | 0.349 | 1.7 |

### Linear hydrogen series at R1.0, STO-6G

17 matched representations across 17 positive sizes (4–120 qubits).

The maximum observed M/n⁴ was 0.05859 at 4 qubits. At 120 qubits the maximum M was 9,560,419, with M/n⁴ = 0.04611 and log₁₀(M/4ⁿ) = -65.27.

Held-out qubit sizes were 80, 100, 120.

| Model | Tail log RMSE | Predicted / observed median at largest n |
|---|---:|---:|
| fixed quartic | 0.001 | 1 |
| constant | 5.464 | 0.00201 |
| power law | 0.060 | 0.934 |
| power law with finite-size correction | 0.048 | 1.06 |
| exponential | 4.639 | 620 |
| stretched exponential | 2.212 | 19.1 |
| quasipolynomial | 0.089 | 1.13 |

The matched hydrogen series holds geometry type, spacing label, basis, and encoding fixed across chain lengths.

The one- and two-body electronic Hamiltonians have an O(n⁴) structural upper bound in full one-qubit-per-spin-orbital encodings. O(n⁴) fermionic monomials each produce at most 16 Pauli strings under Jordan–Wigner. Full Bravyi–Kitaev and parity preserve the support size under a Clifford change of basis. The unconstrained fitted exponent describes the sampled range. The sample maximum and normalized counts characterize observed benchmark cases.

## Vibrational coverage

Identified 501 energy Hamiltonians, 1,188 dipole operators, and 0 unclassified rows.

Grouping by molecule, encoding, and retained mode count or separate d-level labeling gives 107 energy series (8 with 3 sizes, 18 with 4 sizes, 81 with 5 sizes). 0 meet the six-size screen minimum. Scaling within a controlled vibrational series remains unresolved.
