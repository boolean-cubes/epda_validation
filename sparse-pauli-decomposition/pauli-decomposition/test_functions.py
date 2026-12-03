# WARNING: AI was used to generate parts of this file.
#          AI haters beware!

import pytest
import numpy as np
from main import parse_ops_str, bsf_to_psd, hamlib_hamiltonian_to_bsf
from qiskit.quantum_info import SparsePauliOp

# parse_ops_str tests #
@pytest.mark.parametrize("ops_str, expected", [
    ("", (0, 0)),
    ("X0", (1, 0)),
    ("Z0", (0, 1)),
    ("Y0", (1, 1)),
    ("X1", (2, 0)),
    ("Z2", (0, 4)),
    ("Y3", (8, 8)),
    ("X0 X1", (3, 0)),
    ("Z0 Z1", (0, 3)),
    ("Y0 Y1", (3, 3)),
    ("X0 Z1", (1, 2)),
    ("X0 Y1 Z2", (3, 6)),
    ("Y0 X1 Z2", (3, 5)),
    ("X0 Y2 Z4", (5, 20)),
    ("X0 Y1 Z2 X3", (11, 6)),
    ("X10", (1024, 0)),
    ("Z10", (0, 1024)),
    ("Y10", (1024, 1024)),
    ("X13", (8192, 0)),
    ("Z15", (0, 32768)),
    ("Y20", (1048576, 1048576)),
    ("X1 X10 X13", (9218, 0)),
    ("Z2 Y1 X0", (3, 6)),
    ("Y1 Z2 X0", (3, 6)),
    ("X13 X1 X10", (9218, 0)),
    ("X0 X0", (1, 0)),
    ("Z3 Z3 Z3", (0, 8)),
    ("Y2 Y2", (4, 4)),
    ("X100", (1 << 100, 0)),
    ("Y64 Z65", (1 << 64, (1 << 64) | (1 << 65))),
    ("X0 Z5", (1, 32)),
    ("Z0 X5", (32, 1)),
])
def test_parse_ops_str(ops_str, expected):
    assert parse_ops_str(ops_str) == expected

@pytest.mark.parametrize("ops_str", ["A0", "x0", "X0 Q1", "I0"])
def test_unknown_operator_raises(ops_str):
    with pytest.raises(ValueError):
        parse_ops_str(ops_str)

# bsf_to_psd tests #
def assert_pauli_ops_equal(actual, expected):
    actual_dict = {}
    expected_dict = {}

    for label, coeff in zip(actual.paulis.to_labels(), actual.coeffs):
        actual_dict[label] = actual_dict.get(label, 0j) + coeff

    for label, coeff in zip(expected.paulis.to_labels(), expected.coeffs):
        expected_dict[label] = expected_dict.get(label, 0j) + coeff

    assert actual_dict.keys() == expected_dict.keys()

    for label in actual_dict:
        assert np.isclose(actual_dict[label], expected_dict[label])

@pytest.mark.parametrize("bsf, num_qubits, expected", [
    ({(0, 0): 1}, 3, {"III": 1}),
    ({(1, 0): 1}, 3, {"IIX": 1}),
    ({(2, 0): 1}, 3, {"IXI": 1}),
    ({(4, 0): 1}, 3, {"XII": 1}),
    ({(0, 1): 1}, 3, {"IIZ": 1}),
    ({(0, 2): 1}, 3, {"IZI": 1}),
    ({(0, 4): 1}, 3, {"ZII": 1}),
    ({(1, 1): 1}, 3, {"IIY": 1}),

    ({(1, 2): 1}, 3, {"IZX": 1}),
    ({(3, 0): 1}, 3, {"IXX": 1}),
    ({(0, 3): 1}, 3, {"IZZ": 1}),
    ({(3, 3): 1}, 3, {"IYY": 1}),
    ({(7, 7): 1}, 3, {"YYY": 1}),
    ({(11, 6): 1}, 4, {"XZYX": 1}),

     ({(1, 0): 1}, 5, {"IIIIX": 1}),
    ({(0, 1): 1}, 5, {"IIIIZ": 1}),
    ({(2, 2): 1}, 6, {"IIIIYI": 1}),
    ({(0, 0): 1}, 5, {"IIIII": 1}),
    ({(1, 0): 1}, 1, {"X": 1}),
    ({(0, 1): 1}, 1, {"Z": 1}),
    ({(1, 1): 1}, 1, {"Y": 1}),
    ({(0, 0): 1}, 1, {"I": 1}),
    ({(1 << 10, 1 << 11): 1}, 12, {"ZXIIIIIIIIII": 1}),
    ({(1 | 8, 0): 1}, 4, {"XIIX": 1}),
    ({(8, 1): 1}, 4, {"XIIZ": 1}),

    ({
        (1, 0): -1,
        (2, 0): -1,
        (4, 0): -1,
    }, 3, {
        "IIX": -1,
        "IXI": -1,
        "XII": -1,
    }),
    ({
        (0, 1): 1.5,
        (1, 0): -0.7,
        (3, 3): 2.3,
    }, 3, {
        "IIZ": 1.5,
        "IIX": -0.7,
        "IYY": 2.3,
    }),
    ({
        (1, 0): 1 + 2j,
        (2, 1): 3 - 4j,
        (4, 4): -2j,
    }, 3, {
        "IIX": 1 + 2j,
        "IXZ": 3 - 4j,
        "YII": -2j,
    }),
])
def test_bsf_to_psd(bsf, num_qubits, expected):
    result = bsf_to_psd(bsf, num_qubits)

    expected_op = SparsePauliOp(
        list(expected.keys()),
        coeffs=list(expected.values())
    )

    assert result.num_qubits == num_qubits
    assert_pauli_ops_equal(result, expected_op)

@pytest.mark.parametrize("qubit_idx, pauli, num_qubits", [
    (10, "X", 11),
    (10, "Z", 11),
    (10, "Y", 11),
    (13, "X", 14),
    (15, "Y", 16),
])
def test_bsf_to_psd_large_indices(qubit_idx, pauli, num_qubits):
    mask = 1 << qubit_idx

    x = mask if pauli in ("X", "Y") else 0
    z = mask if pauli in ("Z", "Y") else 0

    result = bsf_to_psd({(x, z): 1}, num_qubits)

    expected_label = (
        "I" * (num_qubits - qubit_idx - 1)
        + pauli
        + "I" * qubit_idx
    )

    expected = SparsePauliOp(expected_label, coeffs=[1])

    assert_pauli_ops_equal(result, expected)

def test_y_has_correct_phase():
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    assert np.allclose(bsf_to_psd({(1, 1): 1}, 1).to_matrix(), Y)

# parse_ops_str and bsf_to_psd combination tests #
def build_expected(label_coeffs: dict[str, complex]) -> SparsePauliOp:
    return SparsePauliOp.from_list(list(label_coeffs.items()))

@pytest.mark.parametrize("ops_str, expected_label", [
    ("X0", "IIX"),
    ("Z2", "ZII"),
    ("X0 Z1", "IZX"),
    ("Z0 X1", "IXZ"),
    ("X0 Y1 Z2", "ZYX"),
    ("Y2 X0", "YIX"),
    ("", "III"),
])
def test_parse_then_convert_roundtrip(ops_str, expected_label):
    x, z = parse_ops_str(ops_str)
    actual = bsf_to_psd({(x, z): 1}, 3)
    assert_pauli_ops_equal(actual, build_expected({expected_label: 1}))

# hamlib_hamiltonian_to_bsf tests #
def as_tuples(terms):
    return [(t.x, t.z, t.alpha) for t in terms]

@pytest.mark.parametrize(
    "text, expected",
    [
        ("(1+0j) [X0]", (1, 0)),
        ("(1+0j) [Z0]", (0, 1)),
        ("(1+0j) [Y0]", (1, 1)),
        ("(1+0j) [X2]", (4, 0)),
        ("(1+0j) [Z2]", (0, 4)),
        ("(1+0j) [Y2]", (4, 4)),
    ],
)
def test_single_pauli(text, expected):
    terms = hamlib_hamiltonian_to_bsf(text, num_qubits=3)
    assert as_tuples(terms) == [(*expected, 1 + 0j)]

@pytest.mark.parametrize(
    "text, expected",
    [
        ("(1+0j) [X0 Z1]", (1, 2)),
        ("(1+0j) [Z0 X1]", (2, 1)),
        ("(1+0j) [X0 Y1 Z2 X3]", (11, 6)),
        ("(1+0j) [X0 Y1 Z2]", (3, 6)),
        ("(1+0j) [Z2 Y1 X0]", (3, 6)),
        ("(1+0j) [X0 Z3]", (1, 8)),
    ],
)
def test_multi_qubit_terms(text, expected):
    terms = hamlib_hamiltonian_to_bsf(text, num_qubits=4)
    assert as_tuples(terms) == [(*expected, 1 + 0j)]

def test_multi_digit_qubit_index():
    terms = hamlib_hamiltonian_to_bsf("(1+0j) [X10 Z11]", num_qubits=12)
    assert as_tuples(terms) == [(1 << 10, 1 << 11, 1 + 0j)]

def test_identity_term():
    terms = hamlib_hamiltonian_to_bsf("(2.5+0j) []", num_qubits=3)
    assert as_tuples(terms) == [(0, 0, 2.5 + 0j)]

@pytest.mark.parametrize(
    "coef_str, expected",
    [
        ("1+2j", 1 + 2j),
        ("3-4j", 3 - 4j),
        ("-0-2j", complex(-0.0, -2.0)),
        ("0.5", 0.5 + 0j),            
        ("-0.25+0j", -0.25 + 0j),
        ("1e-3+0j", 1e-3 + 0j),       
        ("1.5e+2-2.5e-1j", 150 - 0.25j),
    ],
)
def test_coefficient_parsing(coef_str, expected):
    terms = hamlib_hamiltonian_to_bsf(f"({coef_str}) [X0]", num_qubits=1)
    assert len(terms) == 1
    assert terms[0].alpha == pytest.approx(expected)
