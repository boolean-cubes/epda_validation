from pauli_decomposition import PauliTerm, SparsePauliOracle, Label, pauli_decompose, compare_decompositions
from qiskit.quantum_info import SparsePauliOp, PauliList
from scipy.sparse.linalg import eigsh, expm_multiply

import numpy as np
import sys
import h5py
import re
import os
import matplotlib.pyplot as plt

def compare_time_evolution(
    original,
    recovered,
    T_final,
    dt,
    vec
):
    vec = np.asarray(vec, dtype=complex)

    if original.shape != recovered.shape:
        raise ValueError("Hamiltonians must have matching dimensions")

    if original.shape[0] != len(vec):
        raise ValueError("State vector dimension mismatch")

    norm = np.linalg.norm(vec)

    if norm == 0:
        raise ValueError("Initial state must be non-zero")

    vec = vec / norm

    times = np.arange(0, T_final, dt)

    states_original = expm_multiply(
        -1j * original,
        vec,
        start=0,
        stop=times[-1],
        num=len(times),
        endpoint=True
    )

    states_recovered = expm_multiply(
        -1j * recovered,
        vec,
        start=0,
        stop=times[-1],
        num=len(times),
        endpoint=True
    )

    overlaps = np.einsum(
        'ti,ti->t',
        states_original.conj(),
        states_recovered
    )

    fidelity = np.abs(overlaps)**2

    return fidelity, times

def parse_ops_str(ops_str: str) -> tuple[int, int]:
    x = 0
    z = 0
    if ops_str != '':
        ops_str_arr = ops_str.split(" ")
        for elem in ops_str_arr:
            pauli_str = elem[0]
            qubit_num = elem[1:]
            
            if pauli_str == 'X':
                mask = 1 << int(qubit_num)
                x = x | mask
            elif pauli_str == 'Z':
                mask = 1 << int(qubit_num)
                z = z | mask
            elif pauli_str == 'Y':
                mask = 1 << int(qubit_num)
                x = x | mask
                z = z | mask
            else:
                raise ValueError(f"The pauli must be one of X, Y or Z, got {pauli_str}")
        return (x, z)
    else:
        return (0, 0)

def bsf_to_psd(bsf_terms: dict[Label, complex], num_qubits: int) -> SparsePauliOp:
    x_terms = []
    z_terms = []
    coeffs = []
    for pauli_term in bsf_terms:
        x_bit_str = format(pauli_term[0], f"0{num_qubits}b")
        z_bit_str = format(pauli_term[1], f"0{num_qubits}b")

        x_bit_arr = list(x_bit_str)[::-1]
        x_bit_arr = [int(x) for x in x_bit_arr]
        x_terms.append(x_bit_arr)

        z_bit_arr = list(z_bit_str)[::-1]
        z_bit_arr = [int(z) for z in z_bit_arr]
        z_terms.append(z_bit_arr)

        coeff = bsf_terms.get(pauli_term, 0j)
        coeffs = np.append(coeffs, coeff)

    x_terms = np.array(x_terms, dtype=int)
    z_terms = np.array(z_terms, dtype=int)
    coeffs = np.array(coeffs, dtype=complex)
    paulis = PauliList.from_symplectic(z_terms, x_terms)
    return SparsePauliOp(paulis, coeffs=coeffs)

def hamlib_hamiltonian_to_spo(text: str, num_qubits: int):
    pauli_list = []
    
    pattern = r"\(([^)]+)\)\s*\[([^\]]*)\]"
    
    for match in re.finditer(pattern, text):
        coef_str = match.group(1)
        ops_str = match.group(2)  
        
        coef = complex(coef_str)
        
        pauli_array = ['I'] * num_qubits
        
        if ops_str.strip():
            ops = ops_str.strip().split()
            for op in ops:
                letter = op[0]
                idx = int(op[1:])   
                pauli_array[idx] = letter
                
        qiskit_string = "".join(pauli_array)[::-1]
        pauli_list.append((qiskit_string, coef))
        
    return SparsePauliOp.from_list(pauli_list)

def hamlib_hamiltonian_to_bsf(text: str, num_qubits: int) -> list[PauliTerm]:
    pauli_list = []
    
    pattern = r"\(([^)]+)\)\s*\[([^\]]*)\]"
    
    pauli_term_list = []
    for match in re.finditer(pattern, text):
        coef_str = match.group(1) 
        ops_str = match.group(2)   
        
        coef = complex(coef_str)

        x, z = parse_ops_str(ops_str)

        pauli_term_list.append(PauliTerm(x=x, z=z, alpha=coef))
        
    return pauli_term_list

def main():
    filename = ""
    for file in os.listdir("./data"):
        filename = os.fsdecode(file)
        filename_arr = filename.split(".")
        print(f"{filename_arr[0]} hamiltonian")
        filename = "./data/" + filename

        num_qubits = 0
        with h5py.File(filename, 'r') as f:
            first_instance = list(f.keys())[0]
            dataset = f[first_instance]
    
            num_qubits = int(dataset.attrs['nqubits'])
    
            raw_data = dataset[()]
    
            if isinstance(raw_data, bytes):
                text_data = raw_data.decode('utf-8')
            else:
                text_data = raw_data

        terms = hamlib_hamiltonian_to_bsf(text_data, num_qubits)

        oracle = SparsePauliOracle(num_qubits, terms)

        operator = hamlib_hamiltonian_to_spo(text_data, num_qubits)

        recovered = {}
        # TODO: set a reasonable upper bound for k to where the queries aren't ridiculous
        for k in range(2, 9):
            recovered, residual_check_passed = pauli_decompose(oracle, k=k, delta=1e-8)
            print(f"k={k}, queries={oracle.query_count}, success={residual_check_passed}") 
            comparison = compare_decompositions(oracle.alpha, recovered)
            print(comparison)
            if not residual_check_passed:
                matrix = operator.to_matrix(sparse=True)

                recovered_operator = bsf_to_psd(recovered, num_qubits)
                recovered_matrix = recovered_operator.to_matrix(sparse=True)

                rng = np.random.default_rng(42)

                vec = (rng.standard_normal(2**num_qubits) + 1j * rng.standard_normal(2**num_qubits))

                vec /= np.linalg.norm(vec)

                fidelity, times = compare_time_evolution(
                    matrix,
                    recovered_matrix,
                    T_final=10,
                    dt=0.01,
                    vec=vec
                )

                plt.plot(times, fidelity)

                plt.xlabel("Time")
                plt.ylabel("State Fidelity")
                plt.title(f"Recovered Hamiltonian Dynamics for {filename_arr[0]} k={k} (imperfect recovery)")

                plt.ylim(0, 1.05)
                plt.grid()
                plt.savefig(f"graphs/{filename_arr[0]}_k{k}_fail.png")
                plt.close()
            else:
                break
    
if __name__ == "__main__":
    main()
