from pauli_decomposition import PauliTerm, SparsePauliOracle, pauli_decompose, compare_decompositions
from qiskit.quantum_info import SparsePauliOp
from scipy.sparse.linalg import eigsh

import sys
import h5py
import re
import os

def parse_ops_str(ops_str: str) -> tuple[int, int]:
    x = 0
    z = 0
    if ops_str != '':
        ops_str_arr = ops_str.split(" ")
        for elem in ops_str_arr:
            pauli_str = elem[0]
            qubit_num = elem[1]
            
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
        return (x, z)
    else:
        return (0, 0)

# TODO: Recover the pauli string decomposition from the recovered 
#       binary simplectic form decomposition returned by the algorithm.
#       This in turn will allow us to reconstruct the recovered decompositions
#       matrix and get its minimum energy eigenvalue then its energy error by extension. 
#       The energy lost by missing terms in a decomposition is an interesting area of research.
# def bsf_to_psd(bsf_terms):
    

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
            # This is the start of calculating energy error (DO NOT CHANGE)
            if residual_check_passed and comparison["missing"] > 0:
                matrix = operator.to_matrix(sparse=True)
                eigenvalues, eigenvectors = eigsh(matrix, k=k, which="SA")
                ground_energy = eigenvalues[0]
                print(ground_energy)
            if residual_check_passed:
                break
    
if __name__ == "__main__":
    main()
