import numpy as np
import matplotlib.pyplot as plt 
from scipy.linalg import expm
from pathlib import Path

# TODO: add eigenvector weights instead of input vec
def get_time_evo(mat, T_final, dt, vec = np.array([1.0,1.0,1.0,1.0])):
    vec = np.asarray(vec, dtype=complex)
    norm = np.linalg.norm(vec)
    if norm == 0:
        raise ValueError("vec must be non-zero")
    vec /= norm
    times = np.arange(0, T_final, dt)
    N = len(times)
    exp_vals = []
    for t in times:
        exp_mat = expm(-1j*mat*t)
        exp_val = vec.T@exp_mat@vec
        exp_vals.append(exp_val)
    exp_vals=np.array(exp_vals)

    return exp_vals, times

def plot_time_evo(exp_vals, times, ax = None):
    if ax is None:
        _, ax = plt.subplots()
    exp_vals = np.asarray(exp_vals)
    ax.plot(times, exp_vals.real, label="Re⟨ψ|U(t)|ψ⟩")
    ax.plot(times, exp_vals.imag, label="Im⟨ψ|U(t)|ψ⟩")
    ax.set_title("Time-Domain Signal of Hamiltonian (⟨ψ|exp(-iHt)|ψ⟩)")
    ax.set_xlabel("Time (t)")
    ax.set_ylabel("Expectation Value")
    ax.legend()
    return ax

def plot_energy_spectrum(exp_vals, times, ax = None):
    if ax is None:
        _, ax = plt.subplots()

    # fourier transform
    # window = np.hanning(N) # make a smooth window for data
    windowed_signal = exp_vals #* window
    n_fft = len(times) 
    fft_vals = np.fft.fft(windowed_signal, n=n_fft)
    fft_vals = np.fft.fft(exp_vals)
    freqs = 2 * np.pi * np.fft.fftfreq(len(times), d=dt)
    freqs_shifted = np.fft.fftshift(-freqs)
    spectrum = np.fft.fftshift(np.abs(fft_vals)) / len(times)

    ax.plot(freqs_shifted, spectrum)
    ax.set_title("Frequency-Domain Signal of Hamiltonian (⟨ψ|exp(-iHt)|ψ⟩)")
    ax.set_title("Frequency / Energy Spectrum")
    ax.set_xlabel("Energy (ω)")
    ax.set_ylabel("Amplitude")

# TODO: better specific eigenvalue comparisons
def compare_energies(H1, H2):
    H1_vals, _ = np.linalg.eig(H1)
    H2_vals, _ = np.linalg.eig(H2)
    avg_err = np.linalg.norm(H1_vals-H2_vals)/len(H1_vals)
    return avg_err

def plot_energies(H, ax=None):
    if ax is None:
        _, ax = plt.subplots()
    H_vals, _ = np.linalg.eig(H)
    for eig in H_vals.real:
        ax.axvline(eig, color="r", linestyle="--", alpha=0.5)
    return ax, H_vals

if __name__ == "__main__":
    # path stuff
    script_dir = Path(__file__).resolve().parent
    out_path = script_dir / "figs"
    out_path.mkdir(parents=True, exist_ok=True)


    mat = np.diag([0,.1,.3,1])

    T_final = 100*np.pi
    dt = .1
    exp_vals, times = get_time_evo(mat, T_final, dt)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
    plot_time_evo(exp_vals, times, ax = ax1)
    plot_energy_spectrum(exp_vals, times, ax= ax2)
    _, energies = plot_energies(mat, ax= ax2)
    ax2.set_xlim(-.25, 1.25)  # Zoom in
    plt.tight_layout()
    # plt.savefig(out_path / 'a.png')
    plt.savefig(out_path / 'a.pdf')
    plt.close(fig)

    print(f"Energies of mat: {energies}")
    
    mat2 = np.diag([0.01,.101,.31,9])
    print(f"Average energy difference: {compare_energies(mat, mat2)}")
    