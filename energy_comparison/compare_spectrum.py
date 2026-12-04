import numpy as np
import matplotlib.pyplot as plt 
from scipy.linalg import expm
from pathlib import Path

# path stuff
script_dir = Path(__file__).resolve().parent
out_path = script_dir / "figs"
out_path.parent.mkdir(parents=True, exist_ok=True)

mat = np.diag([0,.1,.3,1])

vec = np.array([1.0,1.0,1.0,1.0])
#normalize
vec /= np.linalg.norm(vec)
dt = .1
times = np.arange(0, 100*np.pi, dt)
N = len(times)
exp_vals = []
for t in times:
    exp_mat = expm(-1j*mat*t)
    exp_val = vec.T@exp_mat@vec
    exp_vals.append(exp_val)

exp_vals=np.array(exp_vals)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
ax1.plot(times, exp_vals.real, label="Re⟨ψ|U(t)|ψ⟩")
ax1.plot(times, exp_vals.imag, label="Im⟨ψ|U(t)|ψ⟩")
ax1.set_title("Time-Domain Signal of Hamiltonian (⟨ψ|exp(-iHt)|ψ⟩)")
ax1.set_xlabel("Time (t)")
ax1.set_ylabel("Expectation Value")
ax1.legend()

#fourier transform
# window = np.hanning(N) # make a smooth window for data
windowed_signal = exp_vals #* window
n_fft = len(times) 
fft_vals = np.fft.fft(windowed_signal, n=n_fft)
fft_vals = np.fft.fft(exp_vals)
freqs = 2 * np.pi * np.fft.fftfreq(len(times), d=dt)
freqs_shifted = np.fft.fftshift(-freqs)
spectrum = np.fft.fftshift(np.abs(fft_vals)) / len(times)

ax2.plot(freqs_shifted, spectrum)
ax2.set_xlim(-.25, 1.25)  # Zoom in
for eig in np.diag(mat):
    ax2.axvline(eig, color="r", linestyle="--", alpha=0.5, label=f"E = {eig}" if eig == 0.01 else "")
ax2.set_title("Frequency / Energy Spectrum")
ax2.set_xlabel("Energy (ω)")
ax2.set_ylabel("Amplitude")

plt.tight_layout()
plt.savefig(out_path / 'test.png')
plt.savefig(out_path / 'test.pdf')
plt.close(fig)