import runpy
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

matplotlib.use("Agg")

# Ensure compare_spectrum.py can be imported when running pytest from any working directory
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import compare_spectrum as cs


@pytest.fixture(autouse=True)
def close_plots():
    """Prevent figure accumulation across tests."""
    yield
    plt.close("all")


class TestGetTimeEvo:
    def test_times_grid_and_output_shapes(self):
        mat = np.diag([0.0, 0.1, 0.3, 1.0])
        T_final = 1.0
        dt = 0.25

        exp_vals, times = cs.get_time_evo(mat, T_final, dt)

        expected_times = np.arange(0, T_final, dt)
        np.testing.assert_allclose(times, expected_times)
        assert exp_vals.shape == times.shape
        assert np.iscomplexobj(exp_vals)

    def test_zero_matrix_gives_unit_expectation(self):
        mat = np.zeros((4, 4), dtype=complex)
        exp_vals, _ = cs.get_time_evo(mat, T_final=2.0, dt=0.5)

        # U(t) = I for H = 0, and vec is normalized so <vec|I|vec> = 1
        np.testing.assert_allclose(exp_vals, np.ones_like(exp_vals), atol=1e-12)

    def test_analytical_expectation_for_uniform_superposition(self):
        # For normalized |psi> = (1/2)[1, 1, 1, 1]^T and diagonal H = diag(w_k),
        # <psi|exp(-iHt)|psi> = (1/4) * sum_k exp(-i * w_k * t)
        eigenvalues = np.array([0.0, 0.1, 0.3, 1.0])
        mat = np.diag(eigenvalues)
        times_expected = np.arange(0, 2.0, 0.2)

        exp_vals, times = cs.get_time_evo(mat, T_final=2.0, dt=0.2)

        analytical = np.mean(np.exp(-1j * eigenvalues[:, None] * times_expected[None, :]), axis=0)
        np.testing.assert_allclose(times, times_expected)
        np.testing.assert_allclose(exp_vals, analytical, atol=1e-12)

    def test_custom_vec_is_respected(self):
        mat = np.diag([0.0, 1.0, 2.0, 3.0])
        custom_vec = np.array([0.0, 0.0, 0.0, 1.0])

        exp_vals, times = cs.get_time_evo(mat, T_final=1.0, dt=0.1, vec=custom_vec)
        expected = np.exp(-1j * 3.0 * times)
        np.testing.assert_allclose(exp_vals, expected, atol=1e-12)




class TestCompareEnergies:
    def test_identical_matrices_return_zero(self):
        H = np.diag([0.0, 0.1, 0.3, 1.0])
        assert cs.compare_energies(H, H) == pytest.approx(0.0, abs=1e-14)

    def test_known_eigenvalue_difference(self):
        H1 = np.diag([1.0, 3.0])
        H2 = np.diag([2.0, 5.0])
        # Differences are [-1, -2], norm is sqrt(5), divided by len=2
        expected = np.linalg.norm(np.array([-1.0, -2.0])) / 2.0
        assert cs.compare_energies(H1, H2) == pytest.approx(expected, rel=1e-12)

    def test_symmetric_in_arguments_for_real_diagonal(self):
        H1 = np.diag([0.0, 0.1, 0.3, 1.0])
        H2 = np.diag([0.01, 0.101, 0.31, 9.0])
        assert cs.compare_energies(H1, H2) == pytest.approx(cs.compare_energies(H2, H1), rel=1e-12)


class TestPlottingFunctions:
    def test_plot_time_evo_creates_axes_and_labels(self):
        times = np.linspace(0, 5, 20)
        exp_vals = np.exp(-1j * 0.5 * times)

        ax = cs.plot_time_evo(exp_vals, times)

        assert ax is not None
        assert ax.get_xlabel() == "Time (t)"
        assert ax.get_ylabel() == "Expectation Value"
        assert "Time-Domain Signal" in ax.get_title()
        assert len(ax.get_lines()) == 2

    def test_plot_time_evo_uses_provided_axes(self):
        _, ax = plt.subplots()
        times = np.linspace(0, 2, 10)
        exp_vals = np.cos(times) - 1j * np.sin(times)

        returned_ax = cs.plot_time_evo(exp_vals, times, ax=ax)
        assert returned_ax is ax

    def test_plot_energy_spectrum_runs_when_dt_defined(self, monkeypatch):
        # plot_energy_spectrum currently relies on a module/global `dt`
        dt = 0.1
        monkeypatch.setattr(cs, "dt", dt, raising=False)

        times = np.arange(0, 10.0, dt)
        exp_vals = np.exp(-1j * 0.5 * times)

        _, ax = plt.subplots()
        cs.plot_energy_spectrum(exp_vals, times, ax=ax)

        assert ax.get_xlabel() == "Energy (ω)"
        assert ax.get_ylabel() == "Amplitude"
        assert len(ax.get_lines()) == 1

    def test_plot_energies_returns_axes_and_eigenvalues(self):
        H = np.diag([0.0, 0.5, 1.5])
        ax, vals = cs.plot_energies(H)

        assert ax is not None
        np.testing.assert_allclose(np.sort(vals.real), [0.0, 0.5, 1.5])
        # One vertical line drawn per eigenvalue
        assert len(ax.lines) == len(vals)


class TestMainScript:
    def test_main_generates_pdf_and_prints_summary(self, tmp_path, capsys):
        script_path = SRC_DIR / "compare_spectrum.py"
        fake_script = tmp_path / "compare_spectrum.py"
        fake_script.write_text(script_path.read_text())

        runpy.run_path(str(fake_script), run_name="__main__")

        assert (tmp_path / "figs" / "a.pdf").exists()
        captured = capsys.readouterr().out
        assert "Energies of mat:" in captured
        assert "Average energy difference:" in captured
