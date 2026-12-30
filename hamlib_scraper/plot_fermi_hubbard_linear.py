"""Make a slide-ready linear scaling plot for 1D Fermi–Hubbard."""

import argparse
from pathlib import Path

from plot_standard_quartic import METADATA_ROOT, load_group_series, save_scaling_plot

GROUP_ID = "fermihubbard_1d_pbc_U4_jw"
SUBTITLE = (
    r"HamLib Fermi–Hubbard  •  Periodic 1D, $U/t=4$, Jordan–Wigner  •  "
    r"Theoretical upper bound  $O(n)$"
)
QUBIT_TICKS = [4, 10, 25, 50, 100, 250, 500, 1_000, 2_000]
TERM_TICKS = [10, 30, 100, 300, 1_000, 3_000, 10_000]


def plot(metadata_root, output_dir):
    qubits, terms = load_group_series(metadata_root, GROUP_ID)
    save_scaling_plot(
        qubits, terms, output_dir / "fermi-hubbard-linear",
        exponent=1, fit_name="Linear fit", subtitle=SUBTITLE,
        qubit_ticks=QUBIT_TICKS, term_ticks=TERM_TICKS,
        point_label="1D periodic chain (1 instance per $n$)",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-root", type=Path, default=METADATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    args = parser.parse_args()
    plot(args.metadata_root, args.output_dir)
