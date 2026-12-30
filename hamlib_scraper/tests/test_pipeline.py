"""Unit and integration tests for the unified hamlib_scraper pipeline."""

import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

SCRAPER_DIR = Path(__file__).resolve().parent.parent
if str(SCRAPER_DIR) not in sys.path:
    sys.path.insert(0, str(SCRAPER_DIR))

from condensedmatter import boundary_corrected_linear_holdout
from export_benchmarks import CURATED_VARIANT_IDS, export_benchmarks
from fit_scaling import analyze, assess, summarize_sizes
from grouping import CONTROLLED_ROLES, Instance, load_all_groups

METADATA_ROOT = SCRAPER_DIR / "metadata"


def _make_points(sizes, terms, norms=None):
    records = [
        Instance(
            qubits=int(n),
            terms=int(m),
            one_norm=float(norms[i]) if norms is not None else float(m),
            file="synthetic.hdf5",
            dataset=f"/n{n}",
            csv_path="synthetic.csv",
        )
        for i, (n, m) in enumerate(zip(sizes, terms))
    ]
    return summarize_sizes(records)


class TestFittingAndClassification(unittest.TestCase):
    def test_exact_linear_series(self):
        n = np.array([4, 8, 16, 32, 64, 128, 256, 512])
        m = 3 * n
        res = assess(_make_points(n, m), expected_exponent=1)
        self.assertEqual(res["status"], "verified_polynomial")
        self.assertAlmostEqual(res["fitted_power_exponent"], 1.0, places=5)
        self.assertTrue(res["is_monotonic"])
        self.assertEqual(res["tail_qubits"], [128, 256, 512])
        fixed = next(f for f in res["fits"] if f["model"] == "fixed linear")
        self.assertAlmostEqual(fixed["tail_log_rmse"], 0.0, places=8)

    def test_exact_quartic_series(self):
        n = np.array([4, 8, 12, 16, 20, 24, 32, 40, 48])
        m = np.round(0.05 * n ** 4).astype(int)
        res = assess(_make_points(n, m), expected_exponent=4)
        self.assertEqual(res["status"], "verified_polynomial")
        self.assertAlmostEqual(res["fitted_power_exponent"], 4.0, delta=0.02)
        fixed = next(f for f in res["fits"] if f["model"] == "fixed quartic")
        self.assertLess(fixed["tail_log_rmse"], 0.01)

    def test_exponential_series_flagged_superpolynomial(self):
        n = np.array([4, 6, 8, 10, 12, 14, 16, 18, 20])
        m = np.round(10 * np.exp(0.5 * n)).astype(int)
        res = assess(_make_points(n, m))
        self.assertEqual(res["status"], "superpolynomial_candidate")
        self.assertEqual(res["selected"]["model"], "exponential")

    def test_noisy_series_flagged_poor_fit(self):
        n = np.array([4, 8, 12, 16, 20, 24, 28, 32, 36])
        m = np.array([100, 50000, 20, 90000, 15, 40000, 30, 80000, 25])
        res = assess(_make_points(n, m))
        self.assertEqual(res["status"], "poor_fit")
        self.assertFalse(res["is_monotonic"])

    def test_boundary_corrected_linear_beats_pure_linear_on_3d_nonpbc(self):
        # 3D open cubic lattice: L^3 sites, 3*L^2*(L-1) edges => 3n - 3n^(2/3)
        L = np.array([3, 4, 5, 6, 7, 8, 9, 10])
        n = L ** 3
        m = 3 * L ** 2 * (L - 1) + n  # edges + onsite field
        bc = boundary_corrected_linear_holdout(n, m, dimension=3)
        self.assertIsNotNone(bc)
        self.assertLess(bc["boundary_holdout_log_rmse"], 1e-6)
        self.assertGreater(bc["pure_linear_holdout_log_rmse"], bc["boundary_holdout_log_rmse"])

    def test_short_series_is_descriptive_only(self):
        res = assess(_make_points([6, 7, 9, 10, 12], [216, 565, 2802, 6988, 36903]), role="optional_negative_control")
        self.assertEqual(res["status"], "descriptive_only")
        self.assertGreater(res["effective_log_slope"], 6.0)
        self.assertGreater(res["effective_exp_rate"], 0.5)


@unittest.skipUnless(METADATA_ROOT.is_dir(), "Cached metadata directory missing")
class TestCachedMetadataIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grouped = load_all_groups(METADATA_ROOT)

    def test_all_controlled_groups_are_unique_per_qubit_count(self):
        for g in self.grouped.groups:
            if g.role in CONTROLLED_ROLES:
                self.assertTrue(g.is_unique_per_n, f"{g.group_id} has duplicate nqubits")

    def test_primary_and_curated_variant_counts(self):
        primary = [g for g in self.grouped.groups if g.role == "primary"]
        self.assertEqual(len(primary), 11)
        all_ids = {g.group_id for g in self.grouped.groups}
        self.assertTrue(CURATED_VARIANT_IDS.issubset(all_ids))

    def test_deduplication_collapsed_pseudo_replicates(self):
        cm_models = self.grouped.audit["condensedmatter"]["models"]
        self.assertEqual(cm_models["bosehubbard"]["unique_series"], 168)
        self.assertEqual(cm_models["fermihubbard"]["unique_series"], 56)
        self.assertEqual(cm_models["heisenberg"]["unique_series"], 52)
        self.assertEqual(cm_models["tfim"]["unique_series"], 52)
        self.assertEqual(cm_models["fermihubbard"]["bound_violations"], 0)
        self.assertEqual(cm_models["heisenberg"]["bound_violations"], 0)
        self.assertEqual(cm_models["tfim"]["bound_violations"], 0)

    def test_zero_coupling_tfim_kept_distinct(self):
        by_id = {g.group_id: g for g in self.grouped.groups}
        self.assertIn("tfim_1d_pbc_h0", by_id)
        self.assertIn("tfim_1d_pbc_h1", by_id)
        h0 = by_id["tfim_1d_pbc_h0"]
        h1 = by_id["tfim_1d_pbc_h1"]
        self.assertNotEqual(h0.records[0].terms, h1.records[0].terms)

    def test_exported_benchmark_instances_match_source_csvs_verbatim(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            analysis, grouped = analyze(METADATA_ROOT, out)
            fams, insts, excl = export_benchmarks(analysis, grouped, out)

            self.assertEqual(sum(f["role"] == "primary" for f in fams), 11)
            self.assertEqual(len(fams), 11 + len(CURATED_VARIANT_IDS))
            self.assertTrue(any(e["role"] == "optional_negative_control" for e in excl))
            self.assertTrue(any(e["role"] == "heterogeneous_reference" for e in excl))

            # Verify no duplicate (family_id, nqubits) and strict monotonic nqubits.
            by_fam = {}
            for row in insts:
                by_fam.setdefault(row["family_id"], []).append(row)
            for fid, rows in by_fam.items():
                ns = [r["nqubits"] for r in rows]
                self.assertEqual(ns, sorted(set(ns)), f"Non-monotonic or duplicate nqubits in {fid}")

            # Verify exact match against raw cached CSV for every instance row.
            cache = {}
            for row in insts:
                full_path = METADATA_ROOT / row["collection"] / row["csv_path"]
                if full_path not in cache:
                    with full_path.open(encoding="utf-8-sig", newline="") as f:
                        cache[full_path] = {
                            (r["File"].strip(), r["Dataset"].strip()): (
                                int(r["nqubits"]), int(r["terms"]), float(r["one_norm"])
                            )
                            for r in csv.DictReader(f)
                        }
                raw = cache[full_path][(row["file"], row["dataset"])]
                self.assertEqual(raw[0], row["nqubits"])
                self.assertEqual(raw[1], row["terms"])
                self.assertAlmostEqual(raw[2], row["one_norm"], places=9)


if __name__ == "__main__":
    unittest.main()
