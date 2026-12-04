"""Independent analytic and release-entry checks, without paper experiments."""
import importlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class ReleaseTests(unittest.TestCase):
    def test_shared_penalty_matches_two_point_stationary_solution(self):
        from src.penalty_calibration import build_penalty_model, solve_penalty
        cost = np.array([[0., 1.], [1., 0.]])
        nominal = np.array([.75, .25])
        tau = 2.
        # Symmetry gives q[0]=1-p[0]; differentiating the scalar objective
        # on p[0]>1/2 gives p^2-(1+tau)p+tau*a[0]=0.
        p = (1 + tau - np.sqrt((1 + tau)**2 - 4*tau*nominal[0])) / 2
        model = build_penalty_model(cost, nominal, nominal[::-1])
        result = solve_penalty(model, [tau, tau])
        self.assertTrue(result["accepted"])
        divergence = float(np.sum(nominal * np.log(nominal / [p, 1-p])))
        optimum = 2*p-1 + 2*tau*divergence
        self.assertLessEqual(result["penalty_lower"], optimum + 1e-12)
        self.assertGreaterEqual(result["penalty_upper"], optimum - 1e-12)
        self.assertAlmostEqual(result["penalized_objective"], optimum, delta=2e-7)
        self.assertLessEqual(result["penalty_gap"], 2e-7)

    def test_output_guard_precedes_any_computation(self):
        entry = importlib.import_module("run_all")
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary)
            marker = destination / "keep.txt"
            marker.write_text("existing result")
            with patch.object(sys, "argv", ["run_all.py", "--action", "run", "--out", str(destination)]), \
                 patch.object(entry.subprocess, "run", side_effect=AssertionError("Run started")):
                with self.assertRaisesRegex(ValueError, "empty --out"):
                    entry.main()
            self.assertEqual(marker.read_text(), "existing result")

    def test_checks_reject_an_output_or_limit(self):
        for arguments in (("--out", "/tmp/unused"), ("--limit", "1")):
            result = subprocess.run([sys.executable, str(ROOT / "run_all.py"),
                                     "--action", "check", *arguments],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("check is read-only", result.stderr)

    def test_all_studies_have_separate_qualified_entries(self):
        entry = importlib.import_module("run_all")
        self.assertEqual(entry.STUDIES[0], "comparison_scaling")
        self.assertNotIn("solver_scaling", entry.STUDIES)
        with patch.object(sys, "argv", ["run_all.py"]), \
             patch.object(entry.subprocess, "run") as mocked:
            entry.main()
        self.assertEqual([call.args[0][2:] for call in mocked.call_args_list],
                         [[f"experiments.{study}.run", "--action", "check"]
                          for study in entry.STUDIES])

    def test_current_figure_one_archive_has_complete_timing_prefixes(self):
        from experiments.comparison_scaling.run import SAVED, check

        result = check(SAVED)
        self.assertTrue(result["passed"])
        self.assertEqual(result["comparison_calls"], 3000)
        self.assertEqual(result["figure_rows"], 36)

    def test_simplex_is_plotted_but_is_not_an_empirical_run(self):
        entry = importlib.import_module("run_all")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with patch.object(sys, "argv", ["run_all.py", "--action", "plots", "--out", str(output)]), \
                 patch.object(entry.subprocess, "run") as mocked:
                entry.main()
            self.assertEqual(mocked.call_args_list[-1].args[0][2:],
                             ["examples.plot_lv_simplex", "--out", str(output.resolve() / "simplex")])
            with patch.object(sys, "argv", ["run_all.py", "--action", "run", "--out", str(output)]), \
                 patch.object(entry.subprocess, "run") as mocked:
                entry.main()
            self.assertEqual(mocked.call_count, len(entry.STUDIES))
            self.assertTrue(all(call.args[0][2].startswith("experiments.")
                                for call in mocked.call_args_list))

    def test_synthetic_readonly_actions_reject_unused_run_options(self):
        for arguments in (["--action", "check", "--out", "/tmp/unused"],
                          ["--action", "check", "--limit", "1"],
                          ["--action", "plots", "--limit", "1"],
                          ["--action", "check", "--suite", "size_scan"]):
            result = subprocess.run([sys.executable, "-m", "experiments.synthetic_intervals.run",
                                     *arguments], cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("error:", result.stderr)

    def test_new_cli_help_needs_no_data_or_solver_calls(self):
        for name in ("comparison_scaling", "solver_scaling", "penalty_calibration", "synthetic_intervals",
                     "cifar10_controlled", "cifar10n_human"):
            result = subprocess.run([sys.executable, "-m", f"experiments.{name}.run",
                                     "--help"], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
