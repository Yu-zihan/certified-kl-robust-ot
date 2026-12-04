"""Worker scheduling and archive protection, with every solver call mocked."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from experiments import cifar_common as cifar, common
from experiments.synthetic_intervals import run as synthetic


class PaperWorkerTests(unittest.TestCase):
    def test_saved_result_roots_are_protected(self):
        for destination in (common.DATA, common.ARCHIVES,
                            common.ARCHIVES / "controlled"):
            with self.subTest(destination=destination):
                with self.assertRaises(ValueError):
                    common.fresh_directory(destination, Path(tempfile.gettempdir()) / "input-example")

    def test_hidden_workers_reject_imported_archives(self):
        for study in ("controlled", "human", "synthetic"):
            with self.subTest(study=study):
                with self.assertRaises(ValueError):
                    common.require_worker_directory(common.ARCHIVES / study, study)

    def fake_pipeline(self, method, cost, source, observed, rho, threshold, **kwargs):
        self.assertEqual(cost.shape, (len(source), len(observed)))
        self.assertAlmostEqual(float(observed.sum()), 1., places=12)
        self.assertIn(method, ("full", "kl_basic", "kl_basic_lv"))
        return dict(L=0., U=1., exact_reached=False, lv_reached=False,
                    runtime=.001, decision="unresolved", certified=False, exact_needed=0)

    def check_cifar_worker(self, study):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "run_manifest.json").write_text(json.dumps({"study": study}))
            with patch("src.compatibility_pipeline.pipeline", side_effect=self.fake_pipeline) as mocked:
                cifar.worker(study, output, common.ARCHIVES / study, 0,
                             "sharp", "aggre_label", 3)
            path = output / "raw" / cifar.filename(study, 0, "sharp", "aggre_label")
            frame = pd.read_csv(path)
            self.assertEqual(len(frame), 3)
            self.assertEqual(mocked.call_count, 6)
            if study == "controlled":
                self.assertEqual([call.args[0] for call in mocked.call_args_list[:3]],
                                 ["full", "kl_basic", "kl_basic_lv"])
                self.assertTrue(frame.core_runtime.eq(.001).all())
                self.assertTrue(frame.runtime.ge(0).all())
            else:
                self.assertTrue(frame.runtime.eq(.001).all())
                self.assertIn("acceptance_wrapper_runtime", frame)

    def test_controlled_independent_warmups_and_wrapper_timer(self):
        self.check_cifar_worker("controlled")

    def test_human_prescribed_warmups_and_pipeline_timer(self):
        self.check_cifar_worker("human")

    def test_synthetic_two_independent_warmups_before_formal_work(self):
        def fake_lv(cost, source, target, *args, **kwargs):
            self.assertEqual(cost.shape, (len(source), len(target)))
            return dict(L=0., U=1., outer={"status": "mock"}, inner={"status": "mock"})

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "run_manifest.json").write_text(json.dumps({"study": "synthetic"}))
            with patch("src.lv_certificates.lv_certificate", side_effect=fake_lv) as mocked:
                synthetic.worker(common.ARCHIVES / "synthetic", output,
                                 "size_scan", "lp", 0, 1)
            frame = pd.read_csv(output / "raw/size_scan_block_00_lp.csv.gz")
            self.assertEqual(len(frame), 1)
            self.assertEqual(mocked.call_count, 3)
            self.assertEqual([call.args[0].shape for call in mocked.call_args_list[:2]],
                             [(3, 3), (3, 3)])


if __name__ == "__main__":
    unittest.main()
