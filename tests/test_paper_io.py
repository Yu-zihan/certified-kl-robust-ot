"""Output safety and archive-integrity checks; no experiment solvers."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.common import (check_archive, fresh_directory,
                                      require_worker_directory)


class PaperIOTests(unittest.TestCase):
    def test_all_result_archives_are_protected(self):
        for destination in (ROOT / "experiments/data", ROOT / "experiments/data",
                            ROOT / "experiments/data/human/new"):
            with self.subTest(destination=destination):
                with self.assertRaisesRegex(ValueError, "outside"):
                    fresh_directory(destination, ROOT / "experiments/data/controlled")
                with self.assertRaisesRegex(ValueError, "protected"):
                    require_worker_directory(destination, "human")

    def test_hidden_worker_requires_a_matching_fresh_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary)
            with self.assertRaisesRegex(ValueError, "Initialize"):
                require_worker_directory(destination, "controlled")
            (destination / "run_manifest.json").write_text(json.dumps({"study": "human"}))
            with self.assertRaisesRegex(ValueError, "Initialize"):
                require_worker_directory(destination, "controlled")
            self.assertEqual(require_worker_directory(destination, "human"), destination.resolve())
            (destination / "archive_manifest.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "archives"):
                require_worker_directory(destination, "human")

    def test_introduction_recovery_rejects_imported_results(self):
        from types import SimpleNamespace
        from experiments.solver_scaling.run import recover
        with self.assertRaisesRegex(ValueError, "cannot write imported"):
            recover(SimpleNamespace(out=ROOT / "experiments/data/intro/scaling"))

    def test_changed_imported_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            payload = source / "raw.csv"
            payload.write_text("value\n0.25\n")
            manifest = {"files": [{"path": payload.name,
                         "sha256": hashlib.sha256(payload.read_bytes()).hexdigest()}]}
            (source / "archive_manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(check_archive(source)["imported_files_checked"], 1)
            payload.write_text("value\n0.75\n")
            with self.assertRaisesRegex(ValueError, "Changed archived artifact"):
                check_archive(source)


if __name__ == "__main__":
    unittest.main()
