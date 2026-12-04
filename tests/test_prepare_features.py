"""Optional feature-entry checks without downloads, encoding, or training."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import prepare_features as entry


class PrepareFeatureTests(unittest.TestCase):
    def test_help_does_not_import_or_initialize_encoder_dependencies(self):
        with patch.object(sys, "argv", ["prepare_features.py", "--help"]), \
             patch.object(entry, "load_torchvision", side_effect=AssertionError("Encoder imported")), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            with self.assertRaises(SystemExit) as status:
                entry.main()
        self.assertEqual(status.exception.code, 0)
        self.assertIn("--download", output.getvalue())
        self.assertIn("--weights", output.getvalue())

    def test_nonempty_destination_is_preserved_before_encoder_setup(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            marker = out / "saved.txt"
            marker.write_text("Keep existing results")
            with patch.object(entry, "build_encoder", side_effect=AssertionError("Encoder initialized")), \
                 self.assertRaisesRegex(ValueError, "empty --out"):
                entry.prepare(out, out)
            self.assertEqual(marker.read_text(), "Keep existing results")

    def test_missing_checkpoint_cannot_trigger_an_implicit_download(self):
        with tempfile.TemporaryDirectory() as temporary:
            weights = SimpleNamespace(url="https://example.invalid/resnet18-f37072fd.pth",
                                       get_state_dict=Mock(side_effect=AssertionError("Download attempted")))
            tv = dict(torch=SimpleNamespace(hub=SimpleNamespace(get_dir=lambda: temporary)),
                      ResNet18_Weights=SimpleNamespace(IMAGENET1K_V1=weights),
                      resnet18=Mock(side_effect=AssertionError("Encoder initialized")))
            with patch.object(entry, "load_torchvision", return_value=tv), \
                 self.assertRaisesRegex(FileNotFoundError, "--download"):
                entry.build_encoder(device="cpu")
            weights.get_state_dict.assert_not_called()

    def test_checkpoint_identity_is_checked_before_model_initialization(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "weights.pth"
            checkpoint.write_bytes(b"Different weights")
            tv = dict(torch=SimpleNamespace(),
                      ResNet18_Weights=SimpleNamespace(IMAGENET1K_V1=SimpleNamespace()),
                      resnet18=Mock(side_effect=AssertionError("Encoder initialized")))
            with patch.object(entry, "load_torchvision", return_value=tv), \
                 self.assertRaisesRegex(ValueError, "SHA256"):
                entry.build_encoder(device="cpu", checkpoint=checkpoint)

    def test_original_float32_l2_normalization_and_zero_guard(self):
        features = np.array([[3., 4.], [0., 0.]], dtype=np.float64)
        actual = entry.l2_normalize(features)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(actual, np.array([[.6, .8], [0., 0.]], dtype=np.float32))
        np.testing.assert_array_equal(features, [[3., 4.], [0., 0.]])

    def test_output_format_and_provenance_retain_split_order_and_actual_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "weights.pth"
            checkpoint.write_bytes(b"Fixture checkpoint")
            out = root / "features"
            tv = {name: SimpleNamespace(__version__="fixture")
                  for name in ("torch", "torchvision", "pillow")}
            # Cache serialization is tested with tiny pre-encoded arrays; no
            # real encoder or downloaded image dataset is used.
            features = np.eye(2, dtype=np.float32)
            labels = np.array([7, 3], dtype=np.int64)
            with patch.object(entry, "build_encoder", return_value=(None, "fixed transform", "cpu", tv, checkpoint)), \
                 patch.object(entry, "extract_split", return_value=(features, labels)) as extract, \
                 contextlib.redirect_stdout(io.StringIO()):
                metadata = entry.prepare(root / "data", out, checkpoint=checkpoint, device="cpu")
            self.assertEqual([call.args[1] for call in extract.call_args_list], ["train", "test"])
            self.assertTrue(all(call.kwargs["download"] is False for call in extract.call_args_list))
            self.assertEqual(metadata["checkpoint_sha256"], entry.digest(checkpoint))
            self.assertEqual(json.loads((out / "metadata.json").read_text()), metadata)
            for split in ("train", "test"):
                path = out / metadata["caches"][split]["file"]
                self.assertEqual(metadata["caches"][split]["sha256"], entry.digest(path))
                with np.load(path) as saved:
                    np.testing.assert_array_equal(saved["embeddings"], features)
                    np.testing.assert_array_equal(saved["labels"], labels)


if __name__ == "__main__":
    unittest.main(verbosity=2)
