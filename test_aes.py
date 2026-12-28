"""Run with python -m unittest test_aes from the repository root."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
TASKS = ("StableMotino_SIR", "StableMotion_RSC")


class TestAES(unittest.TestCase):
    def setUp(self):
        self.images = np.empty((2, 48, 64, 3), dtype=np.uint8)
        self.images[0] = [255, 100, 7]
        self.images[1] = [0, 111, 3]
        self.masks = np.full((2, 48, 64), 255, dtype=np.uint8)
        self.masks[0, 23, 30] = 240
        self.masks[1, 23, 31] = 0
        self.masks[:, 23, 32] = 241

    def test_both_entry_points(self):
        with tempfile.TemporaryDirectory() as temp:
            samples = [Path(temp) / f"Sample_{k}" for k in range(2)]
            for i, sample in enumerate(samples):
                (sample / "M_warp").mkdir(parents=True)
                Image.fromarray(self.images[i]).save(sample / "frame.png")
                Image.fromarray(self.masks[i]).save(sample / "M_warp/frame.png")
            for task in TASKS:
                with self.subTest(task=task):
                    output = Path(temp) / task
                    run = subprocess.run(
                        [sys.executable, ROOT / task / "aes.py", "--samples",
                         *samples, "--output-dir", output],
                        cwd=temp, capture_output=True, text=True,
                    )
                    self.assertEqual(run.returncode, 0, run.stderr)
                    with Image.open(output / "frame.png") as result:
                        self.assertEqual(result.size, (64, 48))
                        for p in [(30, 23), (31, 23), (19, 25), (44, 25), (36, 19), (36, 28)]:
                            self.assertEqual(result.getpixel(p), (0, 100, 3))
                        for p in [(32, 23), (20, 20), (43, 27)]:
                            self.assertEqual(result.getpixel(p), (127, 105, 5))

    def test_missing_mask_is_an_error(self):
        from stablemotion_aes import ensemble_from_disk

        with tempfile.TemporaryDirectory() as temp:
            sample = Path(temp) / "Sample_0"
            sample.mkdir()
            Image.fromarray(self.images[0]).save(sample / "frame.png")
            with self.assertRaisesRegex(FileNotFoundError, "M_warp"):
                ensemble_from_disk([sample], Path(temp) / "result")

    def test_all_samples_and_border(self):
        from stablemotion_aes import adaptive_ensemble

        output, valid = adaptive_ensemble(self.images, self.masks)
        expected = np.zeros((48, 64), dtype=bool)
        expected[20:28, 20:44] = True
        expected[23, 30:32] = False
        np.testing.assert_array_equal(valid, expected)
        np.testing.assert_array_equal(
            output, np.where(expected[..., None], [127, 105, 5], [0, 100, 3])
        )

    def test_single_sample_and_three_samples(self):
        from stablemotion_aes import adaptive_ensemble

        result, _ = adaptive_ensemble(self.images[:1], self.masks[:1])
        np.testing.assert_array_equal(result, self.images[0])
        images = np.concatenate([self.images, self.images[:1]])
        masks = np.concatenate([self.masks, self.masks[:1]])
        result, valid = adaptive_ensemble(images, masks, edge_width=0)
        self.assertTrue(valid[0, 0])
        np.testing.assert_array_equal(result[0, 0], self.images[0, 0, 0])

    def test_mismatched_masks_and_wrong_scale(self):
        from stablemotion_aes import adaptive_ensemble

        with self.assertRaises(ValueError):
            adaptive_ensemble(self.images, self.masks[:1])
        with self.assertRaises(ValueError):
            adaptive_ensemble(self.images, self.masks / 255.0)


if __name__ == "__main__":
    unittest.main()
