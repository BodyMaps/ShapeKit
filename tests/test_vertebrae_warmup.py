import logging
import unittest

import nibabel as nib
import numpy as np

from utils.vertebrae_warmup import postprocessing_vertebrae_warmup


class WarmupEngineTests(unittest.TestCase):
    def test_stray_speck_is_removed_and_bodies_stay(self):
        shape = (64, 64, 80)
        l5 = np.zeros(shape, dtype=np.uint8)
        l4 = np.zeros(shape, dtype=np.uint8)
        l5[10:26, 20:36, 10:26] = 1
        l4[10:26, 20:36, 26:42] = 1
        speck = np.zeros(shape, dtype=np.uint8)
        speck[50, 50, 70] = 1
        segmentation = {
            "vertebrae_L5": l5,
            "vertebrae_L4": l4,
            "vertebrae_T12": speck,
            "liver": np.zeros(shape, dtype=np.uint8),
        }
        image = nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), np.eye(4))
        image.header.set_zooms((1.5, 1.5, 1.5))
        out = postprocessing_vertebrae_warmup(
            "synthetic",
            segmentation,
            image,
            logging.getLogger("warmup-test"),
        )
        self.assertGreater(int(out["vertebrae_L5"].sum()), 1000)
        self.assertGreater(int(out["vertebrae_L4"].sum()), 1000)
        self.assertEqual(int(out["vertebrae_T12"].sum()), 0)
        self.assertEqual(int(out["liver"].sum()), 0)
        overlap = np.logical_and(out["vertebrae_L5"] > 0, out["vertebrae_L4"] > 0)
        self.assertEqual(int(overlap.sum()), 0)


if __name__ == "__main__":
    unittest.main()
