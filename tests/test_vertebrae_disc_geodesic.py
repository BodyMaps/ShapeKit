import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np

from utils import vertebrae_disc_geodesic as adapter
from utils import vertebrae_disc_geodesic_engine as m


class PhantomChecks(unittest.TestCase):
    def phantom(self):
        truth = np.zeros((25, 25, 75), np.uint8)
        truth[5:20, 5:20, 5:30] = 1
        truth[5:20, 5:20, 35:60] = 2
        ct = np.where(truth > 0, 300.0, 0.0).astype(np.float32)
        geom = {"centers": np.tile([12.0, 12.0], (75, 1))}
        plane = {
            "lower_label": 1,
            "upper_label": 2,
            "center": [12.0, 12.0, 32.5],
            "normal": [0.0, 0.0, 1.0],
            "anchor_gap_mm": 30.0,
            "central_HU": 0.0,
            "prominence_HU": 300.0,
        }
        return truth, ct, geom, [plane]

    def test_adjacent_label_swap_is_recovered_without_changing_bone(self):
        truth, ct, g, planes = self.phantom()
        bad = truth.copy()
        bad[5:20, 5:20, 40:50] = 1
        actual, records, _ = m.apply_disc_planes(bad, ct, np.ones(3), g, planes)
        np.testing.assert_array_equal(actual, truth)
        np.testing.assert_array_equal(actual > 0, bad > 0)
        self.assertTrue(records[0]["accepted"])

    def test_correct_labels_are_left_untouched(self):
        truth, ct, g, planes = self.phantom()
        actual, records, _ = m.apply_disc_planes(truth, ct, np.ones(3), g, planes)
        np.testing.assert_array_equal(actual, truth)
        self.assertFalse(records[0]["accepted"])

    def test_short_gap_requires_actual_ct_bone(self):
        labels = np.zeros((25, 25, 25), np.uint8)
        labels[8:13, 8:13, 5:11] = 1
        labels[8:13, 8:13, 13:19] = 1
        ct = np.where(labels > 0, 300.0, 0.0).astype(np.float32)
        unchanged, records = m.bridge_short_gaps(labels, ct, np.ones(3))
        np.testing.assert_array_equal(unchanged, labels)
        ct[10, 10, 11:13] = 300
        changed, records = m.bridge_short_gaps(labels, ct, np.ones(3))
        self.assertTrue(any(r["accepted"] for r in records))
        self.assertEqual(int(((changed > 0) & (labels == 0)).sum()), 2)
        self.assertEqual(m.label_statistics(changed, np.ones(3))[0]["components_6"], 1)


class GeodesicTests(unittest.TestCase):
    def test_true_posterior_process_crossing_plane_is_preserved(self):
        truth = np.zeros((70, 70, 75), np.uint8)
        truth[25:45, 35:55, 5:30] = 1
        truth[25:45, 35:55, 35:60] = 2
        truth[32:38, 15:37, 20:45] = 1
        ct = np.where(truth > 0, 300.0, 0.0).astype(np.float32)
        g = {
            "centers": np.tile([35.0, 45.0], (75, 1)),
            "interface_areas": (np.zeros(18), np.full(18, 1000.0)),
        }
        planes = [
            {
                "lower_label": 1,
                "upper_label": 2,
                "center": [35.0, 45.0, 32.5],
                "normal": [0.0, 0.0, 1.0],
                "anchor_gap_mm": 30.0,
                "central_HU": 0.0,
                "prominence_HU": 300.0,
            }
        ]
        actual, _, _ = m.apply_disc_planes(truth, ct, np.ones(3), g, planes)
        np.testing.assert_array_equal(actual, truth)

    def test_dp_geodesic_recovers_off_by_one_shift_and_sloping_spinous_processes(self):
        # 6 true vertebral bodies (labels 1..6) at z=[5..25], [30..50], [55..75], [80..100], [105..125], [130..150]
        # with 5 real CT discs at z=27, 52, 77, 102, 127 and downward-sloping spinous processes.
        # Labels 1 and 6 are clean bounding anchors; 2..5 suffer an off-by-one shift + double-body merge.
        truth = np.zeros((70, 80, 160), np.uint8)
        for idx, z0 in enumerate([5, 30, 55, 80, 105, 130], 1):
            truth[25:45, 40:60, z0 : z0 + 20] = idx
            truth[28:32, 28:42, z0 + 12 : z0 + 18] = idx
            truth[38:42, 28:42, z0 + 12 : z0 + 18] = idx
            truth[32:38, 18:30, z0 - 2 : z0 + 16] = idx
        ct = np.where(truth > 0, 320.0, 40.0).astype(np.float32)

        # Corrupt raw prediction: split body 2 into 2+3, shift body 3 -> 4, merge bodies 4+5 into 5; keep 1 and 6 clean
        corrupt = truth.copy()
        corrupt[(truth == 2) & (np.arange(160)[None, None, :] >= 42)] = 3
        corrupt[truth == 3] = 4
        corrupt[truth == 4] = 5

        spacing = np.ones(3)
        g = m.body_geometry(corrupt, ct, spacing)
        anchors = m.anchors_from_components(corrupt, g, spacing)
        planes = m.dp_align_disc_planes(ct, spacing, g, anchors, 1, 6)
        self.assertIsNotNone(planes)
        self.assertEqual(len(planes), 5)
        actual, info = m.refine_span_geodesic(corrupt, ct, spacing, g, planes, 1, 6)
        self.assertTrue(info["accepted"])
        # Exact recovery of all 6 vertebral bodies AND their downward-sloping spinous processes!
        np.testing.assert_array_equal(actual, truth)

    def test_ectopic_distant_fragment_is_reassigned_without_deleting_bone(self):
        labels = np.zeros((40, 40, 140), np.uint8)
        labels[15:25, 15:25, 10:30] = 10  # T8 main body around z=20
        labels[15:25, 15:25, 110:130] = 18  # C7 main body around z=120 (100 mm away)
        # Small ectopic C7 fragment touching T8 at z=20
        labels[25:28, 18:22, 18:23] = 18
        ct = np.where(labels > 0, 350.0, 0.0).astype(np.float32)
        g = {"centers": np.tile([20.0, 20.0], (140, 1))}
        actual, records = m.clean_components(labels, ct, np.ones(3), g)
        self.assertTrue(np.all(actual[25:28, 18:22, 18:23] == 10))
        self.assertEqual(int((actual > 0).sum()), int((labels > 0).sum()))
        self.assertTrue(any(r["action"] == "reassign_ectopic_fragment" for r in records))


class CaseTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "input"
        self.folder = self.source / "segmentations"
        self.folder.mkdir(parents=True)
        self.output = self.root / "output"
        self.ct = self.root / "ct.nii.gz"
        self.ids = dict(enumerate(adapter.NAMES, 26))
        self.ids[400] = "liver"
        self.affine = np.diag([-1.0, 1.0, 2.0, 1.0])
        self.data = np.zeros((16, 16, 18), np.uint8)
        self.write(self.ct, self.data)
        self.data[2:6, 4:9, 1:5] = 1

    def write(self, path, data, affine=None):
        image = nib.Nifti1Image(data, self.affine if affine is None else affine)
        image.set_qform(image.affine, 1)
        image.set_sform(image.affine, 2)
        nib.save(image, path)

    def process(self):
        return adapter.process_case(self.source, self.output, self.ct, self.ids)

    def test_empty(self):
        self.assertIn("empty", self.process()["reason"])
        self.assertEqual(len(list(self.output.rglob("*.nii.gz"))), 25)
        self.assertFalse(np.asarray(nib.load(self.output / "combined_labels.nii.gz").dataobj).any())

    def test_las_missing_masks_and_organ(self):
        self.write(self.folder / "vertebrae_L5.nii.gz", self.data)
        liver = self.folder / "liver.nii.gz"
        organ = np.roll(self.data, 7, axis=0)
        self.write(liver, organ)
        self.assertIn("insufficient", self.process()["reason"])
        self.assertEqual(liver.read_bytes(), (self.output / "segmentations" / liver.name).read_bytes())
        result = nib.load(self.output / "combined_labels.nii.gz")
        np.testing.assert_array_equal(np.asarray(result.dataobj), self.data * 26 + organ.astype(int) * 400)
        for method in ["get_qform", "get_sform"]:
            matrix, code = getattr(result, method)(coded=True)
            np.testing.assert_array_equal(matrix, self.affine)
            self.assertEqual(code, 1 if method == "get_qform" else 2)
        with self.assertRaises(FileExistsError):
            self.process()

    def test_missing_interior_and_cervical_only(self):
        for levels in [(1, 2, 4), (18, 19, 20), (1, 2, 3)]:
            a = np.zeros_like(self.data)
            for i, k in enumerate(levels):
                a[1:3, 1:3, i * 4 : i * 4 + 3] = k
            result, report = m.refine(a, np.zeros_like(a), np.ones(3))
            self.assertIn("reason", report)
            np.testing.assert_array_equal(result, a)

    def test_ras_no_valleys(self):
        a = np.zeros((34, 34, 90), np.uint8)
        for i in range(3):
            a[5:29, 5:29, 5 + 28 * i : 25 + 28 * i] = i + 1
        before = a.copy()
        info = adapter._refine_native(a, nib.Nifti1Image(np.zeros_like(a), np.eye(4)))
        self.assertIn("valleys", info["reason"])
        np.testing.assert_array_equal(a, before)

    def test_geometry(self):
        shifted = self.affine.copy()
        shifted[0, 3] = 1
        for affine in [shifted, np.eye(4), np.diag([-1.0, 1.0, 3.0, 1.0])]:
            self.write(self.folder / "vertebrae_L5.nii.gz", self.data, affine)
            with self.assertRaises(ValueError):
                self.process()
        self.write(self.ct, self.data, np.diag([1.0, -1.0, 1.0, 1.0]))
        with self.assertRaisesRegex(ValueError, "orientation"):
            self.process()
        self.assertFalse(self.output.exists())

    def test_invalid_input(self):
        with self.assertRaises(FileNotFoundError):
            adapter.process_case(self.source, self.output, None, self.ids)
        for data in (
            self.data * 2,
            np.full(self.data.shape, np.nan),
            self.data[:, :, :3],
            self.data[..., None],
        ):
            self.write(self.folder / "vertebrae_L5.nii.gz", data)
            with self.assertRaises(ValueError):
                self.process()
        self.assertFalse(self.output.exists())

    def test_exclusivity(self):
        self.write(self.folder / "vertebrae_L5.nii.gz", self.data)
        for name in ["vertebrae_L4", "liver"]:
            path = self.folder / (name + ".nii.gz")
            self.write(path, self.data)
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                self.process()
            path.unlink()
            self.assertFalse(self.output.exists())

    def test_interrupted_publish_and_retry(self):
        with (
            self.assertRaises(OSError),
            patch.object(adapter, "save", side_effect=OSError("write interrupted")),
        ):
            self.process()
        self.assertFalse(self.output.exists())
        self.process()
        self.assertTrue((self.output / "disc_geodesic.json").is_file())

    def test_missing_anchor_blocks_span(self):
        anchors = dict.fromkeys([1, 2, 3, 5, 6, 7, 8])
        seams = np.full(18, 200.0)
        stats = [{"largest_fraction_26": 1.0}] * 24
        for lo, hi in m.find_conflicted_spans(anchors, stats, seams):
            self.assertFalse(lo <= 4 <= hi)

    def test_worker_isolation(self):
        batch = self.root / "batch"
        for case in ["valid", "invalid"]:
            folder = batch / case / "segmentations"
            folder.mkdir(parents=True)
            self.write(folder.parent / "ct.nii.gz", self.data)
            self.write(folder / "vertebrae_L5.nii.gz", self.data * (2 if case == "invalid" else 1))
        result = subprocess.run(
            [
                sys.executable,
                "main.py",
                "--input_folder",
                str(batch),
                "--output_folder",
                str(self.output),
                "--log_folder",
                str(self.root / "logs"),
                "--vertebrae_engine",
                "shapekit_disc_geodesic",
                "--vertebrae_only",
                "--cpu_count",
                "2",
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("Failed cases: invalid", result.stdout, result.stderr)
        self.assertTrue((self.output / "valid" / "disc_geodesic.json").is_file())
        self.assertFalse((self.output / "invalid").exists())

    def test_spacing_disagreement(self):
        image = nib.Nifti1Image(self.data, self.affine)
        image.header.set_zooms((1.0, 1.0, 3.0))
        nib.save(image, self.folder / "vertebrae_L5.nii.gz")
        with self.assertRaises(ValueError):
            self.process()

    def test_invalid_ct(self):
        self.write(self.ct, np.full(self.data.shape, np.inf))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.process()

    def test_las_crop_roundtrip(self):
        expected = np.flip(self.data, axis=0)

        def assign(raw, ct, spacing):
            np.testing.assert_array_equal(raw, ct)
            return raw * 2, {}

        image = nib.Nifti1Image(self.data.copy(), self.affine)
        native = self.data.copy()
        with patch.object(m, "refine", side_effect=assign):
            info = adapter._refine_native(native, image)
        self.assertEqual(info["crop_ras"][0], [6, expected.shape[0]])
        np.testing.assert_array_equal(native, self.data * 2)
