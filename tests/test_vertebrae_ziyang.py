"""Small-volume tests for the ShapeKit-Ziyang adapter.

Run from the repository root: python -m unittest discover -s tests -p test_vertebrae_ziyang.py
"""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from utils import vertebrae_ziyang as entry
from utils import vertebrae_ziyang_engine as engine

ROOT = Path(__file__).resolve().parents[1]
CLASS_MAP = {1: 'aorta', 2: 'gall_bladder', 5: 'liver', **{i+25: n for i, n in enumerate(entry.VERTEBRA_NAMES, 1)}}


def write_image(path, data, affine):
    if engine.nib is not None:
        ref = engine.nib.Nifti1Image(data.astype(np.uint8), affine)
    else:
        ref = bytearray(352)
        struct.pack_into('<i', ref, 0, 348)
        struct.pack_into('<8f', ref, 76, 1., 1., 1., 1., 0., 0., 0., 0.)
        struct.pack_into('<h', ref, 254, 1)
        struct.pack_into('<12f', ref, 280, *affine[:3].ravel())
        ref[344:348] = b'n+1\x00'
    engine.save_volume(path, data, ref, affine)


class VertebraeZiyangTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'input' / 'case_01'
        self.source.mkdir(parents=True)
        self.ct_path = self.root / 'ct' / 'case_01' / 'ct.nii.gz'
        self.output = self.root / 'output' / 'case_01'
        self.affine = np.eye(4)
        self.raw = np.zeros((30, 30, 40), dtype=np.uint8)
        self.raw[4:13, 4:13, 4:13] = 1
        self.raw[4:13, 4:13, 20:29] = 2
        self.raw[25, 25, 30] = 1
        self.ct = np.full(self.raw.shape, 180, dtype=np.uint8)
        write_image(self.ct_path, self.ct, self.affine)
        self.expected, _ = engine.refine(self.raw, self.ct, self.affine)

    def run_case(self, **kwargs):
        return entry.process_case(self.source, self.output, self.ct_path, CLASS_MAP, **kwargs)

    def assert_output(self, other=None):
        actual, _, affine = engine.load_volume(self.output/'combined_labels.nii.gz')
        np.testing.assert_allclose(affine, self.affine)
        want = np.where(self.expected > 0, self.expected + 25, 0).astype(np.uint8)
        if other is not None:
            want[(want == 0) & (other == 5)] = 5
        np.testing.assert_array_equal(actual, want)
        for k, name in enumerate(entry.VERTEBRA_NAMES, 1):
            mask, _, affine = engine.load_volume(self.output/'segmentations'/f'{name}.nii.gz')
            np.testing.assert_array_equal(mask, self.expected == k)
            np.testing.assert_allclose(affine, self.affine)
        self.assertTrue((self.output/'vertebrae_ziyang_report.json').is_file())

    def test_warmup_combined(self):
        write_image(self.source/'combined_labels.nii.gz', self.raw, self.affine)
        report = self.run_case(input_labels='warmup')
        self.assertEqual(report['input_mode'], 'warmup_combined')
        self.assert_output()

    def test_shapekit_combined_preserves_organ(self):
        combined = np.where(self.raw > 0, self.raw + 25, 0).astype(np.uint8)
        combined[20:23, 20:23, 10:13] = 5
        write_image(self.source/'combined_labels.nii.gz', combined, self.affine)
        self.run_case()
        self.assert_output(combined)
        mask, _, _ = engine.load_volume(self.output/'segmentations/liver.nii.gz')
        np.testing.assert_array_equal(mask, combined == 5)

    def test_binary_input_preserves_other_masks(self):
        for k in (1, 2):
            write_image(self.source/'segmentations'/f'{entry.VERTEBRA_NAMES[k-1]}.nii.gz',
                        self.raw == k, self.affine)
        liver = np.zeros_like(self.raw)
        liver[20:23, 20:23, 10:13] = 1
        source_mask = self.source/'segmentations/liver.nii.gz'
        write_image(source_mask, liver, self.affine)
        report = self.run_case()
        self.assertEqual(len(report['missing_input_masks']), 22)
        self.assert_output(liver * 5)
        self.assertEqual(source_mask.read_bytes(), (self.output/'segmentations/liver.nii.gz').read_bytes())

    def test_reject_ambiguous_combined_labels(self):
        write_image(self.source/'combined_labels.nii.gz', self.raw, self.affine)
        with self.assertRaisesRegex(ValueError, 'No ShapeKit vertebra IDs'):
            self.run_case()
        self.assertFalse(self.output.exists())

    def test_reject_wrong_ct_grid(self):
        affine = self.affine.copy()
        affine[0, 3] = 10
        write_image(self.source/'combined_labels.nii.gz', self.raw, affine)
        with self.assertRaisesRegex(ValueError, 'Grid mismatch'):
            self.run_case(input_labels='warmup')
        self.assertFalse(self.output.exists())

    def test_missing_ct(self):
        with self.assertRaises(FileNotFoundError):
            entry.process_case(self.source, self.output, self.root/'absent.nii.gz', CLASS_MAP)

    def test_overlap_rejected(self):
        for k in (1, 2):
            write_image(self.source/'segmentations'/f'{entry.VERTEBRA_NAMES[k-1]}.nii.gz',
                        self.raw == 1, self.affine)
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            self.run_case()
        self.assertFalse(self.output.exists())

    def test_no_overwrite(self):
        self.output.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            self.run_case()

    def test_cli_batch(self):
        write_image(self.source/'combined_labels.nii.gz', self.raw, self.affine)
        second = self.source.parent/'case_02'
        write_image(second/'combined_labels.nii.gz', self.raw, self.affine)
        write_image(self.ct_path.parent.parent/'case_02'/'ct.nii.gz', self.ct, self.affine)
        command = [sys.executable, str(ROOT/'main.py'), '--input_folder', str(self.source.parent),
                   '--output_folder', str(self.output.parent), '--ct_root', str(self.ct_path.parent.parent),
                   '--log_folder', str(self.root/'logs'), '--vertebrae_only',
                   '--vertebrae_engine', 'shapekit_ziyang', '--vertebrae_input_labels', 'warmup',
                   '--cpu_count', '2']
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_output()
        self.output = self.output.parent/'case_02'
        self.assert_output()


if __name__ == '__main__':
    unittest.main()
