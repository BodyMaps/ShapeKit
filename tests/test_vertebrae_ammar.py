"""Tests for the shapekit_ammar vertebrae engine and its ShapeKit adapter.

The engine tests build small synthetic spines (1 mm voxels, RAS), run the
engine and check what it changed. Every rule fires in at least one of them.
Rules R3, R5 and R6 never fired on the two AbdomenAtlas demo scans, so these
volumes are their only test. The adapter tests check input and output only.

Run from the repository root with  python -m pytest tests/test_vertebrae_ammar.py -q
"""

import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import nibabel as nib
import numpy as np

from utils import vertebrae_ammar as adapter
from utils import vertebrae_ammar_engine as engine

ENGINE_SHA256 = '322da8a1c9912e38058b778302e814d6cc10541418ad76b0e45b9011112b1a09'
CASE = 'CASE_0001'

# synthetic spine, 1 mm voxels, axes R, A, S
BODY_H, DISC_H, MARGIN = 22, 6, 8
NX, NY = 130, 80
XC = 40                      # midline
BODY_X, BODY_Y = (XC - 12, XC + 12), (45, 70)   # vertebral body at the front (+A)
ARCH_X, ARCH_Y = (XC - 4, XC + 4), (20, 45)     # arch and spinous process behind it


def spine(labels, nx=NX, ny=NY, margin=MARGIN):
    """One vertebra per entry of labels, lowest first. Returns the label volume and
    the (z0, z1) slice range of every vertebra."""
    n = len(labels)
    nz = 2 * margin + n * BODY_H + (n - 1) * DISC_H
    lab = np.zeros((nx, ny, nz), np.uint8)
    ranges = []
    for i, label in enumerate(labels):
        z0 = margin + i * (BODY_H + DISC_H)
        z1 = z0 + BODY_H
        lab[BODY_X[0]:BODY_X[1], BODY_Y[0]:BODY_Y[1], z0:z1] = label
        lab[ARCH_X[0]:ARCH_X[1], ARCH_Y[0]:ARCH_Y[1], z0:z1] = label
        ranges.append((z0, z1))
    return lab, ranges


def body_centre(z_range):
    z0, z1 = z_range
    return XC, (BODY_Y[0] + BODY_Y[1]) // 2, (z0 + z1) // 2


def run_engine(lab, affine=None, ct=None, **params):
    """Run the engine's own process_case on one label volume. Returns (labels, report row)."""
    affine = np.eye(4) if affine is None else affine
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / 'pred' / CASE).mkdir(parents=True)
        nib.save(nib.Nifti1Image(lab, affine), str(tmp / 'pred' / CASE / 'combined_labels.nii.gz'))
        ct_root = ''
        if ct is not None:
            (tmp / 'ct' / CASE).mkdir(parents=True)
            nib.save(nib.Nifti1Image(ct, affine), str(tmp / 'ct' / CASE / 'ct.nii.gz'))
            ct_root = str(tmp / 'ct')
        options = dict(adapter.DEFAULTS)
        options.update(params)
        opt = SimpleNamespace(pred_root=str(tmp / 'pred'), out_root=str(tmp / 'out'),
                              ct_root=ct_root, **options)
        with contextlib.redirect_stdout(io.StringIO()):
            row = engine.process_case((CASE, opt))
        out = np.asanyarray(nib.load(str(tmp / 'out' / CASE / 'combined_labels.nii.gz')).dataobj).copy()
    return out, row


class EngineRuleTests(unittest.TestCase):
    """One synthetic case per rule."""

    def test_clean_spine_is_left_alone(self):
        lab, _ = spine(list(range(1, 9)))
        out, row = run_engine(lab)
        np.testing.assert_array_equal(out, lab)
        self.assertEqual(row['voxels_changed'], 0)

    def test_r1_removes_mask_on_fat_when_ct_is_given(self):
        lab, ranges = spine(list(range(1, 9)))
        z0, z1 = ranges[3]
        skirt = np.zeros(lab.shape, bool)
        skirt[BODY_X[0]:BODY_X[1], BODY_Y[1]:BODY_Y[1] + 2, z0:z1] = True   # 2 mm of mask in front of the bone
        lab[skirt] = 4
        ct = np.full(lab.shape, -300.0, np.float32)    # fat
        ct[lab > 0] = 400.0                           # bone
        ct[skirt] = -300.0
        out, row = run_engine(lab, ct=ct)
        self.assertEqual(row['R1_low_hu_voxels_removed'], int(skirt.sum()))
        self.assertFalse(out[skirt].any())
        out_no_ct, row_no_ct = run_engine(lab)
        self.assertEqual(row_no_ct['R1_low_hu_voxels_removed'], 0)
        self.assertTrue(np.all(out_no_ct[skirt] == 4))

    def test_r2_r4_loose_pieces(self):
        lab, ranges = spine(list(range(1, 9)))
        # a speck labelled 3 that touches vertebra 5, joins vertebra 5
        z0, z1 = ranges[4]
        lab[BODY_X[1]:BODY_X[1] + 3, 50:53, z0 + 5:z0 + 8] = 3
        # a speck labelled 6 far from every vertebra, deleted
        lab[110:113, 10:13, 100:103] = 6
        # a piece labelled 7 level with vertebra 7 and 5 mm from it, stays 7
        z0, z1 = ranges[6]
        lab[BODY_X[1] + 5:BODY_X[1] + 9, 50:56, z0 + 7:z0 + 15] = 7
        out, row = run_engine(lab)
        self.assertEqual(row['before_extra_pieces'], 3)
        self.assertEqual(row['R4_fragments_attached'], 1)
        self.assertEqual(row['R4_fragments_deleted'], 1)
        self.assertEqual(row['R4_fragments_kept_own_label'], 1)
        z0 = ranges[4][0]
        self.assertTrue(np.all(out[BODY_X[1]:BODY_X[1] + 3, 50:53, z0 + 5:z0 + 8] == 5))
        self.assertFalse(out[110:113, 10:13, 100:103].any())
        z0 = ranges[6][0]
        self.assertTrue(np.all(out[BODY_X[1] + 5:BODY_X[1] + 9, 50:56, z0 + 7:z0 + 15] == 7))

    def test_r3_deletes_a_vertebra_sized_piece_off_the_spine(self):
        lab, ranges = spine(list(range(1, 9)))
        # a second, full-size copy of label 3, 60 mm to the side at the height of vertebra 6
        z0, z1 = ranges[5]
        off = np.zeros(lab.shape, bool)
        off[BODY_X[0] + 60:BODY_X[1] + 60, BODY_Y[0]:BODY_Y[1], z0:z1] = True
        lab[off] = 3
        out, row = run_engine(lab)
        self.assertEqual(row['before_duplicate_labels'], 1)
        self.assertEqual(row['R3_off_spine_deleted'], 1)
        self.assertFalse(out[off].any())
        self.assertEqual(out[body_centre(ranges[2])], 3)

    def test_r5_merges_one_bone_painted_with_two_labels(self):
        labels = list(range(1, 9))
        lab, ranges = spine(labels)
        # vertebra 3: lower 9 slices labelled 3, upper 13 slices labelled 4, and vertebra 4 is also 4
        z0, z1 = ranges[2]
        part = lab[:, :, z0 + 9:z1]
        part[part == 3] = 4
        out, row = run_engine(lab)
        self.assertEqual(row['R5_split_bones_merged'], 1)
        expected, _ = spine(labels)
        np.testing.assert_array_equal(out, expected)

    def test_r6_fixes_two_swapped_labels(self):
        labels = [1, 2, 3, 5, 4, 6, 7, 8]
        lab, ranges = spine(labels)
        out, row = run_engine(lab)
        self.assertEqual(row['before_order_errors'], 1)
        self.assertEqual(row['R6_vertebrae_relabelled'], 2)
        self.assertEqual(row['after_order_errors'], 0)
        expected, _ = spine(list(range(1, 9)))
        np.testing.assert_array_equal(out, expected)

    def test_r8_undoes_a_move_that_makes_sizes_jump(self):
        lab, ranges = spine(list(range(1, 9)))
        # vertebra 5 lost its right side, which now lies against vertebra 6, still labelled 5
        z0, z1 = ranges[4]
        lab[BODY_X[1] - 7:BODY_X[1], BODY_Y[0]:BODY_Y[1], z0:z1] = 0
        z0, z1 = ranges[5]
        piece = np.zeros(lab.shape, bool)
        piece[BODY_X[1]:BODY_X[1] + 7, BODY_Y[0]:BODY_Y[1], z0:z1] = True
        lab[piece] = 5
        out, row = run_engine(lab, no_r9=True)
        self.assertEqual(row['R4_fragments_attached'], 1)
        self.assertEqual(row['R8_moves_undone'], 1)
        self.assertEqual(row['R8_voxels_undone'], int(piece.sum()))
        self.assertTrue(np.all(out[piece] == 5))

    def test_r9_fixes_a_one_level_shift(self):
        # the top two vertebrae are labelled one level too high and level 7 is skipped,
        # the same kind of error as scan BDMAP_00000031 (labels in order, so R6 keeps them)
        lab, ranges = spine([1, 2, 3, 4, 5, 6, 8, 9])
        out, row = run_engine(lab)
        self.assertEqual(row['R6_vertebrae_relabelled'], 0)
        self.assertEqual(row['R9_blocks_relabelled'], 2)
        expected, _ = spine(list(range(1, 9)))
        np.testing.assert_array_equal(out, expected)
        out_off, row_off = run_engine(lab, no_r9=True)
        np.testing.assert_array_equal(out_off, lab)

    def test_r9_gives_the_same_answer_in_another_orientation(self):
        lab, _ = spine([1, 2, 3, 4, 5, 6, 8, 9])
        out_ras, _ = run_engine(lab)
        # the same anatomy stored left-posterior-superior
        lps = np.ascontiguousarray(lab[::-1, ::-1, :])
        affine = np.array([[-1.0, 0, 0, NX - 1], [0, -1.0, 0, NY - 1], [0, 0, 1.0, 0], [0, 0, 0, 1]])
        out_lps, row = run_engine(lps, affine=affine)
        self.assertEqual(row['R9_blocks_relabelled'], 2)
        np.testing.assert_array_equal(out_lps[::-1, ::-1, :], out_ras)

    def test_r9_needs_five_clean_bodies(self):
        lab, _ = spine([1, 2, 4, 5])    # a partial spine with a skipped level
        out, row = run_engine(lab)
        self.assertEqual(row['R9_blocks_relabelled'], 0)
        np.testing.assert_array_equal(out, lab)

    def test_r7_fills_enclosed_holes_but_not_the_canal(self):
        lab, ranges = spine(list(range(1, 9)))
        z0, z1 = ranges[4]
        cavity = np.zeros(lab.shape, bool)
        cavity[XC - 1:XC + 2, 56:59, z0 + 9:z0 + 12] = True          # closed, inside the body
        canal = np.zeros(lab.shape, bool)
        canal[XC - 2:XC + 2, 30:34, z0:z1] = True                    # open at both ends
        lab[cavity | canal] = 0
        out, row = run_engine(lab)
        self.assertEqual(row['R7_hole_voxels_filled'], int(cavity.sum()))
        self.assertTrue(np.all(out[cavity] == 5))
        self.assertFalse(out[canal].any())

    def test_vertebra_cut_by_the_scan_edge_keeps_its_level(self):
        lab, ranges = spine(list(range(1, 9)), margin=0)
        z0, z1 = ranges[-1]
        lab = np.ascontiguousarray(lab[:, :, :z0 + 5])               # only 5 slices of the top vertebra left
        out, row = run_engine(lab)
        self.assertEqual(row['R3_demoted_to_fragment'], 0)
        np.testing.assert_array_equal(out, lab)

    def test_empty_volume_does_not_crash_the_engine(self):
        lab = np.zeros((30, 30, 30), np.uint8)
        out, row = run_engine(lab)
        self.assertFalse(out.any())
        self.assertEqual(row['voxels_changed'], 0)


class AdapterTests(unittest.TestCase):
    """Input and output of utils/vertebrae_ammar.py."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / 'input' / CASE
        (self.source / 'segmentations').mkdir(parents=True)
        self.mapping = {i + 26: name for i, name in enumerate(adapter.NAMES)}
        self.output = self.root / 'output' / CASE

    def tearDown(self):
        self.temp.cleanup()

    def write_masks(self, lab, affine=None, skip=()):
        affine = np.eye(4) if affine is None else affine
        for label, name in enumerate(adapter.NAMES, 1):
            if name not in skip:
                nib.save(nib.Nifti1Image((lab == label).astype(np.uint8), affine),
                         str(self.source / 'segmentations' / f'{name}.nii.gz'))

    def run_case(self, ct=None, **kw):
        return adapter.process_case(self.source, self.output, ct, self.mapping, **kw)

    def read(self, name):
        return np.asanyarray(nib.load(str(self.output / 'segmentations' / f'{name}.nii.gz')).dataobj)

    def test_defaults_match_the_engine_command_line(self):
        tree = ast.parse(Path(engine.__file__).read_text())
        found = {}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'add_argument'
                    and node.args and isinstance(node.args[0], ast.Constant)):
                key = node.args[0].value.lstrip('-')
                kw = {k.arg: k.value for k in node.keywords}
                if 'default' in kw:
                    found[key] = ast.literal_eval(kw['default'])
                elif 'action' in kw and ast.literal_eval(kw['action']) == 'store_true':
                    found[key] = False
        self.assertEqual({k: found[k] for k in adapter.DEFAULTS}, adapter.DEFAULTS)

    def test_engine_is_the_unchanged_warm_up_script(self):
        self.assertEqual(hashlib.sha256(Path(engine.__file__).read_bytes()).hexdigest(), ENGINE_SHA256)

    def test_output_layout_mapping_and_other_masks(self):
        lab, ranges = spine([1, 2, 3, 4, 5, 6, 8, 9])
        self.write_masks(lab)
        liver = np.zeros(lab.shape, np.uint8)
        liver[100:110, 60:70, 10:20] = 1
        nib.save(nib.Nifti1Image(liver, np.eye(4)), str(self.source / 'segmentations' / 'liver.nii.gz'))
        self.mapping[5] = 'liver'
        liver_bytes = (self.source / 'segmentations' / 'liver.nii.gz').read_bytes()
        report = self.run_case()
        self.assertEqual(report['status'], 'refined')
        self.assertEqual(report['label_map']['1'], 26)
        self.assertEqual(report['label_map']['24'], 49)
        self.assertTrue(report['rule_R1'].startswith('skipped, no CT'))
        self.assertEqual(len(list((self.output / 'segmentations').glob('vertebrae_*.nii.gz'))), 24)
        self.assertEqual((self.output / 'segmentations' / 'liver.nii.gz').read_bytes(), liver_bytes)
        expected, _ = spine(list(range(1, 9)))
        for label, name in enumerate(adapter.NAMES, 1):
            np.testing.assert_array_equal(self.read(name), (expected == label).astype(np.uint8))
        combined = np.asanyarray(nib.load(str(self.output / 'combined_labels.nii.gz')).dataobj)
        self.assertEqual(combined[body_centre(ranges[6])], 26 + 6)      # the shifted vertebra, now T12
        self.assertEqual(combined[105, 65, 15], 5)
        saved = json.loads((self.output / adapter.REPORT_NAME).read_text())
        self.assertEqual(saved['engine_sha256'], ENGINE_SHA256)
        self.assertEqual(saved['engine_report']['R9_blocks_relabelled'], 2)
        self.assertFalse((self.root / 'output' / '.incomplete').exists() and
                         any((self.root / 'output' / '.incomplete').iterdir()))

    def test_matches_the_engine_run_on_its_own(self):
        lab, _ = spine([1, 2, 3, 5, 4, 6, 7, 8])
        self.write_masks(lab)
        self.run_case()
        direct, _ = run_engine(lab)
        for label, name in enumerate(adapter.NAMES, 1):
            np.testing.assert_array_equal(self.read(name), (direct == label).astype(np.uint8))

    def test_ct_turns_on_r1(self):
        lab, ranges = spine(list(range(1, 9)))
        z0, z1 = ranges[3]
        lab[BODY_X[0]:BODY_X[1], BODY_Y[1]:BODY_Y[1] + 2, z0:z1] = 4
        self.write_masks(lab)
        ct = np.full(lab.shape, -300.0, np.float32)
        ct[BODY_X[0]:BODY_X[1], BODY_Y[0]:BODY_Y[1], :] = 400.0
        ct[ARCH_X[0]:ARCH_X[1], ARCH_Y[0]:ARCH_Y[1], :] = 400.0
        ct_dir = self.root / 'ct' / CASE
        ct_dir.mkdir(parents=True)
        nib.save(nib.Nifti1Image(ct, np.eye(4)), str(ct_dir / 'ct.nii.gz'))
        report = self.run_case(ct=ct_dir / 'ct.nii.gz')
        self.assertEqual(report['rule_R1'], 'applied')
        self.assertEqual(report['engine_report']['R1_low_hu_voxels_removed'], 2 * 24 * (z1 - z0))

    def test_ct_with_another_name_is_linked(self):
        lab, _ = spine(list(range(1, 9)))
        self.write_masks(lab)
        ct_path = self.root / 'scans' / 'image_0001.nii.gz'
        ct_path.parent.mkdir()
        nib.save(nib.Nifti1Image(np.full(lab.shape, 400.0, np.float32), np.eye(4)), str(ct_path))
        report = self.run_case(ct=ct_path)
        self.assertEqual(report['rule_R1'], 'applied')

    def test_ct_on_another_grid_only_skips_r1(self):
        lab, _ = spine(list(range(1, 9)))
        self.write_masks(lab)
        ct_path = self.root / 'ct.nii.gz'
        nib.save(nib.Nifti1Image(np.zeros((10, 10, 10), np.float32), np.eye(4)), str(ct_path))
        report = self.run_case(ct=ct_path)
        self.assertEqual(report['status'], 'refined')
        self.assertEqual(report['rule_R1'], 'skipped, CT grid differs from the masks')

    def test_no_vertebrae_passed_through_unchanged(self):
        lab = np.zeros((40, 40, 40), np.uint8)
        self.write_masks(lab)
        before = {p.name: p.read_bytes() for p in (self.source / 'segmentations').iterdir()}
        report = self.run_case()
        self.assertEqual(report['status'], 'passed_through')
        self.assertEqual(report['reason'], 'no vertebra voxels')
        after = {p.name: p.read_bytes() for p in (self.output / 'segmentations').iterdir()}
        self.assertEqual(before, after)

    def test_no_vertebra_files_passed_through(self):
        report = self.run_case()
        self.assertEqual(report['status'], 'passed_through')
        self.assertEqual(len(report['missing_input_masks']), 24)
        self.assertTrue((self.output / adapter.REPORT_NAME).is_file())

    def test_engine_error_passed_through_unchanged(self):
        lab, _ = spine(list(range(1, 9)))
        self.write_masks(lab)
        before = {p.name: p.read_bytes() for p in (self.source / 'segmentations').iterdir()}
        with mock.patch.object(engine, 'process_case', side_effect=RuntimeError('odd scan')), \
                self.assertLogs(level='WARNING'):
            report = self.run_case()
        self.assertEqual(report['status'], 'passed_through')
        self.assertIn('odd scan', report['reason'])
        after = {p.name: p.read_bytes() for p in (self.output / 'segmentations').iterdir()}
        self.assertEqual(before, after)

    def test_missing_masks_are_empty_and_listed(self):
        lab, _ = spine(list(range(1, 9)))
        self.write_masks(lab, skip=('vertebrae_C1', 'vertebrae_C2'))
        report = self.run_case()
        self.assertEqual(report['missing_input_masks'], ['vertebrae_C2', 'vertebrae_C1'])
        self.assertFalse(self.read('vertebrae_C1').any())

    def test_parameters_reach_the_engine(self):
        lab, _ = spine([1, 2, 3, 4, 5, 6, 8, 9])
        self.write_masks(lab)
        report = self.run_case(params={'no_r9': True})
        self.assertEqual(report['engine_report']['R9_blocks_relabelled'], 0)
        with self.assertRaisesRegex(ValueError, 'Unknown engine parameter'):
            adapter.process_case(self.source, self.root / 'other', None, self.mapping, params={'r10': 1})

    def test_overlapping_masks_rejected(self):
        a = np.zeros((20, 20, 20), np.uint8)
        a[5:10, 5:10, 5:10] = 1
        for name in adapter.NAMES[:2]:
            nib.save(nib.Nifti1Image(a, np.eye(4)), str(self.source / 'segmentations' / f'{name}.nii.gz'))
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            self.run_case()
        self.assertFalse(self.output.exists())

    def test_nonbinary_mask_rejected(self):
        nib.save(nib.Nifti1Image(np.full((20, 20, 20), 2, np.uint8), np.eye(4)),
                 str(self.source / 'segmentations' / 'vertebrae_L5.nii.gz'))
        with self.assertRaisesRegex(ValueError, 'Binary'):
            self.run_case()

    def test_masks_on_different_grids_rejected(self):
        nib.save(nib.Nifti1Image(np.zeros((20, 20, 20), np.uint8), np.eye(4)),
                 str(self.source / 'segmentations' / 'vertebrae_L5.nii.gz'))
        nib.save(nib.Nifti1Image(np.zeros((20, 20, 20), np.uint8), np.diag([2.0, 2.0, 2.0, 1.0])),
                 str(self.source / 'segmentations' / 'vertebrae_L4.nii.gz'))
        with self.assertRaisesRegex(ValueError, 'different grids'):
            self.run_case()

    def test_existing_output_rejected(self):
        self.output.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            self.run_case()

    def test_output_inside_input_rejected(self):
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            adapter.process_case(self.source, self.source / 'out', None, self.mapping)

    def test_class_map_needs_all_vertebrae(self):
        del self.mapping[49]
        with self.assertRaisesRegex(ValueError, 'all 24'):
            self.run_case()


if __name__ == '__main__':
    unittest.main()
