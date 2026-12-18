"""Tests for the shapekit_varun vertebrae engine, its entry point and its checker.

Every test goes through utils.vertebrae_varun.process_case with small synthetic
spines (1 mm voxels). A spine is a stack of vertebral bodies in front and a thin
arch behind them that also crosses the discs, so the whole spine is one
connected piece as in a real scan.

Run from the repository root with  python -m pytest tests/test_vertebrae_varun.py -q
"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import nibabel as nib
import numpy as np
import yaml

from tools import verify_vertebrae_varun as checker
from utils import vertebrae_varun as entry
from utils import vertebrae_varun_engine as engine

ENGINE_SHA256 = 'dddab1e13bc645fc7c68a362c930c450285dd11ffd0e480939859f3ed45629a4'
REPO = Path(__file__).resolve().parents[1]
CASE = 'CASE_A'
CLASS_MAP = {26 + k - 1: name for k, name in engine.LABEL_TO_NAME.items()} | {5: 'liver'}

CENTRUM_H, DISC_H, PAD = 20, 5, 10


def make_spine(labels):
    """Return (volume, [(low, high) slices of every centrum]), lowest vertebra first."""
    labels = list(labels)
    count = len(labels)
    volume = np.zeros((120, 70, 2 * PAD + count * CENTRUM_H + (count - 1) * DISC_H), np.uint8)
    spans = []
    for i, label in enumerate(labels):
        low = PAD + i * (CENTRUM_H + DISC_H)
        high = low + CENTRUM_H
        volume[44:68, 38:62, low:high] = label
        bridge = DISC_H if i < count - 1 else 0
        volume[51:59, 14:38, low:high + bridge] = label
        spans.append((low, high))
    return volume, spans


def shift_by_one(truth, spans, which):
    """Copy of truth in which the vertebrae listed in which carry the next label."""
    shifted = truth.copy()
    for i in which:
        low, high = spans[i]
        part = shifted[:, :, low:high]
        part[truth[:, :, low:high] == i + 1] = i + 2
    return shifted


def flip_to(volume, axes):
    """The same anatomy stored with the listed axes reversed, and its affine."""
    affine = np.eye(4)
    for axis in axes:
        volume = np.flip(volume, axis)
        affine[axis, axis] = -1
        affine[axis, 3] = volume.shape[axis] - 1
    return np.ascontiguousarray(volume), affine


def write_case(root, volume, affine=None, with_liver=True, only_shape=None):
    affine = np.eye(4) if affine is None else affine
    seg = Path(root) / CASE / 'segmentations'
    seg.mkdir(parents=True)
    if volume is not None:
        only_shape = volume.shape
        for label, name in engine.LABEL_TO_NAME.items():
            mask = (volume == label).astype(np.uint8)
            if mask.any():
                nib.save(nib.Nifti1Image(mask, affine), str(seg / f'{name}.nii.gz'))
    if with_liver:
        liver = np.zeros(only_shape, np.uint8)
        liver[3:7, 3:7, 3:7] = 1
        nib.save(nib.Nifti1Image(liver, affine), str(seg / 'liver.nii.gz'))
    return Path(root) / CASE


def read_labels(case_dir, subfolder='segmentations'):
    """Rebuild the engine's 1 to 24 volume from the 24 mask files of a case."""
    volume = None
    for label, name in engine.LABEL_TO_NAME.items():
        data = np.asarray(nib.load(str(case_dir / subfolder / f'{name}.nii.gz')).dataobj)
        if volume is None:
            volume = np.zeros(data.shape, np.uint8)
        volume[data > 0] = label
    return volume


class CaseTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.out = self.root / 'out' / CASE
        self.addCleanup(self._tmp.cleanup)

    def run_volume(self, volume, **kwargs):
        case = write_case(self.root / 'in', volume)
        return entry.process_case(case, self.out, None, CLASS_MAP, **kwargs)


class EngineBehaviour(CaseTestCase):
    def test_engine_file_is_the_unchanged_warmup_script(self):
        data = (REPO / 'utils' / 'vertebrae_varun_engine.py').read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), ENGINE_SHA256)

    def test_correct_labels_stay_as_they_are(self):
        truth, _ = make_spine(range(1, 11))
        report = self.run_volume(truth)
        np.testing.assert_array_equal(read_labels(self.out), truth)
        self.assertEqual(report['voxels_changed'], 0)
        self.assertFalse(any('renumbering' in line for line in report['actions']))

    def test_a_stretch_labelled_one_level_off_is_put_right(self):
        truth, spans = make_spine(range(1, 11))
        shifted = shift_by_one(truth, spans, (3, 4, 5))
        report = self.run_volume(shifted)
        np.testing.assert_array_equal(read_labels(self.out), truth)
        self.assertTrue(any('body renumbering' in line for line in report['actions']))
        self.assertEqual(report['summary']['after']['order_inversions'], 0)

    def test_voxels_changed_counts_against_the_untouched_input(self):
        truth, spans = make_spine(range(1, 11))
        shifted = shift_by_one(truth, spans, (3, 4, 5))
        report = self.run_volume(shifted)
        self.assertEqual(report['voxels_changed'], int(np.count_nonzero(shifted != truth)))

    def test_levels_away_from_the_shifted_stretch_keep_their_voxels(self):
        truth, spans = make_spine(range(1, 14))
        shifted = shift_by_one(truth, spans, (6, 7))
        self.run_volume(shifted)
        result = read_labels(self.out)
        for label in (1, 2, 3, 4, 12, 13):
            np.testing.assert_array_equal(result == label, shifted == label)

    def test_same_result_whatever_the_orientation(self):
        truth, spans = make_spine(range(1, 11))
        shifted = shift_by_one(truth, spans, (3, 4, 5))
        for axes in ((), (0,), (1,), (2,), (0, 1), (0, 1, 2)):
            with self.subTest(flipped_axes=axes):
                volume, affine = flip_to(shifted, axes)
                root = self.root / f'case_{"".join(map(str, axes))}'
                case = write_case(root, volume, affine)
                target = root / 'out' / CASE
                entry.process_case(case, target, None, CLASS_MAP)
                result = read_labels(target)
                for axis in axes:
                    result = np.flip(result, axis)
                np.testing.assert_array_equal(result, truth)

    def test_nothing_is_renumbered_when_the_bodies_cannot_be_counted(self):
        volume, spans = make_spine(range(1, 13))
        volume[44:68, 38:62, spans[5][1]:spans[6][0]] = 6
        report = self.run_volume(volume)
        np.testing.assert_array_equal(read_labels(self.out), volume)
        self.assertTrue(any('skipped' in line for line in report['actions']))

    def test_loose_speck_is_deleted(self):
        volume, _ = make_spine(range(1, 11))
        volume[100:103, 5:8, 120:123] = 6
        report = self.run_volume(volume)
        self.assertFalse(read_labels(self.out)[100:103, 5:8, 120:123].any())
        self.assertEqual(report['after']['components'][6], 1)

    def test_speck_on_a_neighbour_joins_the_neighbour(self):
        volume, spans = make_spine(range(1, 11))
        low, _ = spans[4]
        volume[68:71, 45:48, low + 5:low + 8] = 3
        self.run_volume(volume)
        self.assertTrue(np.all(read_labels(self.out)[68:71, 45:48, low + 5:low + 8] == 5))

    def test_enclosed_hole_is_filled(self):
        volume, spans = make_spine(range(1, 11))
        low, _ = spans[2]
        volume[54:58, 48:52, low + 7:low + 11] = 0
        report = self.run_volume(volume)
        self.assertTrue(np.all(read_labels(self.out)[54:58, 48:52, low + 7:low + 11] == 3))
        self.assertTrue(any('hole' in line for line in report['actions']))

    def test_fix_order_reaches_the_engine(self):
        truth, _ = make_spine(range(1, 11))
        with mock.patch.object(engine, 'refine_labels', wraps=engine.refine_labels) as spy:
            report = self.run_volume(truth, fix_order=True)
        self.assertTrue(spy.call_args.kwargs['do_fix_order'])
        self.assertTrue(report['fix_order'])


class OutputContract(CaseTestCase):
    def test_layout_ids_and_report(self):
        truth, _ = make_spine(range(1, 11))
        report = self.run_volume(truth)
        self.assertEqual(report['status'], 'refined')
        self.assertEqual(report['engine_sha256'], ENGINE_SHA256)
        stored = json.loads((self.out / entry.REPORT_NAME).read_text())
        self.assertEqual(stored['case'], CASE)
        self.assertEqual(len(list((self.out / 'segmentations').iterdir())), 25)
        self.assertEqual((self.out / 'segmentations' / 'liver.nii.gz').read_bytes(),
                         (self.root / 'in' / CASE / 'segmentations' / 'liver.nii.gz').read_bytes())
        combined = np.asarray(nib.load(str(self.out / 'combined_labels.nii.gz')).dataobj)
        self.assertEqual(sorted(int(v) for v in np.unique(combined)), [0, 5] + list(range(26, 36)))
        for k in range(1, 11):
            np.testing.assert_array_equal(combined == 25 + k, truth == k)
        for name in entry.NAMES:
            image = nib.load(str(self.out / 'segmentations' / f'{name}.nii.gz'))
            self.assertEqual(image.get_data_dtype(), np.uint8)
            np.testing.assert_allclose(image.affine, np.eye(4))

    def test_no_staging_folder_is_left_and_permissions_are_normal(self):
        truth, _ = make_spine(range(1, 11))
        self.run_volume(truth)
        self.assertEqual([p.name for p in (self.root / 'out').iterdir()], [CASE])
        probe = self.root / 'probe'
        probe.mkdir()
        self.assertEqual(self.out.stat().st_mode & 0o777, probe.stat().st_mode & 0o777)

    def test_missing_masks_are_reported_and_written_empty(self):
        truth, _ = make_spine(range(1, 11))
        report = self.run_volume(truth)
        self.assertEqual(len(report['missing_input_masks']), 14)
        empty = nib.load(str(self.out / 'segmentations' / 'vertebrae_C1.nii.gz'))
        self.assertFalse(np.asarray(empty.dataobj).any())

    def test_case_without_vertebrae_is_passed_through(self):
        case = write_case(self.root / 'in', None, only_shape=(10, 10, 10))
        report = entry.process_case(case, self.out, None, CLASS_MAP)
        self.assertEqual((report['status'], report['reason']), ('passed_through', 'no vertebra voxels'))
        self.assertEqual([p.name for p in (self.out / 'segmentations').iterdir()], ['liver.nii.gz'])

    def test_engine_error_passes_the_case_through_unchanged(self):
        truth, _ = make_spine(range(1, 11))
        case = write_case(self.root / 'in', truth)
        with mock.patch.object(engine, 'refine_labels', side_effect=RuntimeError('boom')):
            report = entry.process_case(case, self.out, None, CLASS_MAP)
        self.assertEqual(report['status'], 'passed_through')
        self.assertIn('RuntimeError: boom', report['reason'])
        for path in (case / 'segmentations').iterdir():
            self.assertEqual((self.out / 'segmentations' / path.name).read_bytes(), path.read_bytes())

    def test_failed_write_leaves_nothing_behind(self):
        truth, _ = make_spine(range(1, 11))
        case = write_case(self.root / 'in', truth)
        with mock.patch.object(entry, '_write_like', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                entry.process_case(case, self.out, None, CLASS_MAP)
        self.assertEqual(list((self.root / 'out').iterdir()), [])

    def test_input_files_are_never_modified(self):
        truth, spans = make_spine(range(1, 11))
        case = write_case(self.root / 'in', shift_by_one(truth, spans, (3, 4, 5)))
        before = {p.name: p.read_bytes() for p in (case / 'segmentations').iterdir()}
        entry.process_case(case, self.out, None, CLASS_MAP)
        after = {p.name: p.read_bytes() for p in (case / 'segmentations').iterdir()}
        self.assertEqual(before, after)


class RejectedInput(CaseTestCase):
    def setUp(self):
        super().setUp()
        truth, _ = make_spine(range(1, 11))
        self.truth = truth
        self.case = write_case(self.root / 'in', truth)
        self.seg = self.case / 'segmentations'

    def attempt(self, **kwargs):
        args = dict(class_map=CLASS_MAP)
        args.update(kwargs)
        return entry.process_case(self.case, self.out, None, **args)

    def assert_nothing_written(self):
        self.assertFalse(self.out.exists())
        self.assertFalse(self.out.with_name(CASE + '.partial').exists())

    def test_mask_on_another_grid(self):
        nib.save(nib.Nifti1Image(np.zeros((5, 5, 5), np.uint8), np.eye(4)), str(self.seg / 'vertebrae_C1.nii.gz'))
        with self.assertRaisesRegex(ValueError, 'grid'):
            self.attempt()
        self.assert_nothing_written()

    def test_mask_with_other_values(self):
        bad = np.zeros(self.truth.shape, np.uint8)
        bad[0, 0, 0] = 2
        nib.save(nib.Nifti1Image(bad, np.eye(4)), str(self.seg / 'vertebrae_C1.nii.gz'))
        with self.assertRaisesRegex(ValueError, 'other than 0 and 1'):
            self.attempt()

    def test_masks_that_share_voxels(self):
        copy = (self.truth == 1).astype(np.uint8)
        nib.save(nib.Nifti1Image(copy, np.eye(4)), str(self.seg / 'vertebrae_C1.nii.gz'))
        with self.assertRaisesRegex(ValueError, 'shares voxels'):
            self.attempt()

    def test_output_that_exists_or_is_nested(self):
        self.out.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            self.attempt()
        with self.assertRaisesRegex(ValueError, 'must not be'):
            entry.process_case(self.case, self.case / 'new', None, CLASS_MAP)
        with self.assertRaisesRegex(ValueError, 'must not be'):
            entry.process_case(self.case, self.root, None, CLASS_MAP)

    def test_leftover_partial_folder_blocks_the_run(self):
        self.out.with_name(CASE + '.partial').mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            self.attempt()

    def test_class_map_without_a_vertebra(self):
        short = {k: v for k, v in CLASS_MAP.items() if v != 'vertebrae_C1'}
        with self.assertRaisesRegex(ValueError, 'vertebrae_C1'):
            self.attempt(class_map=short)

    def test_subfolder_must_be_a_plain_name(self):
        for bad in ('../x', 'a/b', '', '..'):
            with self.subTest(subfolder=bad):
                with self.assertRaisesRegex(ValueError, 'plain folder name'):
                    self.attempt(subfolder_name=bad)


class CheckerTool(CaseTestCase):
    def build(self):
        truth, spans = make_spine(range(1, 11))
        shifted = shift_by_one(truth, spans, (3, 4, 5))
        case = write_case(self.root / 'in', shifted)
        entry.process_case(case, self.out, None, CLASS_MAP)
        # the engine's own command line reads <case>/combined_labels.nii.gz in 1 to 24
        engine_in = self.root / 'engine_in' / CASE
        engine_in.mkdir(parents=True)
        nib.save(nib.Nifti1Image(shifted, np.eye(4)), str(engine_in / 'combined_labels.nii.gz'))
        engine.main(['--input', str(self.root / 'engine_in'), '--output', str(self.root / 'engine_out')])

    def test_matching_outputs_pass_and_a_changed_voxel_fails(self):
        self.build()
        args = (self.root / 'out', self.root / 'engine_out', CASE, 'segmentations')
        self.assertEqual(checker.check_case(*args), [])
        path = self.out / 'segmentations' / 'vertebrae_L1.nii.gz'
        image = nib.load(str(path))
        data = np.asarray(image.dataobj).copy()
        data[0, 0, 0] = 1
        nib.save(nib.Nifti1Image(data, image.affine, image.header), str(path))
        self.assertTrue(any('vertebrae_L1' in p for p in checker.check_case(*args)))


class MainWiring(unittest.TestCase):
    def test_main_runs_the_engine_for_two_cases(self):
        classes = yaml.safe_load((REPO / 'config.yaml').read_text())['class_map']
        truth, spans = make_spine(range(1, 11))
        shifted = shift_by_one(truth, spans, (3, 4, 5))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for case in ('C1', 'C2'):
                seg = tmp / 'in' / case / 'segmentations'
                seg.mkdir(parents=True)
                for label, name in engine.LABEL_TO_NAME.items():
                    nib.save(nib.Nifti1Image((shifted == label).astype(np.uint8), np.eye(4)),
                             str(seg / f'{name}.nii.gz'))
            done = subprocess.run(
                [sys.executable, 'main.py', '--vertebrae_engine', 'shapekit_varun', '--vertebrae_only',
                 '--input_folder', str(tmp / 'in'), '--output_folder', str(tmp / 'out'),
                 '--cpu_count', '1', '--log_folder', str(tmp / 'log')],
                cwd=REPO, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout[-500:] + done.stderr[-500:])
            id_of = {name: i for i, name in classes.items()}
            for case in ('C1', 'C2'):
                combined = np.asarray(nib.load(str(tmp / 'out' / case / 'combined_labels.nii.gz')).dataobj)
                for label, name in engine.LABEL_TO_NAME.items():
                    if label <= 10:
                        np.testing.assert_array_equal(combined == id_of[name], truth == label)


if __name__ == '__main__':
    unittest.main()
