"""Tests for the shapekit_ariful vertebrae engine and its entry point.

Every test uses small synthetic spines (1 mm voxels): a stack of vertebral
bodies in front and a thin arch behind them that also crosses the discs, so the
whole spine is one connected piece as in a real scan.

Run from the repository root with  python -m pytest tests/test_vertebrae_ariful.py -q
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

from utils import vertebrae_ariful as entry
from utils import vertebrae_ariful_engine as engine

# SHA256 of postprocessing_vertebrae.py as submitted for the SuPreM vertebrae warm-up
ENGINE_SHA256 = '0653413c3ed9ed2ee295521a5bf8a68e4f3f233ed033c84673dac881b4cb1484'
REPO = Path(__file__).resolve().parents[1]
CASE = 'CASE_A'
CLASS_MAP = {26 + k: name for k, name in enumerate(entry.NAMES)} | {5: 'liver'}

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
        volume[44:68, 38:62, low:high] = label          # body, in front (+y is anterior)
        bridge = DISC_H if i < count - 1 else 0
        volume[51:59, 14:38, low:high + bridge] = label  # arch, behind, crossing the disc
        spans.append((low, high))
    return volume, spans


def body(volume, spans, i):
    low, high = spans[i]
    return volume[44:68, 38:62, low:high]


def write_case(root, volume, affine=None, with_liver=True):
    affine = np.eye(4) if affine is None else affine
    seg = Path(root) / CASE / 'segmentations'
    seg.mkdir(parents=True)
    for label, name in enumerate(entry.NAMES, start=1):
        mask = (volume == label).astype(np.uint8)
        if mask.any():
            nib.save(nib.Nifti1Image(mask, affine), str(seg / f'{name}.nii.gz'))
    if with_liver:
        liver = np.zeros(volume.shape, np.uint8)
        liver[3:7, 3:7, 3:7] = 1
        nib.save(nib.Nifti1Image(liver, affine), str(seg / 'liver.nii.gz'))
    return Path(root) / CASE


def read_labels(case_dir, subfolder='segmentations'):
    """Rebuild the engine's 1 to 24 volume from the 24 mask files of a case."""
    volume = None
    for label, name in enumerate(entry.NAMES, start=1):
        path = case_dir / subfolder / f'{name}.nii.gz'
        if not path.is_file():
            continue
        data = np.asarray(nib.load(str(path)).dataobj)
        if volume is None:
            volume = np.zeros(data.shape, np.uint8)
        volume[data > 0] = label
    return volume


def run(volume, **kwargs):
    """Write volume as a case, run the entry point, return (output case dir, report, tmp)."""
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name)
    case = write_case(root / 'in', volume, **kwargs)
    report = entry.process_case(case, root / 'out' / CASE, None, CLASS_MAP)
    return root / 'out' / CASE, report, tmp


class EngineBehaviour(unittest.TestCase):

    def test_engine_file_is_the_unchanged_warmup_script(self):
        digest = hashlib.sha256(Path(engine.__file__).read_bytes()).hexdigest()
        self.assertEqual(digest, ENGINE_SHA256)

    def test_correct_labels_stay_as_they_are(self):
        truth, _ = make_spine(range(1, 11))
        out, report, tmp = run(truth)
        with tmp:
            np.testing.assert_array_equal(read_labels(out), truth)
            self.assertEqual(report['status'], 'refined')
            self.assertEqual(report['voxels_changed'], 0)

    def test_a_body_with_the_wrong_level_is_renumbered(self):
        truth, spans = make_spine(range(1, 11))
        wrong = truth.copy()
        low, high = spans[4]
        part = wrong[:, :, low:high]
        part[truth[:, :, low:high] == 5] = 6            # L1 called T12
        out, report, tmp = run(wrong)
        with tmp:
            got = read_labels(out)
            self.assertTrue((body(got, spans, 4) == 5).all())
            for i in range(10):
                self.assertTrue((body(got, spans, i) == i + 1).all(), f'body {i + 1}')
            self.assertTrue(any('T12 -> L1' in line for line in report['actions']))
            # only the arch border between the two affected vertebrae may differ from the truth
            self.assertGreater(np.mean(got[truth > 0] == truth[truth > 0]), 0.95)

    def test_no_renumbering_when_too_few_bodies(self):
        truth, spans = make_spine(range(1, 5))          # four bodies, below the safety gate of five
        wrong = truth.copy()
        wrong[truth == 2] = 3                           # whole L4, arch included, called L3
        out, report, tmp = run(wrong)
        with tmp:
            self.assertTrue((body(read_labels(out), spans, 1) == 3).all())
            self.assertTrue(any('skipped' in line for line in report['actions']))

    def test_loose_blob_is_deleted(self):
        truth, _ = make_spine(range(1, 11))
        noisy = truth.copy()
        noisy[100:108, 5:13, 30:38] = 24                # a "C1" speck far from the spine
        out, report, tmp = run(noisy)
        with tmp:
            np.testing.assert_array_equal(read_labels(out), truth)
            self.assertTrue(any('remove_islands' in line for line in report['actions']))

    def test_cut_off_piece_joins_the_vertebra_it_touches(self):
        truth, spans = make_spine(range(1, 11))
        broken = truth.copy()
        low, _ = spans[2]
        broken[44:50, 38:62, low:low + 4] = 8           # a T10 piece inside the L3 body
        out, report, tmp = run(broken)
        with tmp:
            np.testing.assert_array_equal(read_labels(out), truth)
            self.assertTrue(any('-> L3' in line for line in report['actions']))

    def test_same_result_in_another_orientation(self):
        truth, spans = make_spine(range(1, 11))
        wrong = truth.copy()
        low, high = spans[4]
        wrong[:, :, low:high][truth[:, :, low:high] == 5] = 6
        flipped = wrong[::-1].copy()                    # x axis stored right-to-left
        affine = np.diag([-1.0, 1.0, 1.0, 1.0])
        affine[0, 3] = wrong.shape[0] - 1
        out, _, tmp = run(flipped, affine=affine)
        with tmp:
            got = read_labels(out)[::-1]
            for i in range(10):
                self.assertTrue((body(got, spans, i) == i + 1).all(), f'body {i + 1}')


class OutputContract(unittest.TestCase):

    def test_layout_ids_and_report(self):
        truth, _ = make_spine(range(1, 11))
        out, report, tmp = run(truth)
        with tmp:
            names = {p.name for p in (out / 'segmentations').iterdir()}
            self.assertEqual(names, {f'{n}.nii.gz' for n in entry.NAMES} | {'liver.nii.gz'})
            combined = np.asarray(nib.load(str(out / 'combined_labels.nii.gz')).dataobj)
            self.assertEqual(set(np.unique(combined)), {0, 5} | {26 + k for k in range(10)})
            saved = json.loads((out / entry.REPORT_NAME).read_text())
            self.assertEqual(saved['engine'], 'shapekit_ariful')
            self.assertEqual(saved['engine_sha256'], ENGINE_SHA256)
            self.assertEqual(saved['ct'], 'not given')
            self.assertEqual(len(saved['missing_input_masks']), 14)
            self.assertFalse(out.with_name(CASE + '.partial').exists())

    def test_ct_is_only_checked(self):
        truth, _ = make_spine(range(1, 8))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = write_case(root / 'in', truth)
            ct = root / 'ct.nii.gz'
            nib.save(nib.Nifti1Image(np.zeros((5, 5, 5), np.int16), np.eye(4)), str(ct))
            report = entry.process_case(case, root / 'out' / CASE, ct, CLASS_MAP)
            self.assertEqual(report['ct'], 'on a different grid (not used)')
            self.assertEqual(report['status'], 'refined')

    def test_case_without_vertebrae_is_passed_through(self):
        empty = np.zeros((20, 20, 20), np.uint8)
        out, report, tmp = run(empty)
        with tmp:
            self.assertEqual(report['status'], 'passed_through')
            self.assertEqual({p.name for p in (out / 'segmentations').iterdir()}, {'liver.nii.gz'})

    def test_engine_error_passes_the_case_through_unchanged(self):
        truth, _ = make_spine(range(1, 8))
        with mock.patch.object(engine, 'postprocess', side_effect=RuntimeError('boom')):
            out, report, tmp = run(truth)
        with tmp:
            self.assertEqual(report['status'], 'passed_through')
            self.assertIn('boom', report['reason'])
            np.testing.assert_array_equal(read_labels(out), truth)

    def test_input_files_are_never_modified(self):
        truth, _ = make_spine(range(1, 11))
        noisy = truth.copy()
        noisy[100:108, 5:13, 30:38] = 24
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = write_case(root / 'in', noisy)
            before = {p.name: p.read_bytes() for p in (case / 'segmentations').iterdir()}
            entry.process_case(case, root / 'out' / CASE, None, CLASS_MAP)
            after = {p.name: p.read_bytes() for p in (case / 'segmentations').iterdir()}
            self.assertEqual(before, after)


class RejectedInput(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        truth, _ = make_spine(range(1, 6))
        self.case = write_case(self.root / 'in', truth)

    def tearDown(self):
        self.tmp.cleanup()

    def test_mask_with_other_values(self):
        path = self.case / 'segmentations' / 'vertebrae_L5.nii.gz'
        data = np.asarray(nib.load(str(path)).dataobj).copy()
        data[data > 0] = 2
        nib.save(nib.Nifti1Image(data, np.eye(4)), str(path))
        with self.assertRaises(ValueError):
            entry.process_case(self.case, self.root / 'out' / CASE, None, CLASS_MAP)

    def test_mask_on_another_grid(self):
        path = self.case / 'segmentations' / 'vertebrae_L4.nii.gz'
        nib.save(nib.Nifti1Image(np.zeros((5, 5, 5), np.uint8), np.eye(4)), str(path))
        with self.assertRaises(ValueError):
            entry.process_case(self.case, self.root / 'out' / CASE, None, CLASS_MAP)

    def test_output_that_exists_or_is_nested(self):
        (self.root / 'out' / CASE).mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            entry.process_case(self.case, self.root / 'out' / CASE, None, CLASS_MAP)
        with self.assertRaises(ValueError):
            entry.process_case(self.case, self.case / 'out', None, CLASS_MAP)

    def test_class_map_without_a_vertebra(self):
        partial_map = {k: v for k, v in CLASS_MAP.items() if v != 'vertebrae_C1'}
        with self.assertRaises(ValueError):
            entry.process_case(self.case, self.root / 'out' / CASE, None, partial_map)


class MainEntry(unittest.TestCase):

    def test_main_runs_the_engine_for_two_cases(self):
        classes = yaml.safe_load((REPO / 'config.yaml').read_text())['class_map']
        truth, spans = make_spine(range(1, 11))
        wrong = truth.copy()
        low, high = spans[4]
        wrong[:, :, low:high][truth[:, :, low:high] == 5] = 6
        wrong[100:108, 5:13, 30:38] = 24
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for case in ('C1', 'C2'):
                seg = tmp / 'in' / case / 'segmentations'
                seg.mkdir(parents=True)
                for label, name in enumerate(entry.NAMES, start=1):
                    nib.save(nib.Nifti1Image((wrong == label).astype(np.uint8), np.eye(4)),
                             str(seg / f'{name}.nii.gz'))
            done = subprocess.run(
                [sys.executable, 'main.py', '--vertebrae_engine', 'shapekit_ariful', '--vertebrae_only',
                 '--input_folder', str(tmp / 'in'), '--output_folder', str(tmp / 'out'),
                 '--cpu_count', '1', '--log_folder', str(tmp / 'log')],
                cwd=REPO, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout[-500:] + done.stderr[-500:])
            id_of = {name: i for i, name in classes.items()}
            for case in ('C1', 'C2'):
                combined = np.asarray(nib.load(str(tmp / 'out' / case / 'combined_labels.nii.gz')).dataobj)
                self.assertFalse((combined[100:108, 5:13, 30:38] > 0).any())
                for i in range(10):
                    low, high = spans[i]
                    self.assertTrue((combined[44:68, 38:62, low:high] == id_of[entry.NAMES[i]]).all())


if __name__ == '__main__':
    unittest.main()
