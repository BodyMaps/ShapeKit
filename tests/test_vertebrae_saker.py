"""Tests for the shapekit_saker engine and its adapter, on a small synthetic spine."""
import json
import os
import shutil
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest
import yaml
from scipy import ndimage as ndi

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from tools.verify_vertebrae_saker import check_case  # noqa: E402
from utils import vertebrae_saker as adapter  # noqa: E402

engine = adapter.engine
with open(os.path.join(REPO, "config.yaml"), encoding="utf-8") as f:
    CLASS_MAP = yaml.safe_load(f)["class_map"]
IDS = {name: index for index, name in CLASS_MAP.items()}
RAS = np.diag([2.0, 2.0, 2.0, 1.0])


def make_spine(first=1, count=8):
    """`count` stacked vertebrae in RAS, 2 mm voxels: body, arch, spinous process, soft discs.

    As in a real spine the levels get lower towards the head, and the bone edge is blurred.
    """
    heights = [round((37 - 1.1 * (label - 1)) / 2) for label in range(first, first + count)]
    labels = np.zeros((50, 60, sum(heights) + 20), np.uint8)
    z = 10
    for label, height in zip(range(first, first + count), heights):
        top = z + height - 3                                  # 3 voxels = 6 mm of disc
        labels[14:35, 32:48, z:top] = label                   # body (front)
        labels[18:31, 22:32, z + 3:top - 2] = label           # arch
        labels[23:26, 8:22, z + 3:top - 3] = label            # spinous process (back)
        z += height
    ct = 40 + 360 * ndi.gaussian_filter((labels > 0).astype(np.float32), 0.8)
    return labels, ct.astype(np.int16)


def write_case(root, name, labels, ct, affine=RAS, others=None, skip=()):
    """Write a case the way ShapeKit expects it. The arrays are on the grid of `affine`."""
    folder = os.path.join(root, name, "segmentations")
    os.makedirs(folder)
    for level, label in adapter.LEVELS.items():
        if level not in skip:
            nib.save(nib.Nifti1Image((labels == label).astype(np.uint8), affine),
                     os.path.join(folder, f"{level}.nii.gz"))
    for organ, mask in (others or {}).items():
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine),
                 os.path.join(folder, f"{organ}.nii.gz"))
    if ct is not None:
        nib.save(nib.Nifti1Image(ct, affine), os.path.join(root, name, "ct.nii.gz"))
    return os.path.join(root, name)


def run(case, out, **kwargs):
    return adapter.process_case(case, str(out), os.path.join(case, "ct.nii.gz"), CLASS_MAP, **kwargs)


def load(path):
    return np.asarray(nib.load(str(path)).dataobj)


def read_result(out):
    """The 24 output masks merged into one map with the engine's labels."""
    return sum(load(out / "segmentations" / f"{name}.nii.gz").astype(np.uint8) * label
               for name, label in adapter.LEVELS.items())


@pytest.fixture(scope="module")
def spine():
    return make_spine()


# ------------------------------------------------------------------ what the engine repairs
def test_correct_spine_keeps_its_names(tmp_path, spine):
    labels, ct = spine
    report = run(write_case(tmp_path / "in", "a", labels, ct), tmp_path / "out")
    result = read_result(tmp_path / "out")
    assert report["status"] == "refined" and report["review"] == []
    assert np.mean(result[labels > 0] == labels[labels > 0]) > 0.99


def test_shifted_stretch_is_renamed_and_blob_removed(tmp_path, spine):
    labels, ct = spine
    raw = labels.copy()
    raw[labels == 6] = 5                                       # T12 called L1, T11 called T12
    raw[labels == 7] = 6
    raw[2:5, 2:5, 2:5] = 24                                    # false "C1" blob near the pelvis
    before = np.mean(raw[labels > 0] == labels[labels > 0])
    report = run(write_case(tmp_path / "in", "a", raw, ct), tmp_path / "out")
    result = read_result(tmp_path / "out")
    assert before < 0.8
    assert np.mean(result[labels > 0] == labels[labels > 0]) > 0.99
    assert not (result == 24).any()
    assert "no longer present: C1" in report["review"]


def test_short_piece_is_not_renumbered_and_is_flagged(tmp_path):
    labels, ct = make_spine(first=3, count=1)
    report = run(write_case(tmp_path / "in", "a", labels, ct), tmp_path / "out")
    assert report["status"] == "cleaned_not_renumbered"
    assert "names were not checked" in report["review"][0]
    assert set(np.unique(read_result(tmp_path / "out"))) == {0, 3}


def test_middle_piece_without_a_fixed_end_is_flagged(tmp_path):
    labels, ct = make_spine(first=8, count=6)
    report = run(write_case(tmp_path / "in", "a", labels, ct), tmp_path / "out")
    assert any("neither L5 nor C2" in flag for flag in report["review"])


def test_long_gap_in_the_mask_flags_the_lost_volume(tmp_path):
    labels, ct = make_spine(count=8)
    labels[(labels >= 3) & (labels <= 5)] = 0                   # about 100 mm without any mask
    report = run(write_case(tmp_path / "in", "a", labels, ct), tmp_path / "out")
    assert any("of the labelled volume was removed" in flag for flag in report["review"])


# ------------------------------------------------------------------ same result as the script
@pytest.mark.parametrize("axes", ["RAS", "LAS", "LPS", "PIR"])
def test_adapter_equals_standalone_script_in_any_orientation(tmp_path, spine, axes):
    labels, ct = spine[0].copy(), spine[1]
    labels[spine[0] == 6] = 5
    ornt = nib.orientations.ornt_transform(nib.orientations.axcodes2ornt("RAS"),
                                           nib.orientations.axcodes2ornt(axes))
    affine = RAS @ nib.orientations.inv_ornt_aff(ornt, labels.shape)
    labels = np.ascontiguousarray(nib.apply_orientation(labels, ornt))
    ct = np.ascontiguousarray(nib.apply_orientation(ct, ornt))
    assert "".join(nib.aff2axcodes(affine)) == axes
    case = write_case(tmp_path / "in", "a", labels, ct, affine)
    nib.save(nib.Nifti1Image(labels, affine), os.path.join(case, "combined_labels.nii.gz"))
    run(case, tmp_path / "out" / "a")
    engine.process_case(str(tmp_path / "in"), str(tmp_path / "in"), str(tmp_path / "alone"), "a")
    assert check_case(str(tmp_path / "out" / "a"), str(tmp_path / "alone" / "a")) == []


def test_checker_finds_one_changed_voxel(tmp_path, spine):
    case = write_case(tmp_path / "in", "a", *spine)
    nib.save(nib.Nifti1Image(spine[0], RAS), os.path.join(case, "combined_labels.nii.gz"))
    run(case, tmp_path / "out" / "a")
    engine.process_case(str(tmp_path / "in"), str(tmp_path / "in"), str(tmp_path / "alone"), "a")
    path = tmp_path / "out" / "a" / "segmentations" / "vertebrae_L3.nii.gz"
    mask = load(path).copy()
    mask[0, 0, 0] = 1
    nib.save(nib.Nifti1Image(mask, RAS), path)
    found = check_case(str(tmp_path / "out" / "a"), str(tmp_path / "alone" / "a"))
    assert len(found) == 1 and "vertebrae_L3" in found[0]


def test_scaled_ct_gives_the_same_hu(tmp_path, spine):
    ct = spine[1] // 2 * 2
    img = nib.Nifti1Image(((ct + 1024) // 2).astype(np.uint16), RAS)
    img.header.set_slope_inter(2, -1024)
    nib.save(img, tmp_path / "ct.nii.gz")
    got = adapter.read_ct(str(tmp_path / "ct.nii.gz"), nib.Nifti1Image(spine[0], RAS))
    assert got.dtype == np.int16 and np.array_equal(got, ct)


# ------------------------------------------------------------------ output layout
def test_output_layout_and_other_organs(tmp_path, spine):
    labels, ct = spine
    liver = np.zeros(labels.shape, bool)
    liver[2:12, 30:50, 20:60] = True
    case = write_case(tmp_path / "in", "a", labels, ct, others={"liver": liver, "my_organ": liver})
    report = run(case, tmp_path / "out")
    folder = tmp_path / "out" / "segmentations"
    assert sorted(os.listdir(tmp_path / "out")) == ["combined_labels.nii.gz", "segmentations",
                                                    adapter.REPORT_NAME]
    assert len(os.listdir(folder)) == 26                        # 24 levels and the two others
    for organ in ("liver", "my_organ"):
        with open(os.path.join(case, "segmentations", f"{organ}.nii.gz"), "rb") as f:
            assert f.read() == (folder / f"{organ}.nii.gz").read_bytes()
    combined = load(tmp_path / "out" / "combined_labels.nii.gz")
    assert np.array_equal(combined == IDS["liver"], liver)
    for name in adapter.LEVELS:
        assert np.array_equal(combined == IDS[name], load(folder / f"{name}.nii.gz") == 1)
        assert report["label_map"][name] == IDS[name]
    assert json.loads((tmp_path / "out" / adapter.REPORT_NAME).read_text())["case"] == "a"


def test_missing_masks_are_empty_and_reported(tmp_path, spine):
    skip = ("vertebrae_C1", "vertebrae_C2")
    report = run(write_case(tmp_path / "in", "a", *spine, skip=skip), tmp_path / "out")
    assert sorted(report["missing_input_masks"]) == sorted(skip)
    assert not load(tmp_path / "out" / "segmentations" / "vertebrae_C1.nii.gz").any()


def test_case_without_vertebrae_needs_no_ct(tmp_path, spine):
    report = run(write_case(tmp_path / "in", "a", np.zeros_like(spine[0]), None), tmp_path / "out")
    assert report["status"] == "no_vertebrae"
    assert not load(tmp_path / "out" / "combined_labels.nii.gz").any()


# ------------------------------------------------------------------ bad input
def break_ct_missing(case):
    os.remove(os.path.join(case, "ct.nii.gz"))


def break_ct_grid(case):
    path = os.path.join(case, "ct.nii.gz")
    nib.save(nib.Nifti1Image(load(path)[..., :-1], RAS), path)


def break_mask_values(case):
    path = os.path.join(case, "segmentations", "vertebrae_L5.nii.gz")
    nib.save(nib.Nifti1Image((load(path) * 2).astype(np.uint8), RAS), path)


def break_mask_overlap(case):
    folder = os.path.join(case, "segmentations")
    shutil.copy(os.path.join(folder, "vertebrae_L5.nii.gz"),
                os.path.join(folder, "vertebrae_L4.nii.gz"))


def break_other_organ(case):
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4), np.uint8), RAS),
             os.path.join(case, "segmentations", "liver.nii.gz"))


@pytest.mark.parametrize("damage, error", [
    (break_ct_missing, FileNotFoundError), (break_ct_grid, ValueError),
    (break_mask_values, ValueError), (break_mask_overlap, ValueError),
    (break_other_organ, ValueError)])
def test_bad_input_raises_before_the_engine_and_writes_nothing(tmp_path, spine, monkeypatch,
                                                               damage, error):
    case = write_case(tmp_path / "in", "a", *spine)
    damage(case)
    monkeypatch.setattr(engine, "refine", lambda *a, **k: pytest.fail("the engine was started"))
    with pytest.raises(error):
        run(case, tmp_path / "out" / "a")
    assert not (tmp_path / "out").exists()


def test_failure_while_writing_leaves_no_output(tmp_path, spine, monkeypatch):
    def full_disk(data, reference, path):
        raise OSError("disk full")
    monkeypatch.setattr(adapter, "save", full_disk)
    with pytest.raises(OSError):
        run(write_case(tmp_path / "in", "a", *spine), tmp_path / "out" / "a")
    assert os.listdir(tmp_path / "out") == []


def test_rename_is_tried_again_when_a_file_is_briefly_locked(tmp_path, monkeypatch):
    (tmp_path / "work").mkdir()
    rename, calls = os.rename, []

    def locked_twice(a, b):
        calls.append(a)
        if len(calls) < 3:
            raise PermissionError("in use")
        rename(a, b)
    monkeypatch.setattr(adapter.os, "rename", locked_twice)
    monkeypatch.setattr(adapter.time, "sleep", lambda seconds: None)
    adapter.publish(str(tmp_path / "work"), str(tmp_path / "done"))
    assert len(calls) == 3 and (tmp_path / "done").is_dir()


def test_existing_output_and_overlapping_paths_are_refused(tmp_path, spine):
    case = write_case(tmp_path / "in", "a", *spine)
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        run(case, tmp_path / "out")
    for bad in (case, os.path.join(case, "new"), str(tmp_path / "in")):
        with pytest.raises(ValueError):
            run(case, bad)


# ------------------------------------------------------------------ main.py
def test_main_batch_continues_after_a_bad_case(tmp_path, spine):
    labels, ct = spine
    for name in ("good_1", "good_2", "no_ct"):
        write_case(tmp_path / "in", name, labels, None if name == "no_ct" else ct)
    done = subprocess.run(
        [sys.executable, "main.py", "--vertebrae_engine", "shapekit_saker", "--vertebrae_only",
         "--input_folder", str(tmp_path / "in"), "--output_folder", str(tmp_path / "out"),
         "--log_folder", str(tmp_path / "log"), "--cpu_count", "2"],
        cwd=REPO, capture_output=True, text=True, timeout=600)
    assert done.returncode == 1, done.stderr
    assert "Failed cases: no_ct" in done.stdout
    assert sorted(os.listdir(tmp_path / "out")) == ["good_1", "good_2"]
    result = read_result(tmp_path / "out" / "good_1")
    assert np.mean(result[labels > 0] == labels[labels > 0]) > 0.99


def test_main_requires_vertebrae_only(tmp_path):
    done = subprocess.run(
        [sys.executable, "main.py", "--vertebrae_engine", "shapekit_saker",
         "--input_folder", str(tmp_path), "--output_folder", str(tmp_path / "out"),
         "--log_folder", str(tmp_path / "log")],
        cwd=REPO, capture_output=True, text=True, timeout=600)
    assert done.returncode == 2 and "requires --vertebrae_only" in done.stderr
