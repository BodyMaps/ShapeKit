"""Adapter tests use synthetic data; they are not clinical validation."""
import nibabel as nib
import numpy as np
import pytest
from utils import vertebrae_sanghati as a

MAP = {100+i: name for i, name in enumerate(a.NAMES, 1)}


def make_case(tmp_path, empty=False, affine=None):
    src = tmp_path / "input"
    seg = src / "segmentations"
    seg.mkdir(parents=True)
    affine = np.eye(4) if affine is None else affine
    vol = np.zeros((24, 26, 28), np.uint8)
    for i, name in enumerate(a.NAMES):
        data = vol.copy()
        if not empty and i == 0:
            data[5:17, 5:17, 5:17] = 1
        nib.save(nib.Nifti1Image(data, affine), seg / (name + ".nii.gz"))
    return src


@pytest.mark.parametrize("empty", [True, False])
@pytest.mark.parametrize("flipped", [True, False])
def test_native_output(tmp_path, empty, flipped):
    affine = np.diag([-1., 1., -1., 1.]) if flipped else np.eye(4)
    src = make_case(tmp_path, empty, affine)
    dst = tmp_path / "output"
    r = a.process_case(src, dst, None, MAP)
    assert r["ct_used"] is False
    assert r["status"] == ("empty_input" if empty else "processed")
    assert len(list((dst / "segmentations").glob("*.nii.gz"))) == 24
    for name in a.NAMES:
        x, y = [nib.load(p / "segmentations" / (name + ".nii.gz")) for p in (src, dst)]
        np.testing.assert_array_equal(np.asanyarray(x.dataobj), np.asanyarray(y.dataobj))
        np.testing.assert_allclose(x.affine, y.affine)
    comb = np.asanyarray(nib.load(dst / "combined_labels.nii.gz").dataobj)
    assert set(np.unique(comb)) == ({0} if empty else {0, 101})


@pytest.mark.parametrize("defect", ["missing", "overlap", "nonbinary", "affine"])
def test_reject_invalid_input(tmp_path, defect):
    src = make_case(tmp_path)
    p = src / "segmentations" / (a.NAMES[1] + ".nii.gz")
    arr = np.zeros((24, 26, 28), np.uint8)
    affine = np.eye(4)
    if defect == "missing":
        p.unlink()
    else:
        if defect == "overlap":
            arr[5:17, 5:17, 5:17] = 1
        elif defect == "nonbinary":
            arr[0, 0, 0] = 2
        else:
            affine[0, 3] = 10
        nib.save(nib.Nifti1Image(arr, affine), p)
    dst = tmp_path / "output"
    with pytest.raises((ValueError, FileNotFoundError)):
        a.process_case(src, dst, None, MAP)
    assert not dst.exists()


def test_prevent_overwrite(tmp_path):
    src = make_case(tmp_path)
    with pytest.raises(ValueError):
        a.process_case(src, src, None, MAP)
    dst = tmp_path / "output"
    dst.mkdir()
    with pytest.raises(FileExistsError):
        a.process_case(src, dst, None, MAP)


def test_engine_failure(tmp_path, monkeypatch):
    src = make_case(tmp_path)
    def fail(*args):
        raise RuntimeError("simulated engine failure")
    monkeypatch.setattr(a.engine, "refine", fail)
    dst = tmp_path / "output"
    with pytest.raises(RuntimeError):
        a.process_case(src, dst, None, MAP)
    assert not dst.exists()


def test_bad_map():
    with pytest.raises(ValueError):
        a.label_lookup({})
