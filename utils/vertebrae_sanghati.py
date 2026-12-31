"""ShapeKit adapter for the evaluated SpineRefine-QC geometry-only engine."""
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel import orientations as ornt

from . import vertebrae_sanghati_engine as engine

ENGINE_SHA256 = "f8e3324a50263d4ba5b7138df7f0f6388229405e1a41f3b3558d94f519aa10ef"
NAMES = tuple("vertebrae_" + level for level in engine.LEVELS)


def label_lookup(class_map):
    """Map engine-local IDs 1..24 to the repository's numeric IDs."""
    lut = [0]
    for name in NAMES:
        ids = [int(k) for k, v in class_map.items() if v == name]
        if len(ids) != 1 or not 0 < ids[0] <= 32767:
            raise ValueError(f"Invalid class_map entry for {name}")
        lut.append(ids[0])
    if len(set(lut)) != len(lut):
        raise ValueError("Duplicate vertebra IDs in class_map")
    return np.asarray(lut, dtype=np.int16)


def _image(array, reference, dtype):
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    header.set_slope_inter(1, 0)
    image = nib.Nifti1Image(array.astype(dtype, copy=False), reference.affine, header)
    # Preserve explicit qform/sform and their codes.
    for getter, setter in [(reference.get_qform, image.set_qform),
                           (reference.get_sform, image.set_sform)]:
        matrix, code = getter(coded=True)
        setter(matrix, code=int(code))
    return image


def _read_masks(folder):
    ref = None
    lab = None
    paths = []
    for i, name in enumerate(NAMES, 1):
        path = folder / (name + ".nii.gz")
        im = nib.load(path)
        if len(im.shape) != 3 or not np.isfinite(im.affine).all():
            raise ValueError(f"Invalid 3D image: {path}")
        if ref is None:
            ref = im
            lab = np.zeros(im.shape, dtype=np.int16)
            if not np.all(np.isfinite(im.header.get_zooms()[:3])) or min(im.header.get_zooms()[:3]) <= 0:
                raise ValueError("Invalid spacing")
        if im.shape != ref.shape or not np.allclose(im.affine, ref.affine, rtol=0, atol=1e-5):
            raise ValueError(f"Mask grid mismatch: {path}")
        data = np.asanyarray(im.dataobj)
        if not np.all((data == 0) | (data == 1)):
            raise ValueError(f"Nonbinary mask: {path}")
        mask = data == 1
        if np.any(lab[mask]):
            raise ValueError(f"Overlapping mask: {path}")
        lab[mask] = i
        paths.append(path)
    return lab, ref, paths


def refine_native(lab, reference):
    """Use the same RAS conversion and spacing as the submitted run_case."""
    to_ras = ornt.io_orientation(reference.affine)
    if not np.isfinite(to_ras).all():
        raise ValueError("Invalid spatial orientation")
    ras = ornt.apply_orientation(lab, to_ras)
    spacing = np.empty(3)
    spacing[to_ras[:, 0].astype(int)] = reference.header.get_zooms()[:3]
    out, log = engine.refine(ras.copy(), spacing)
    back = ornt.ornt_transform(np.array([[0, 1], [1, 1], [2, 1]]), to_ras)
    out = ornt.apply_orientation(out, back)
    if out.shape != lab.shape or not np.all((out >= 0) & (out <= 24)) or out.dtype.kind not in "iu":
        raise RuntimeError("Invalid engine output")
    if np.any((out > 0) & (lab == 0)):
        raise RuntimeError("Engine added foreground")
    return out, log


def process_case(input_path, output_path, ct_path, class_map, subfolder_name="segmentations"):
    """Process one case, never mutate inputs, publish complete output atomically.

    CT is not used. Malformed inputs or failed refinements raise an error.
    Empty, valid masks are exported unchanged with an explicit status.
    """
    start = time.monotonic()
    src, dst = Path(input_path).resolve(), Path(output_path).resolve()
    if src == dst or src in dst.parents or dst in src.parents:
        raise ValueError("Input and output cases must be disjoint")
    if dst.exists():
        raise FileExistsError(f"Output already exists: {dst}")
    if Path(subfolder_name).is_absolute() or ".." in Path(subfolder_name).parts:
        raise ValueError("Invalid segmentation subfolder")
    if hashlib.sha256(Path(engine.__file__).read_bytes()).hexdigest() != ENGINE_SHA256:
        raise RuntimeError("Evaluated engine hash mismatch")
    lut = label_lookup(class_map)
    lab, ref, paths = _read_masks(src / subfolder_name)
    # Original warmup uses combined_labels as geometry reference when present.
    # Its labels are not trusted as source labels; the per-level masks are.
    combined = src / "combined_labels.nii.gz"
    if combined.is_file():
        candidate = nib.load(combined)
        if candidate.shape != ref.shape or not np.allclose(candidate.affine, ref.affine, rtol=0, atol=1e-5):
            raise ValueError("Combined-map grid mismatch")
        if not np.allclose(candidate.header.get_zooms()[:3], ref.header.get_zooms()[:3], rtol=0, atol=1e-5):
            raise ValueError("Combined-map spacing mismatch")
        ref = candidate
    out, edits = refine_native(lab, ref)
    report = {
        "engine": "shapekit_sanghati", "engine_sha256": ENGINE_SHA256,
        "case": src.name, "status": "processed" if lab.any() else "empty_input",
        "ct_used": False, "input_foreground": int(np.count_nonzero(lab)),
        "renamed_voxels": int(np.count_nonzero((lab != out) & (out > 0))),
        "deleted_voxels": int(np.count_nonzero((lab > 0) & (out == 0))),
        "edits": edits,
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="." + dst.name + "-", dir=dst.parent))
    try:
        seg = stage / subfolder_name
        seg.mkdir(parents=True)
        for i, path in enumerate(paths, 1):
            im = nib.load(path)
            nib.save(_image(out == i, im, np.uint8), seg / path.name)
        nib.save(_image(lut[out], ref, np.int16), stage / "combined_labels.nii.gz")
        report["elapsed_seconds"] = round(time.monotonic() - start, 3)
        (stage / "vertebrae_sanghati_report.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(dst)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return report
