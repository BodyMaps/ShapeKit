"""Native-grid case adapter for CT disc alignment and posterior propagation."""

import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from threadpoolctl import threadpool_limits

from . import vertebrae_disc_geodesic_engine as engine
from .vertebrae_ct_refinement import (
    binary,
    check_grid,
    check_orientation,
    disjoint,
    save,
)

NAMES = tuple(f"vertebrae_{name}" for name in engine.NAMES)


def _check(image, reference, name):
    check_grid(image, reference, name)
    check_orientation(image)
    if not np.allclose(image.header.get_zooms(), reference.header.get_zooms(), rtol=0, atol=1e-5):
        raise ValueError(f"Spacing mismatch: {name}")


def _load(segdir, ct):
    # Match NIfTI storage order for streaming masks and writing axial planes.
    raw = np.zeros(ct.shape, np.uint8, order="F")
    references = {}
    extras = []
    for k, name in enumerate(NAMES, 1):
        path = segdir / f"{name}.nii.gz"
        if not path.is_file():
            continue
        image = nib.load(path)
        _check(image, ct, name)
        mask = binary(image, name).ravel(order="F")
        flat = raw.ravel(order="F")
        if flat[mask].any():
            raise ValueError(f"Overlapping vertebra masks: {name}")
        flat[mask] = k
        references[name] = image
    for path in segdir.glob("*.nii.gz"):
        if path.name[:-7] not in NAMES:
            extras.append(path)
    return raw, references, extras


def _refine_native(raw, image):
    # Read compressed CT once. Only convert the foreground crop to float32.
    volume = np.asanyarray(image.dataobj)
    if not np.isfinite(volume).all():
        raise ValueError("CT contains non-finite intensities")
    if not raw.any():
        return {"reason": "empty vertebra masks"}
    if nib.aff2axcodes(image.affine)[0] == "L":
        raw, volume = raw[::-1], volume[::-1]
    box = []
    for axis, length in enumerate(raw.shape):
        indices = np.flatnonzero(raw.any(axis=tuple(i for i in range(3) if i != axis)))
        box.append(slice(max(0, indices[0] - 4), min(length, indices[-1] + 5)))
    box = tuple(box)
    ct = np.asarray(volume[box], dtype=np.float32)
    del volume
    spacing = np.asarray(image.header.get_zooms(), dtype=float)
    with threadpool_limits(limits=1):
        refined, report = engine.refine(raw[box].copy(), ct, spacing)
    raw[box] = refined
    report["crop_ras"] = [[int(b.start), int(b.stop)] for b in box]
    return report


def _write(stage, folder, raw, references, extras, ct, ids):
    segdir = stage / folder
    segdir.mkdir()
    reference = next(iter(references.values()), ct)
    lut = np.array([0] + [ids[n] for n in NAMES], dtype=np.uint8 if max(ids.values()) <= 255 else np.uint16)
    combined = lut[raw]
    for k, name in enumerate(NAMES, 1):
        save((raw == k).astype(np.uint8), references.get(name, reference), segdir / f"{name}.nii.gz")
    occupied = raw != 0 if extras else None
    for path in extras:
        other = nib.load(path)
        _check(other, ct, path.name)
        mask = binary(other, path.name)
        if np.any(occupied & mask):
            raise ValueError(f"Overlapping organ masks: {path.name}")
        occupied |= mask
        shutil.copy2(path, segdir / path.name)
        name = path.name[:-7]
        if name in ids:
            combined[mask] = ids[name]
    save(combined, reference, stage / "combined_labels.nii.gz")


def process_case(input_path, output_path, ct_path, class_map, subfolder_name="segmentations"):
    """Publish a complete case by a same-filesystem directory rename."""
    start = time.monotonic()
    source, output = Path(input_path).resolve(), Path(output_path).resolve()
    if not ct_path or not Path(ct_path).is_file():
        raise FileNotFoundError(f"Matching CT required: {ct_path}")
    if not disjoint(source, output) or not disjoint(Path(ct_path).resolve(), output):
        raise ValueError("Input and output must be disjoint")
    if output.exists():
        raise FileExistsError(output)
    if subfolder_name in ("", ".", "..") or Path(subfolder_name).name != subfolder_name:
        raise ValueError("Invalid segmentation subfolder")
    segdir = source / subfolder_name
    if not segdir.is_dir():
        raise FileNotFoundError(segdir)
    if any(type(k) is not int or not 1 <= k <= 65535 for k in class_map):
        raise ValueError("Expected positive uint16 IDs")
    ids = {name: k for k, name in class_map.items()}
    if len(ids) != len(class_map) or not set(NAMES).issubset(ids):
        raise ValueError("Expected unique names and all vertebra mappings")
    ct = nib.load(ct_path)
    _check(ct, ct, "CT")
    raw, references, extras = _load(segdir, ct)
    report = _refine_native(raw, ct)
    report.update(
        missing_masks=[n for n in NAMES if n not in references], label_map={name: ids[name] for name in NAMES}
    )
    staging = output.parent / ".incomplete"
    staging.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=staging, prefix="case-") as temporary:
        stage = Path(temporary) / "case"
        stage.mkdir()
        _write(stage, subfolder_name, raw, references, extras, ct, ids)
        report["worker_pid"] = os.getpid()
        report["runtime_seconds"] = time.monotonic() - start
        (stage / "disc_geodesic.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        stage.rename(output)
    return report
