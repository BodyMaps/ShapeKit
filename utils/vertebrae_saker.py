"""ShapeKit adapter for the shapekit_saker vertebrae engine.

The engine (vertebrae_saker_engine.py) is the standalone SuPreM warm-up script, unchanged.
This file only connects it to ShapeKit: it reads one mask per vertebra, runs the engine on
the case, and writes ShapeKit's output layout plus a JSON report with review flags.
"""
import hashlib
import json
import logging
import os
import shutil
import time
import uuid

import nibabel as nib
import numpy as np

from . import vertebrae_saker_engine as engine

REPORT_NAME = "vertebrae_saker_report.json"
LEVELS = {f"vertebrae_{name}": label for label, name in enumerate(engine.NAMES) if label}
LARGE_LOSS = 0.02            # flag a case if more than this share of the labelled volume was removed

log = logging.getLogger(__name__)


def engine_sha256():
    """Hash of the engine file, the same with Unix and Windows line endings."""
    with open(engine.__file__, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def same_grid(a, b):
    return a.shape == b.shape and np.allclose(a.affine, b.affine, rtol=0, atol=1e-3)


def read_mask(path, reference=None):
    """One binary mask as a boolean array, together with its image."""
    img = nib.load(path)
    if len(img.shape) != 3:
        raise ValueError(f"{path}: expected a 3D mask, got shape {img.shape}")
    if reference is not None and not same_grid(img, reference):
        raise ValueError(f"{path}: not on the same grid as the other masks")
    data = np.asarray(img.dataobj)
    mask = data == 1
    if not np.all(mask | (data == 0)):
        raise ValueError(f"{path}: expected a binary mask with values 0 and 1")
    return img, mask


def read_labels(folder):
    """Merge the 24 vertebra masks into one map with the engine's labels (1 = L5 .. 24 = C1)."""
    reference, labels, missing = None, None, []
    for name, label in LEVELS.items():
        path = os.path.join(folder, f"{name}.nii.gz")
        if not os.path.isfile(path):
            missing.append(name)
            continue
        img, mask = read_mask(path, reference)
        if reference is None:
            reference, labels = img, np.zeros(img.shape, np.uint8)
        if labels[mask].any():
            raise ValueError(f"{path}: overlaps another vertebra mask")
        labels[mask] = label
    if reference is None:
        raise FileNotFoundError(f"no vertebra masks in {folder}")
    return reference, labels, missing


def read_others(folder, reference, class_map):
    """Class IDs of all other organs in one map. On overlap the higher ID wins, as in ShapeKit."""
    others = np.zeros(reference.shape, np.uint8 if max(class_map) < 256 else np.uint16)
    for index, name in sorted(class_map.items()):
        path = os.path.join(folder, f"{name}.nii.gz")
        if name not in LEVELS and os.path.isfile(path):
            others[read_mask(path, reference)[1]] = index
    return others


def read_ct(ct_path, reference):
    """The CT in HU as int16. The engine finds the discs on it, so it is required."""
    if not ct_path or not os.path.isfile(ct_path):
        raise FileNotFoundError(f"shapekit_saker needs the CT of the case: {ct_path}")
    img = nib.load(ct_path)
    if not same_grid(img, reference):
        raise ValueError(f"{ct_path}: CT and masks are not on the same grid")
    stored, slope, inter = img.dataobj.get_unscaled(), img.dataobj.slope, img.dataobj.inter
    if stored.dtype == np.int16 and slope == 1 and inter == 0:
        return np.asarray(stored)
    ct = np.empty(stored.shape, np.int16)
    for z in range(stored.shape[2]):            # slice by slice: a whole-body CT is large
        hu = np.nan_to_num(stored[..., z].astype(np.float32) * slope + inter, nan=-1024)
        ct[..., z] = np.clip(np.rint(hu), -32768, 32767)
    return ct


def refine_labels(labels, ct, reference):
    """Run the engine in RAS orientation and return the result on the original grid."""
    to_ras = nib.io_orientation(reference.affine)
    zoom = np.zeros(3)
    zoom[to_ras[:, 0].astype(int)] = reference.header.get_zooms()[:3]
    seg = np.ascontiguousarray(nib.apply_orientation(labels, to_ras))
    stats = {}
    new = engine.refine(seg, nib.apply_orientation(ct, to_ras), zoom, stats)
    stats["before"], stats["after"] = engine.describe(seg, zoom), engine.describe(new, zoom)
    new = nib.apply_orientation(new, engine.inverse_orientation(to_ras))
    return np.ascontiguousarray(new).astype(np.uint8), stats


def review_flags(stats, lost):
    """Reasons why a person should look at this case. No flag does not prove the names right."""
    flags = []
    if stats.get("warning"):
        flags.append(stats["warning"])
    elif not {"L5", "C2"} & {body["name"] for body in stats["bodies"]}:
        flags.append("neither L5 nor C2 is in view, so the names have no fixed end to count from")
    if lost > LARGE_LOSS:
        flags.append(f"{lost:.0%} of the labelled volume was removed")
    gone = [name for name in stats["before"] if name not in stats["after"]]
    if gone:
        flags.append("no longer present: " + ", ".join(gone))
    return flags


def save(data, reference, path):
    header = reference.header.copy()
    header.set_data_dtype(data.dtype)
    header.set_slope_inter(1, 0)
    nib.save(nib.Nifti1Image(data, reference.affine, header), path)


def publish(work, target):
    """Rename the finished folder. Windows can refuse for a moment while a virus scanner reads it."""
    for wait in (0.5, 1, 2, 4, None):
        try:
            return os.rename(work, target)
        except PermissionError:
            if wait is None or os.path.exists(target):
                raise
            time.sleep(wait)


def check_paths(input_path, output_path, ct_path, class_map, subfolder_name):
    source, target = os.path.realpath(input_path), os.path.realpath(output_path)
    for used in [source] + ([os.path.realpath(ct_path)] if ct_path else []):
        for inner, outer in ((used, target), (target, used)):
            if inner == outer or inner.startswith(outer + os.sep):
                raise ValueError("the output folder must be separate from the input and the CT")
    if os.path.exists(target):
        raise FileExistsError(f"output already exists, nothing was overwritten: {target}")
    if subfolder_name != os.path.basename(subfolder_name) or subfolder_name in ("", ".", ".."):
        raise ValueError(f"subfolder_name must be a plain folder name: {subfolder_name!r}")
    absent = set(LEVELS) - set(class_map.values())
    if absent:
        raise ValueError(f"class_map does not list {', '.join(sorted(absent))}")
    if min(class_map) < 1 or max(class_map) > 65535 or len(set(class_map.values())) != len(class_map):
        raise ValueError("class_map needs unique names and IDs between 1 and 65535")
    return source, target


def process_case(input_path, output_path, ct_path, class_map, subfolder_name="segmentations"):
    """Refine the vertebrae of one case and write it to a new folder.

    Masks of other organs are copied as they are. The result is written to a temporary folder
    and renamed at the end, so a finished output folder is always complete. Any problem raises
    an error: main.py then reports the case as failed and continues with the others.
    """
    start = time.time()
    source, target = check_paths(input_path, output_path, ct_path, class_map, subfolder_name)
    case, folder = os.path.basename(source), os.path.join(source, subfolder_name)
    ids = {name: index for index, name in class_map.items()}

    # read and check everything first, so that a broken file fails before the slow part
    reference, before, missing = read_labels(folder)
    combined = read_others(folder, reference, class_map)
    if before.any():
        after, stats = refine_labels(before, read_ct(ct_path, reference), reference)
        lost = np.count_nonzero((before > 0) & (after == 0)) / np.count_nonzero(before)
        flags = review_flags(stats, lost)
        status = "cleaned_not_renumbered" if stats.get("warning") else "refined"
    else:
        after, stats, status, flags = before, {}, "no_vertebrae", []

    os.makedirs(os.path.dirname(target), exist_ok=True)
    work = os.path.join(os.path.dirname(target), f".{os.path.basename(target)}-{uuid.uuid4().hex[:8]}")
    os.mkdir(work)                      # not mkdtemp: that would make the results private
    try:
        out = os.path.join(work, subfolder_name)
        os.makedirs(out)
        for file in sorted(os.listdir(folder)):
            if file.endswith(".nii.gz") and file[:-7] not in LEVELS:
                shutil.copy2(os.path.join(folder, file), out)
        to_id = np.zeros(len(engine.NAMES), combined.dtype)
        for name, label in LEVELS.items():
            to_id[label] = ids[name]
            save((after == label).astype(np.uint8), reference, os.path.join(out, f"{name}.nii.gz"))
        np.maximum(combined, to_id[after], out=combined)
        save(combined, reference, os.path.join(work, "combined_labels.nii.gz"))
        report = dict(case=case, status=status, review=flags, missing_input_masks=missing,
                      seconds=round(time.time() - start, 1), engine_sha256=engine_sha256(),
                      label_map={name: ids[name] for name in LEVELS},
                      voxels_changed=int(np.count_nonzero(before != after)), **stats)
        with open(os.path.join(work, REPORT_NAME), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        publish(work, target)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    log.info("[ShapeKit-Saker] %s: %s in %.0f s", case, status, report["seconds"])
    for flag in flags:
        log.warning("[ShapeKit-Saker] %s: please review, %s", case, flag)
    return report
