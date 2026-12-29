"""Postprocessing for SuPreM vertebrae predictions (24 labels, L5 = 1 ... C1 = 24).

Usage:
    python postprocessing_vertebrae.py --pred_dir AbdomenAtlasDemoPredict_raw \
        --ct_dir AbdomenAtlasDemo --out_dir AbdomenAtlasDemoPredict

For every case in pred_dir it reads combined_labels.nii.gz, fixes the errors below and writes
out_dir/<case>/combined_labels.nii.gz plus out_dir/<case>/segmentations/vertebrae_<name>.nii.gz
(all 24 files, an empty mask if a vertebra is missing). Shape, affine and header are copied
from the input files. The input folder is only read, never changed.

Steps (each one is a function below):
  1. remove_islands      - blobs that are not attached to the spine and are too small to be a vertebra
  2. relabel_levels      - vertebral bodies that got the wrong number, or two numbers mixed in one
                           body (the model "miscounts" a few levels). Only runs when the bodies can
                           be separated cleanly, otherwise it does nothing.
  3. merge_fragments     - pieces of a label that are cut off from the main part of that vertebra

Everything is in mm, no case names or slice numbers. CPU only, numpy/scipy/nibabel.
"""
import argparse
import os

import nibabel as nib
import numpy as np
from scipy import ndimage

# label id = index + 1, same order as SuPreM/direct_inference/dataset/dataloader_test.py
NAMES = ["L5", "L4", "L3", "L2", "L1",
         "T12", "T11", "T10", "T9", "T8", "T7", "T6", "T5", "T4", "T3", "T2", "T1",
         "C7", "C6", "C5", "C4", "C3", "C2", "C1"]

# The smallest vertebra (C1) is about 10 cm3. A loose blob 10x smaller cannot be a whole vertebra.
MIN_ISLAND_MM3 = 1000.0
# Erosion radius used to cut the thin bridges between neighbouring vertebrae (disc space, facet
# joints) so each vertebral body becomes its own piece. Works when slices are thin (< ~1.5 mm).
CORE_EROSION_MM = 4.5
MIN_CORE_MM3 = 200.0        # eroded pieces smaller than this are ignored when finding bodies
BODY_AP_MM = 20.0           # posterior elements sit >20 mm behind the body at the same height
Z_NEAR_MM = 10.0            # "same height" = within 10 mm (about half a body height)
GAP_RATIO = (0.5, 1.6)      # allowed body-to-body spacing compared with the neighbouring spacings
MAX_HEIGHT_RATIO = 1.6      # a "body" much taller than its neighbours is two bodies stuck together
MIN_AGREEMENT = 0.75        # relabel only if most levels already agree with the model
LOG_MIN_MM3 = 100.0         # smaller changes are only counted in the log, not listed one by one

CONN26 = np.ones((3, 3, 3), bool)


def voxel_mm3(zooms):
    return float(np.prod(zooms))


def spine_box(lab, margin=3):
    """Bounding box (slices) of all vertebra labels, so we do not process the whole CT."""
    boxes = [b for b in ndimage.find_objects(lab) if b is not None]
    if not boxes:
        return None
    return tuple(slice(max(min(b[i].start for b in boxes) - margin, 0),
                       min(max(b[i].stop for b in boxes) + margin, lab.shape[i])) for i in range(3))


def ball(radius_mm, zooms):
    """Ellipsoid structuring element of radius_mm in physical units (voxels can be anisotropic)."""
    rad = np.maximum(np.floor(radius_mm / np.asarray(zooms)).astype(int), 0)
    g = np.ogrid[tuple(slice(-n, n + 1) for n in rad)]
    return sum((gi * z / radius_mm) ** 2 for gi, z in zip(g, zooms)) <= 1.0


def remove_islands(lab, zooms, log):
    """Step 1. Delete blobs that are not connected to any other vertebra label and are smaller
    than MIN_ISLAND_MM3. The spine is one connected column, so a small loose blob (for example
    a "C1" speck in the pelvis) is a false positive."""
    cc, _ = ndimage.label(lab > 0, structure=CONN26)
    sizes = np.bincount(cc.ravel())[1:] * voxel_mm3(zooms)
    small = []
    for i in np.nonzero(sizes < MIN_ISLAND_MM3)[0]:
        blob = cc == i + 1
        names = sorted({NAMES[k - 1] for k in np.unique(lab[blob])})
        lab[blob] = 0
        if sizes[i] >= LOG_MIN_MM3:
            log.append(f"remove_islands: removed loose blob {sizes[i]:.0f} mm3 ({'/'.join(names)})")
        else:
            small.append(sizes[i])
    if small:
        log.append(f"remove_islands: removed {len(small)} tiny loose blobs ({sum(small):.0f} mm3 in total)")
    return lab


def find_levels(lab, affine, zooms):
    """Split the spine into vertebral bodies ("levels"), ordered from inferior to superior.

    Erode the union mask so neighbouring vertebrae come apart, keep the eroded pieces that sit at
    the front of the spine (bodies; spinous processes are far behind), and group pieces at the same
    height into one level (C1 has two lateral masses, cervical articular pillars, ...).
    Returns the core image and a list of levels (dicts with z, height, core ids, label votes)."""
    core_mask = ndimage.binary_erosion(lab > 0, structure=ball(CORE_EROSION_MM, zooms))
    cores, n = ndimage.label(core_mask, structure=CONN26)
    if n == 0:
        return cores, []
    ids = np.arange(1, n + 1)
    vol = ndimage.sum_labels(core_mask, cores, ids) * voxel_mm3(zooms)
    com = np.array(ndimage.center_of_mass(core_mask, cores, ids)).reshape(-1, 3)
    world = (affine[:3, :3] @ com.T).T + affine[:3, 3]
    info = []
    for i, box in enumerate(ndimage.find_objects(cores)):
        if vol[i] < MIN_CORE_MM3:
            continue
        corners = np.array([[[s.start, s.stop - 1][c] for s, c in zip(box, idx)]
                            for idx in np.ndindex(2, 2, 2)])
        zs = (affine[2, :3] @ corners.T) + affine[2, 3]
        info.append({"id": i + 1, "vol": vol[i], "y": world[i, 1], "z": world[i, 2],
                     "zmin": zs.min(), "zmax": zs.max()})

    # body = the most anterior piece(s) at about its height (RAS world: +y is anterior). The window
    # is a bit larger than the piece itself, so a lamina lying at disc height is still compared
    # with the bodies just above and below it.
    bodies = []
    for c in info:
        same_height = [d["y"] for d in info if d["zmin"] - Z_NEAR_MM <= c["z"] <= d["zmax"] + Z_NEAR_MM]
        if c["y"] >= max(same_height + [c["y"]]) - BODY_AP_MM:
            bodies.append(c)

    # group pieces at the same height, biggest first
    levels = []
    for c in sorted(bodies, key=lambda d: -d["vol"]):
        for lv in levels:
            if lv["zmin"] <= c["z"] <= lv["zmax"]:
                lv["ids"].append(c["id"])
                break
        else:
            levels.append({"ids": [c["id"]], "z": c["z"], "zmin": c["zmin"], "zmax": c["zmax"]})
    levels.sort(key=lambda lv: lv["z"])

    for lv in levels:
        sel = np.isin(cores, lv["ids"])
        votes = np.bincount(lab[sel], minlength=25)[1:25].astype(float)
        lv["votes"] = votes / max(votes.sum(), 1)
        lv["height"] = lv["zmax"] - lv["zmin"]
    return cores, levels


def levels_are_clean(levels, log):
    """Safety gate for step 2: bodies must form a regular chain (no merged or missing body)."""
    n = len(levels)
    if n < 5 or n > len(NAMES):
        log.append(f"relabel_levels: skipped, found {n} bodies")
        return False
    z = np.array([lv["z"] for lv in levels])
    h = np.array([lv["height"] for lv in levels])
    gaps = np.diff(z)
    for i in range(n - 1):
        local = np.median(gaps[max(i - 2, 0):i + 3])
        if not GAP_RATIO[0] * local <= gaps[i] <= GAP_RATIO[1] * local:
            log.append(f"relabel_levels: skipped, irregular body spacing near z={z[i]:.0f} mm")
            return False
    for i in range(n):
        local = np.median(h[max(i - 2, 0):i + 3])
        # Two bodies stuck together are much taller AND carry two labels in similar amounts.
        # A tall body with one clear label is normal anatomy (C2 with its dens, big lumbar bodies).
        if h[i] > MAX_HEIGHT_RATIO * local and levels[i]["votes"].max() < 0.6:
            log.append(f"relabel_levels: skipped, body near z={z[i]:.0f} mm looks like two bodies merged")
            return False
    return True


def relabel_levels(lab, affine, zooms, log):
    """Step 2. Give consecutive numbers to consecutive vertebral bodies.

    Anatomy: going up the spine every body is the next vertebra, so labels must increase by exactly
    one from body to body. The model sometimes skips or repeats a number for a few levels and then
    catches up (two labels mixed inside one body, half of one vertebra missing). We try every start
    label s (body i gets s + i) and keep the one that agrees most with the model's own votes. If the
    model agrees with that sequence on most bodies (MIN_AGREEMENT), only the few disagreeing or mixed
    bodies are relabelled. The rest of each affected vertebra (posterior elements) takes the label of
    the body it is attached to, by growing the body labels through the mask."""
    cores, levels = find_levels(lab, affine, zooms)
    if not levels_are_clean(levels, log):
        return lab
    n = len(levels)
    votes = np.array([lv["votes"] for lv in levels])            # (n, 24)
    best_s, best_score = 0, -1.0
    for s in range(len(NAMES) - n + 1):
        score = votes[np.arange(n), s + np.arange(n)].sum()
        if score > best_score:
            best_s, best_score = s, score
    new = best_s + np.arange(n)                                  # 0-based label index per body
    model = votes.argmax(1)
    agree = float((new == model).mean())
    if agree < MIN_AGREEMENT:
        log.append(f"relabel_levels: skipped, best sequence agrees with the model on only {agree:.0%} of bodies")
        return lab
    changed = [i for i in range(n) if new[i] != model[i]]
    mixed = [i for i in range(n) if votes[i].max() < 0.9]
    todo = sorted(set(changed) | set(mixed))
    if not todo:
        log.append("relabel_levels: body sequence already consistent, nothing to do")
        return lab
    for i in changed:
        log.append(f"relabel_levels: body at z={levels[i]['z']:.0f} mm {NAMES[model[i]]} -> {NAMES[new[i]]}")

    # labels involved in the affected bodies; only voxels with these labels are rewritten
    involved = set()
    for i in todo:
        involved |= {int(k) + 1 for k in np.nonzero(votes[i] >= 0.05)[0]} | {int(new[i]) + 1}
    domain = np.isin(lab, sorted(involved))
    box = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in ndimage.find_objects(domain.astype(np.uint8))[0])
    domain = domain[box]
    seeds = np.zeros(domain.shape, np.uint8)
    for i, lv in enumerate(levels):
        if new[i] + 1 in involved:   # a vertebra outside the affected range must not take voxels
            seeds[np.isin(cores[box], lv["ids"])] = new[i] + 1
    grown = grow_within(seeds, domain)
    # Second pass: every non-body piece (lamina, spinous process) takes ONE label, the one most of it
    # got in the first pass, and we grow again. Otherwise two growth fronts can meet in the middle of
    # a spinous process and cut it in two; this way the border falls on the thin joints instead.
    body_ids = {i for lv in levels for i in lv["ids"]}
    cb = cores[box]
    for i, obj in enumerate(ndimage.find_objects(cb), start=1):
        if obj is None or i in body_ids:
            continue
        piece = (cb[obj] == i) & domain[obj]
        vals = grown[obj][piece]
        vals = vals[vals > 0]
        if vals.size:
            seeds[obj][piece] = np.bincount(vals).argmax()
    grown = grow_within(seeds, domain)
    sub = lab[box]                                               # view, edits go into lab
    before = sub.copy()
    sub[domain & (grown > 0)] = grown[domain & (grown > 0)]
    moved = int((before != sub).sum())
    log.append(f"relabel_levels: {len(changed)} bodies renumbered, {len(todo)} bodies cleaned, "
               f"{moved * voxel_mm3(zooms):.0f} mm3 relabelled (labels {', '.join(NAMES[k - 1] for k in sorted(involved))})")
    return lab


def grow_within(seeds, domain, max_iter=500):
    """Grow seed labels voxel by voxel inside domain (geodesic nearest seed). On a tie the higher
    label wins (grey dilation = max); this only affects single voxels on the border."""
    grown = seeds.copy()
    todo = domain & (grown == 0)
    cross = ndimage.generate_binary_structure(3, 1)
    for _ in range(max_iter):
        d = ndimage.grey_dilation(grown, footprint=cross)
        front = todo & (d > 0)
        if not front.any():
            break
        grown[front] = d[front]
        todo &= ~front
    return grown


def merge_fragments(lab, zooms, log, passes=3):
    """Step 3. One vertebra is one connected bone. For every label keep its largest part; any other
    part of that label is cut off from it, so it belongs to the vertebra it is touching: give it the
    neighbouring label with the largest contact. Small parts touching nothing are noise and removed;
    big isolated parts are kept (could be real bone, e.g. a C1 arch split in two) and logged."""
    v = voxel_mm3(zooms)
    small = [0, 0.0]
    for _ in range(passes):
        changed = False
        for k in range(1, len(NAMES) + 1):
            box = ndimage.find_objects(lab, max_label=k)[k - 1] if k <= lab.max() else None
            if box is None:
                continue
            box = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in box)
            sub = lab[box]
            cc, n = ndimage.label(sub == k, structure=CONN26)
            if n < 2:
                continue
            sizes = np.bincount(cc.ravel())[1:]
            keep = int(sizes.argmax()) + 1
            for j in range(1, n + 1):
                if j == keep:
                    continue
                part = cc == j
                shell = ndimage.binary_dilation(part, structure=CONN26) & ~part
                touch = np.bincount(sub[shell], minlength=25)[1:25]
                touch[k - 1] = 0
                if touch.any():
                    to = int(touch.argmax()) + 1
                    sub[part] = to
                    msg = f"merge_fragments: {NAMES[k - 1]} piece {sizes[j - 1] * v:.0f} mm3 -> {NAMES[to - 1]} (touching it)"
                elif sizes[j - 1] * v < MIN_ISLAND_MM3:
                    sub[part] = 0
                    msg = f"merge_fragments: {NAMES[k - 1]} loose piece {sizes[j - 1] * v:.0f} mm3 removed"
                else:
                    log.append(f"merge_fragments: kept isolated {NAMES[k - 1]} piece {sizes[j - 1] * v:.0f} mm3 (too big to be noise)")
                    continue
                if sizes[j - 1] * v >= LOG_MIN_MM3:
                    log.append(msg)
                else:
                    small[0] += 1
                    small[1] += sizes[j - 1] * v
                changed = True
        if not changed:
            break
    if small[0]:
        log.append(f"merge_fragments: {small[0]} tiny pieces moved to the touching vertebra or removed ({small[1]:.0f} mm3 in total)")
    return lab


def postprocess(lab, affine, zooms):
    """Run all steps on a label array (any orientation). Returns (new array, log lines)."""
    log = []
    box = spine_box(lab)
    if box is None:
        return lab.copy(), ["no vertebra labels found"]
    out = lab.copy()
    out[box] = remove_islands(out[box].copy(), zooms, log)
    box = spine_box(out)                                         # smaller now, loose blobs are gone
    if box is None:
        return out, log
    sub = out[box].copy()
    sub_aff = affine.copy()
    sub_aff[:3, 3] = affine[:3, :3] @ np.array([s.start for s in box]) + affine[:3, 3]
    sub = relabel_levels(sub, sub_aff, zooms, log)
    sub = merge_fragments(sub, zooms, log)
    out[box] = sub
    return out, log


def summary(lab, zooms):
    """Number of connected parts per label, used for the log."""
    parts = {}
    for k, box in enumerate(ndimage.find_objects(lab)[:len(NAMES)], start=1):
        if box is not None:
            parts[NAMES[k - 1]] = ndimage.label(lab[box] == k, structure=CONN26)[1]
    return parts


def process_case(pred_dir, ct_dir, out_dir, case):
    src = os.path.join(pred_dir, case)
    img = nib.load(os.path.join(src, "combined_labels.nii.gz"))
    ct = nib.load(os.path.join(ct_dir, case, "ct.nii.gz"))
    if img.shape != ct.shape[:3] or not np.allclose(img.affine, ct.affine, atol=1e-3):
        raise ValueError(f"{case}: prediction grid does not match the CT")
    lab = np.asanyarray(img.dataobj)
    if lab.max() > len(NAMES):
        raise ValueError(f"{case}: unexpected label value {lab.max()}")
    lab = lab.astype(np.uint8)
    zooms = img.header.get_zooms()[:3]

    before = summary(lab, zooms)
    new, log = postprocess(lab, img.affine, zooms)
    after = summary(new, zooms)

    dst = os.path.join(out_dir, case)
    os.makedirs(os.path.join(dst, "segmentations"), exist_ok=True)
    out = nib.Nifti1Image(new.astype(img.get_data_dtype()), img.affine, img.header.copy())
    nib.save(out, os.path.join(dst, "combined_labels.nii.gz"))
    for k, name in enumerate(NAMES, start=1):
        fname = f"vertebrae_{name}.nii.gz"
        ref_path = os.path.join(src, "segmentations", fname)
        ref = nib.load(ref_path) if os.path.isfile(ref_path) else img
        mask = (new == k).astype(ref.get_data_dtype())
        nib.save(nib.Nifti1Image(mask, ref.affine, ref.header.copy()), os.path.join(dst, "segmentations", fname))

    print(f"== {case}")
    for line in log:
        print("  " + line)
    print("  parts per label before:", sum(before.values()), "after:", sum(after.values()),
          "| labels with >1 part after:", {k: v for k, v in after.items() if v > 1} or "none")
    return log


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--ct_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    if os.path.abspath(a.out_dir) == os.path.abspath(a.pred_dir):
        raise SystemExit("out_dir must be different from pred_dir (raw predictions are kept untouched)")
    cases = sorted(c for c in os.listdir(a.pred_dir)
                   if os.path.isfile(os.path.join(a.pred_dir, c, "combined_labels.nii.gz")))
    for case in cases:
        process_case(a.pred_dir, a.ct_dir, a.out_dir, case)


if __name__ == "__main__":
    main()
