import argparse
import json
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage, signal

LABEL_TO_NAME = {
    1: "vertebrae_L5", 2: "vertebrae_L4", 3: "vertebrae_L3", 4: "vertebrae_L2",
    5: "vertebrae_L1", 6: "vertebrae_T12", 7: "vertebrae_T11", 8: "vertebrae_T10",
    9: "vertebrae_T9", 10: "vertebrae_T8", 11: "vertebrae_T7", 12: "vertebrae_T6",
    13: "vertebrae_T5", 14: "vertebrae_T4", 15: "vertebrae_T3", 16: "vertebrae_T2",
    17: "vertebrae_T1", 18: "vertebrae_C7", 19: "vertebrae_C6", 20: "vertebrae_C5",
    21: "vertebrae_C4", 22: "vertebrae_C3", 23: "vertebrae_C2", 24: "vertebrae_C1",
}
NAME_TO_LABEL = {name: k for k, name in LABEL_TO_NAME.items()}
MAX_LABEL = max(LABEL_TO_NAME)

CONNECT_26 = np.ones((3, 3, 3), dtype=bool)


def voxel_volume_mm3(img):
    return float(np.prod(img.header.get_zooms()[:3]))


def head_axis_info(affine, zooms):
    coef = affine[2, :3]
    axis = int(np.argmax(np.abs(coef)))
    sign = 1 if coef[axis] > 0 else -1
    step_mm = float(abs(coef[axis]))
    return axis, sign, step_mm


def centroid_height_mm(mask, affine, offset=(0, 0, 0)):
    center_ijk = np.array(ndimage.center_of_mass(mask)) + np.array(offset)
    return float((affine @ np.append(center_ijk, 1.0))[2])


def height_extent_mm(mask, axis, step_mm):
    other_axes = tuple(a for a in range(3) if a != axis)
    present = np.where(mask.any(axis=other_axes))[0]
    if present.size == 0:
        return 0.0
    return float((present.max() - present.min() + 1) * step_mm)


def count_components(lab):
    counts = {}
    boxes = ndimage.find_objects(lab, max_label=MAX_LABEL)
    for k in range(1, MAX_LABEL + 1):
        box = boxes[k - 1]
        if box is None:
            continue
        _, n = ndimage.label(lab[box] == k, structure=CONNECT_26)
        counts[k] = int(n)
    return counts


def clean_fragments(lab, vox_mm3, log, pad=2):
    out = lab.copy()
    boxes = ndimage.find_objects(lab, max_label=MAX_LABEL)

    main_size = {}
    for k in range(1, MAX_LABEL + 1):
        if boxes[k - 1] is None:
            continue
        blobs, n = ndimage.label(lab[boxes[k - 1]] == k, structure=CONNECT_26)
        sizes = np.bincount(blobs.ravel())[1:]
        main_size[k] = int(sizes.max()) if n else 0

    for k, box in enumerate(boxes, start=1):
        if box is None:
            continue
        big = tuple(slice(max(s.start - pad, 0), min(s.stop + pad, dim))
                    for s, dim in zip(box, lab.shape))
        sub = lab[big]
        blobs, n = ndimage.label(sub == k, structure=CONNECT_26)
        if n <= 1:
            continue
        sizes = np.bincount(blobs.ravel())[1:]
        main_id = int(np.argmax(sizes)) + 1
        for blob_id in range(1, n + 1):
            if blob_id == main_id:
                continue
            blob = blobs == blob_id
            ring = ndimage.binary_dilation(blob, structure=CONNECT_26) & ~blob
            touching = sub[ring]
            touching = touching[(touching != 0) & (touching != k)]
            vol = float(sizes[blob_id - 1] * vox_mm3)
            new_label = 0
            if touching.size:
                best = int(np.bincount(touching).argmax())
                if sizes[blob_id - 1] < 0.5 * main_size.get(best, 0):
                    new_label = best
            out[big][blob] = new_label
            action = f"merged into label {new_label}" if new_label else "deleted"
            log.append(f"fragment of label {k} ({LABEL_TO_NAME[k]}), {vol:.0f} mm3: {action}")
    return out


def split_merged(lab, affine, zooms, log, tall_ratio=1.7):
    axis, sign, step_mm = head_axis_info(affine, zooms)
    boxes = ndimage.find_objects(lab, max_label=MAX_LABEL)
    heights = {k: height_extent_mm(lab[b] == k, axis, step_mm)
               for k, b in enumerate(boxes, start=1) if b is not None}
    if len(heights) < 3:
        return lab
    out = lab.copy()
    for k, h in heights.items():
        others = [v for kk, v in heights.items() if kk != k]
        if h <= tall_ratio * float(np.median(others)):
            continue
        up_free = (k + 1 <= MAX_LABEL) and (k + 1 not in heights)
        down_free = (k - 1 >= 1) and (k - 1 not in heights)
        if up_free == down_free:
            log.append(f"label {k} ({LABEL_TO_NAME[k]}) is too tall ({h:.0f} mm) but the "
                       f"split target is ambiguous: needs a human check")
            continue
        box = boxes[k - 1]
        mask = lab[box] == k
        mask = np.moveaxis(mask, axis, 0)
        if sign < 0:
            mask = mask[::-1]
        profile = mask.sum(axis=(1, 2)).astype(float)
        win = max(1, int(round(5.0 / step_mm)) | 1)
        smooth = np.convolve(profile, np.ones(win) / win, mode="same")
        lo, hi = int(0.3 * len(profile)), int(0.7 * len(profile))
        cut = lo + int(np.argmin(smooth[lo:hi]))
        extra = np.zeros_like(mask)
        if up_free:
            extra[cut:] = mask[cut:]
            new_label = k + 1
        else:
            extra[:cut] = mask[:cut]
            new_label = k - 1
        if sign < 0:
            extra = extra[::-1]
        extra = np.moveaxis(extra, 0, axis)
        region = out[box]
        region[extra] = new_label
        log.append(f"label {k} ({LABEL_TO_NAME[k]}) was {h:.0f} mm tall; split at slice {cut}, "
                   f"extra half -> label {new_label} ({LABEL_TO_NAME[new_label]})")
    return out


def fill_holes(lab, vox_mm3, log, max_hole_mm3=2000.0):
    out = lab.copy()
    boxes = ndimage.find_objects(lab, max_label=MAX_LABEL)
    for k, box in enumerate(boxes, start=1):
        if box is None:
            continue
        big = tuple(slice(max(s.start - 1, 0), min(s.stop + 1, dim))
                    for s, dim in zip(box, lab.shape))
        mask = out[big] == k
        holes = ndimage.binary_fill_holes(mask) & ~mask
        holes_id, n = ndimage.label(holes)
        for hid in range(1, n + 1):
            hole = (holes_id == hid) & (out[big] == 0)
            vol = float(hole.sum() * vox_mm3)
            if 0 < vol <= max_hole_mm3:
                out[big][hole] = k
                log.append(f"filled a {vol:.0f} mm3 hole in label {k} ({LABEL_TO_NAME[k]})")
    return out


def check_order(lab, affine):
    boxes = ndimage.find_objects(lab, max_label=MAX_LABEL)
    present = [k for k in range(1, MAX_LABEL + 1) if boxes[k - 1] is not None]
    heights = {k: centroid_height_mm(lab[boxes[k - 1]] == k, affine,
                                     [s.start for s in boxes[k - 1]]) for k in present}
    adjacent = sum(1 for a, b in zip(present, present[1:]) if heights[a] > heights[b])
    inversions = sum(1 for i, a in enumerate(present) for b in present[i + 1:]
                     if heights[a] > heights[b])
    gaps = [k for k in range(present[0], present[-1] + 1) if k not in heights] if present else []
    return {"heights": heights, "adjacent_violations": adjacent,
            "inversions": inversions, "gaps": gaps}


def fix_order(lab, order_info, log):
    present = sorted(order_info["heights"])
    by_height = sorted(present, key=lambda k: order_info["heights"][k])
    mapping = {old: new for old, new in zip(by_height, present) if old != new}
    if not mapping:
        return lab
    lut = np.arange(MAX_LABEL + 1, dtype=lab.dtype)
    for old, new in mapping.items():
        lut[old] = new
        log.append(f"order fix: label {old} ({LABEL_TO_NAME[old]}) -> {new} ({LABEL_TO_NAME[new]})")
    return lut[lab]


def load_case(case_dir, log):
    img = nib.load(str(case_dir / "combined_labels.nii.gz"))
    lab = np.asanyarray(img.dataobj).astype(np.uint8)
    if lab.ndim != 3:
        raise ValueError(f"combined_labels is {lab.ndim}D, expected 3D")
    bad = np.setdiff1d(np.unique(lab), np.arange(0, MAX_LABEL + 1))
    if bad.size:
        raise ValueError(f"combined_labels has unknown label values {bad.tolist()} (expected 0..{MAX_LABEL})")

    names = []
    seg_dir = case_dir / "segmentations"
    for f in sorted(seg_dir.glob("vertebrae_*.nii.gz")):
        name = f.name[:-len(".nii.gz")]
        if name not in NAME_TO_LABEL:
            log.append(f"WARNING: unknown mask file {f.name}, ignored")
            continue
        names.append(name)
        m = np.asanyarray(nib.load(str(f)).dataobj) > 0
        if m.shape != lab.shape:
            log.append(f"WARNING: {f.name} shape {m.shape} != combined {lab.shape}")
            continue
        diff = int(np.count_nonzero(m != (lab == NAME_TO_LABEL[name])))
        if diff:
            log.append(f"WARNING: {f.name} differs from combined_labels in {diff} voxels "
                       f"(combined_labels is used as the truth)")
    return img, lab, names


def save_case(out_dir, ref_img, lab, names_on_disk, case_dir):
    (out_dir / "segmentations").mkdir(parents=True, exist_ok=True)

    def save(arr, path):
        hdr = ref_img.header.copy()
        hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(arr.astype(np.uint8), ref_img.affine, hdr), str(path))

    save(lab, out_dir / "combined_labels.nii.gz")
    wanted = set(names_on_disk) | {LABEL_TO_NAME[k] for k in np.unique(lab) if k != 0}
    for name in sorted(wanted):
        save((lab == NAME_TO_LABEL[name]), out_dir / "segmentations" / f"{name}.nii.gz")
    ct = case_dir / "ct.nii.gz"
    if ct.exists():
        shutil.copy(ct, out_dir / "ct.nii.gz")


def to_canonical(arr, affine):
    si_axis = int(np.argmax(np.abs(affine[2, :3])))
    rest = [a for a in range(3) if a != si_axis]
    ap_axis = rest[int(np.argmax(np.abs(affine[1, rest])))]
    lr_axis = [a for a in range(3) if a not in (si_axis, ap_axis)][0]
    order = (lr_axis, ap_axis, si_axis)
    flip_ap = affine[1, ap_axis] < 0
    flip_si = affine[2, si_axis] < 0
    out = np.transpose(arr, order)
    if flip_ap:
        out = out[:, ::-1, :]
    if flip_si:
        out = out[:, :, ::-1]
    info = {"order": order, "flip_ap": bool(flip_ap), "flip_si": bool(flip_si),
            "ap_mm": float(abs(affine[1, ap_axis])), "si_mm": float(abs(affine[2, si_axis]))}
    return np.ascontiguousarray(out), info


def from_canonical(arr, info):
    out = arr
    if info["flip_si"]:
        out = out[:, :, ::-1]
    if info["flip_ap"]:
        out = out[:, ::-1, :]
    return np.ascontiguousarray(np.transpose(out, np.argsort(info["order"])))


def spine_box(fg, pad=15):
    box = []
    for axis in range(3):
        others = tuple(i for i in range(3) if i != axis)
        counts = fg.sum(axis=others)
        keep = np.nonzero(counts > 0.01 * counts.max())[0]
        box.append(slice(max(int(keep.min()) - pad, 0), min(int(keep.max()) + pad + 1, fg.shape[axis])))
    return tuple(box)


def find_body_cuts(lab, info, n_bodies):
    fg = lab > 0
    comp, _ = ndimage.label(fg, structure=CONNECT_26)
    sizes = np.bincount(comp.ravel())
    sizes[0] = 0
    main = comp == sizes.argmax()
    del comp
    zs = np.nonzero(main.any(axis=(0, 1)))[0]
    z0, z1 = int(zs.min()), int(zs.max())
    top = np.array([np.nonzero(main[:, :, z].any(axis=0))[0].max() for z in range(z0, z1 + 1)],
                   dtype=float)
    win = int(round(28.0 / info["si_mm"])) | 1
    edge = ndimage.median_filter(top, size=win, mode="nearest")
    reach = int(round(26.0 / info["ap_mm"]))
    profile = np.zeros(len(edge))
    core = np.zeros(lab.shape, dtype=bool)
    for i, z in enumerate(range(z0, z1 + 1)):
        hi = int(edge[i]) + 3
        lo = max(int(edge[i]) - reach, 0)
        core[:, lo:hi + 1, z] = fg[:, lo:hi + 1, z]
        profile[i] = core[:, :, z].sum()
    smooth = ndimage.uniform_filter1d(profile, max(1, int(round(3.5 / info["si_mm"]))))
    ref = float(np.percentile(smooth, 90))
    gap = int(round(14.0 / info["si_mm"]))
    dips, props = signal.find_peaks(-smooth, prominence=0.02 * ref, distance=gap)
    local = ndimage.maximum_filter1d(smooth, size=int(round(70.0 / info["si_mm"])))
    depth = props["prominences"] / local[dips]
    order = np.argsort(depth)[::-1]
    strong = [int(i) for i in order if depth[i] >= 0.18][:n_bodies - 1]
    cuts = sorted(int(dips[i]) for i in strong)
    while len(cuts) < n_bodies - 1:
        edges = [0] + cuts + [len(smooth)]
        lengths = np.diff(edges)
        ratios = []
        for j in range(len(lengths)):
            near = [lengths[m] for m in (j - 1, j + 1) if 0 <= m < len(lengths)]
            ratios.append(lengths[j] / float(np.median(near)) if near else 1.0)
        j = int(np.argmax(ratios))
        if ratios[j] < 1.5:
            return None
        inside = [i for i in range(len(dips))
                  if edges[j] + gap // 2 < dips[i] < edges[j + 1] - gap // 2 and depth[i] >= 0.03]
        if not inside:
            return None
        best = max(inside, key=lambda i: depth[i])
        cuts = sorted(cuts + [int(dips[best])])
    return [c + z0 for c in cuts], (z0, z1), core


def renumber_bodies(lab, affine, log):
    present = np.unique(lab)
    present = present[present > 0]
    if present.size < 4:
        return lab
    first, last = int(present.min()), int(present.max())
    n_bodies = last - first + 1
    canon, info = to_canonical(lab, affine)
    box = spine_box(canon > 0)
    work = np.ascontiguousarray(canon[box])
    found = find_body_cuts(work, info, n_bodies)
    if found is None:
        if n_bodies >= 10:
            log.append("body renumbering skipped: could not find one body per label")
        return lab
    cuts, (z0, z1), core = found
    edges = [z0] + cuts + [z1 + 1]
    slab = np.full(work.shape[2], -1, dtype=np.int16)
    for i in range(n_bodies):
        slab[edges[i]:edges[i + 1]] = i
    out = work.copy()
    core_slab = np.full(work.shape, -1, dtype=np.int16)
    xs, ys, zs_ = np.nonzero(core)
    core_slab[xs, ys, zs_] = slab[zs_]
    del xs, ys, zs_
    labels = [int(k) for k in np.unique(work[work > 0])]
    per_label = {}
    for k in labels:
        cs = core_slab[(work == k) & core]
        cs = cs[cs >= 0]
        per_label[k] = np.bincount(cs, minlength=n_bodies) if cs.size else None
    bad = []
    for k in labels:
        counts = per_label[k]
        want = k - first
        if counts is None or counts.argmax() != want or counts[want] < 0.65 * counts.sum():
            bad.append(want)
    if not bad:
        return lab
    s_lo = max(min(bad) - 1, 0)
    s_hi = min(max(bad) + 1, n_bodies - 1)
    for k in labels:
        counts = per_label[k]
        if counts is None or not s_lo <= k - first <= s_hi:
            continue
        mask = work == k
        cand = [j for j in range(s_lo, s_hi + 1) if counts[j] >= max(0.05 * counts.max(), 200)]
        if not cand:
            continue
        if len(cand) == 1:
            out[mask] = first + cand[0]
            continue
        idx = np.nonzero(mask)
        lo = [max(int(i.min()) - 2, 0) for i in idx]
        hi = [int(i.max()) + 3 for i in idx]
        sl = tuple(slice(l, h) for l, h in zip(lo, hi))
        sub_mask = mask[sl]
        sub_core = core_slab[sl]
        seeds = np.isin(sub_core, cand)
        _, near = ndimage.distance_transform_edt(~seeds, return_indices=True)
        nearest = sub_core[near[0], near[1], near[2]]
        by_z = np.broadcast_to(slab[None, None, lo[2]:hi[2]], sub_mask.shape)
        nearest = np.where(np.isin(by_z, cand), by_z, nearest)
        sub_out = out[sl]
        sub_out[sub_mask] = (first + nearest[sub_mask]).astype(out.dtype)
    moved = int(np.count_nonzero(out != work))
    canon[box] = out
    if moved:
        log.append(f"body renumbering: {n_bodies} bodies found between labels {first} and {last}, "
                   f"{moved} voxels relabelled")
    return from_canonical(canon, info)


def refine_labels(lab, affine, zooms, vox_mm3, do_fix_order=False):
    log = []
    before = {"components": count_components(lab), "order": check_order(lab, affine)}
    lab = renumber_bodies(lab, affine, log)
    lab = clean_fragments(lab, vox_mm3, log)
    lab = split_merged(lab, affine, zooms, log)
    lab = clean_fragments(lab, vox_mm3, log)
    lab = fill_holes(lab, vox_mm3, log)
    order = check_order(lab, affine)
    if do_fix_order and order["inversions"]:
        lab = fix_order(lab, order, log)
        order = check_order(lab, affine)
    after = {"components": count_components(lab), "order": order}
    return lab, {"before": before, "after": after, "log": log}


def process_case(case_dir, out_root, do_fix_order):
    log = []
    img, lab, names = load_case(case_dir, log)
    zooms = img.header.get_zooms()[:3]
    new_lab, rep = refine_labels(lab, img.affine, zooms, voxel_volume_mm3(img), do_fix_order)
    rep["log"] = log + rep["log"]
    rep["voxels_changed"] = int(np.count_nonzero(new_lab != lab))
    rep["orientation"] = "".join(nib.aff2axcodes(img.affine))
    rep["spacing_mm"] = [round(float(z), 3) for z in zooms]
    save_case(out_root / case_dir.name, img, new_lab, names, case_dir)
    return rep


def summarize(rep):
    def s(x):
        comps = x["components"]
        return {"labels_present": len(comps),
                "total_components": sum(comps.values()),
                "labels_with_extra_blobs": sum(1 for n in comps.values() if n > 1),
                "adjacent_order_violations": x["order"]["adjacent_violations"],
                "order_inversions": x["order"]["inversions"]}
    return {"before": s(rep["before"]), "after": s(rep["after"])}


def main(argv=None):
    p = argparse.ArgumentParser(description="Clean up SuPreM vertebrae predictions into a new folder")
    p.add_argument("--input", required=True, help="AbdomenAtlasDemoPredict folder (read only)")
    p.add_argument("--output", required=True, help="NEW folder for the refined results")
    p.add_argument("--fix-order", action="store_true",
                   help="also re-deal labels by height when the order is wrong (off by default)")
    args = p.parse_args(argv)

    in_root, out_root = Path(args.input).resolve(), Path(args.output).resolve()
    if in_root == out_root or in_root in out_root.parents or out_root in in_root.parents:
        sys.exit("ERROR: --output must be a separate folder, not the same as or nested with --input")
    out_root.mkdir(parents=True, exist_ok=True)

    cases = sorted(d for d in in_root.iterdir() if (d / "combined_labels.nii.gz").exists())
    if not cases:
        sys.exit(f"ERROR: no <case>/combined_labels.nii.gz found under {in_root}")

    report = {}
    for d in cases:
        try:
            rep = process_case(d, out_root, args.fix_order)
        except Exception as e:
            report[d.name] = {"error": str(e)}
            print(f"{d.name}: FAILED - {e}")
            continue
        report[d.name] = {"summary": summarize(rep), **rep}
        sm = report[d.name]["summary"]
        print(f"{d.name}: components {sm['before']['total_components']} -> "
              f"{sm['after']['total_components']}, order violations "
              f"{sm['before']['order_inversions']} -> {sm['after']['order_inversions']}, "
              f"{len(rep['log'])} actions")
    (out_root / "postprocessing_report.json").write_text(json.dumps(report, indent=2))
    print(f"Done. Report: {out_root / 'postprocessing_report.json'}")


if __name__ == "__main__":
    main()
