
"""SuPreM vertebrae warm-up repair.

Standalone script for one prediction folder, and the algorithm imported by
``vertebrae_warmup.py`` when ShapeKit runs ``--vertebrae_engine shapekit_warmup``.
Labels inside this file are 1 = L5 ... 24 = C1. The result never grows
outside the original prediction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

NUM_VERTEBRAE = 24
VERTEBRAE = (
    [f"vertebrae_L{i}" for i in range(5, 0, -1)]
    + [f"vertebrae_T{i}" for i in range(12, 0, -1)]
    + [f"vertebrae_C{i}" for i in range(7, 0, -1)]
)
STRUCT = np.ones((3, 3, 3), dtype=bool)


def project_root() -> Path:
    here = Path(__file__).resolve().parent
    if (here / "AbdomenAtlasDemoPredict_raw").is_dir():
        return here
    if (here.parent / "AbdomenAtlasDemoPredict_raw").is_dir():
        return here.parent
    return here


def foreground_bbox(mask: np.ndarray, margin: int) -> tuple[slice, slice, slice]:
    slices = []
    for ax in range(3):
        other = tuple(a for a in range(3) if a != ax)
        idx = np.flatnonzero(mask.any(axis=other))
        if idx.size == 0:
            slices.append(slice(0, mask.shape[ax]))
        else:
            slices.append(slice(max(int(idx[0]) - margin, 0), min(int(idx[-1]) + margin + 1, mask.shape[ax])))
    return tuple(slices)


def connected_components(mask: np.ndarray):
    cc, n = ndimage.label(mask, structure=STRUCT)
    return cc, int(n)


def component_counts(cc: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(cc.ravel(), minlength=n + 1)


def remove_stray_components(lab: np.ndarray, spacing, min_component_ml: float, max_gap_mm: float) -> float:
    """Keep the spine and any large piece that sits close to it."""
    vox_ml = float(np.prod(spacing)) / 1000.0
    cc, n = connected_components(lab > 0)
    if n <= 1:
        return 0.0
    counts = component_counts(cc, n)
    spacing = np.asarray(spacing, dtype=np.float64)

    def points_mm(ids, max_points: int) -> np.ndarray:
        pts = np.argwhere(np.isin(cc, ids))
        if pts.size == 0:
            return np.zeros((1, 3), dtype=np.float64)
        step = max(1, len(pts) // max_points)
        return pts[::step] * spacing

    keep = [int(np.argmax(counts[1:])) + 1]
    candidates = [c for c in range(1, n + 1) if c != keep[0] and counts[c] * vox_ml >= min_component_ml]
    grew = True
    while grew and candidates:
        grew = False
        tree = cKDTree(points_mm(keep, 200000))
        for c in list(candidates):
            dist, _ = tree.query(points_mm([c], 2000))
            if np.min(dist) <= max_gap_mm:
                keep.append(c)
                candidates.remove(c)
                grew = True
    keep_lut = np.zeros(n + 1, dtype=bool)
    keep_lut[keep] = True
    stray = (cc > 0) & ~keep_lut[cc]
    removed_ml = float(stray.sum()) * vox_ml
    lab[stray] = 0
    return removed_ml


def smooth_label_boundaries(lab: np.ndarray, spacing, window_mm: float) -> np.ndarray:
    """Majority vote inside a small physical window. Background stays background."""
    size = []
    for s in spacing:
        n = max(1, int(round(window_mm / float(s))))
        size.append(n if n % 2 == 1 else n + 1)
    pad = [n // 2 for n in size]
    best = np.zeros(lab.shape, dtype=np.float32)
    out = np.zeros(lab.shape, dtype=np.uint8)
    objects = ndimage.find_objects(lab, max_label=NUM_VERTEBRAE)
    for k, obj in enumerate(objects, start=1):
        if obj is None:
            continue
        sl = tuple(slice(max(o.start - p, 0), min(o.stop + p, d)) for o, p, d in zip(obj, pad, lab.shape))
        votes = ndimage.uniform_filter((lab[sl] == k).astype(np.float32), size=size, mode="constant")
        better = votes > best[sl]
        best[sl][better] = votes[better]
        out[sl][better] = k
    out[lab == 0] = 0
    return out


def merge_fragments(lab: np.ndarray, spacing, min_island_ml: float, max_passes: int = 3) -> int:
    """Each label keeps its largest piece. A fragment goes to the label it touches."""
    vox_ml = float(np.prod(spacing)) / 1000.0
    n_changed = 0
    for _ in range(max_passes):
        changed = 0
        for k in range(1, NUM_VERTEBRAE + 1):
            mask = lab == k
            if not np.any(mask):
                continue
            cc, n = connected_components(mask)
            if n <= 1:
                continue
            counts = component_counts(cc, n)
            main = int(np.argmax(counts[1:])) + 1
            objects = ndimage.find_objects(cc, max_label=n)
            for cid in range(1, n + 1):
                if cid == main or objects[cid - 1] is None:
                    continue
                obj = objects[cid - 1]
                sl = tuple(slice(max(o.start - 1, 0), min(o.stop + 1, d)) for o, d in zip(obj, lab.shape))
                piece = cc[sl] == cid
                ring = ndimage.binary_dilation(piece, structure=STRUCT) & ~piece
                touching = lab[sl][ring]
                touching = touching[touching > 0]
                if touching.size:
                    new_label = int(np.bincount(touching, minlength=NUM_VERTEBRAE + 1).argmax())
                elif counts[cid] * vox_ml < min_island_ml:
                    new_label = 0
                else:
                    continue
                if new_label != k:
                    lab[sl][piece] = new_label
                    changed += 1
        n_changed += changed
        if changed == 0:
            break
    return n_changed


def grow_seeds(seeds: np.ndarray, region: np.ndarray, spacing, max_iter: int = 1000) -> np.ndarray:
    """Grow body seeds through the selected labels, one layer at a time."""
    cur = seeds.copy()
    todo = region & (cur == 0)
    steps = [max(1, int(round(float(s) / min(spacing)))) for s in spacing]
    stalled = 0
    for it in range(1, max_iter + 1):
        if not np.any(todo):
            break
        grown = cur
        for ax in range(3):
            if it % steps[ax] == 0:
                grown = ndimage.maximum_filter1d(grown, size=3, axis=ax, mode="constant")
        new = todo & (grown > 0)
        if not np.any(new):
            stalled += 1
            if stalled >= max(steps):
                break
            continue
        stalled = 0
        cur[new] = grown[new]
        todo &= ~new
    return cur


def repair_split_vertebrae(lab, spacing, affine, origin, core_fraction, core_window_mm, purity) -> int:
    """Regrow labels between two clean body anchors when intermediate bodies are split."""
    dist = ndimage.distance_transform_edt(lab > 0, sampling=spacing).astype(np.float32)
    sa = int(np.argmax(np.abs(affine[2, :3])))
    other = tuple(a for a in range(3) if a != sa)
    profile = dist.max(axis=other)
    half = max(1, int(round(core_window_mm / float(spacing[sa]))))
    envelope = ndimage.gaussian_filter1d(ndimage.maximum_filter1d(profile, size=2 * half + 1), sigma=half / 2.0)
    threshold = np.maximum(core_fraction * envelope, 2.0)
    shape = [1, 1, 1]
    shape[sa] = -1
    cores, n = connected_components(dist >= threshold.reshape(shape))
    del dist
    if n < 3:
        print("  body repair: fewer than 3 vertebral bodies found, skipped")
        return 0

    counts = component_counts(cores, n)
    vox_ml = float(np.prod(spacing)) / 1000.0
    volume = counts.astype(np.float64) * vox_ml
    com = ndimage.center_of_mass(cores > 0, cores, range(1, n + 1))
    height = np.zeros(n + 1, dtype=np.float64)
    for c, centroid in enumerate(com, start=1):
        if counts[c] == 0 or np.any(np.isnan(centroid)):
            continue
        point = np.asarray(centroid, dtype=np.float64) + np.asarray(origin)
        height[c] = float(affine[2, :3] @ point + affine[2, 3])
    ids = sorted((c for c in range(1, n + 1) if counts[c] > 0), key=lambda c: height[c])
    kept = []
    for i, c in enumerate(ids):
        around = [volume[j] for j in ids[max(0, i - 3):i] + ids[i + 1:i + 4]]
        if not around or volume[c] >= 0.08 * float(np.median(around)):
            kept.append(c)
    ids = kept

    inside = cores > 0
    hist = np.bincount(
        cores[inside].astype(np.int64) * (NUM_VERTEBRAE + 1) + lab[inside],
        minlength=(n + 1) * (NUM_VERTEBRAE + 1),
    ).reshape(n + 1, NUM_VERTEBRAE + 1)
    per_label = hist[ids].sum(axis=0)
    dominant, pure, exclusive = [], [], []
    for c in ids:
        d = int(hist[c, 1:].argmax()) + 1
        dominant.append(d)
        pure.append(hist[c, d] / max(1, hist[c].sum()))
        exclusive.append(hist[c, d] / max(1, per_label[d]))
    clean = [p >= purity and e >= purity for p, e in zip(pure, exclusive)]
    offsets = [d - r for r, (d, ok) in enumerate(zip(dominant, clean)) if ok]
    if len(offsets) < 3:
        print("  body repair: fewer than 3 cleanly labelled bodies, skipped")
        return 0
    values, votes = np.unique(offsets, return_counts=True)
    offset = int(values[int(np.argmax(votes))])
    anchor = [ok and (d - r == offset) for r, (d, ok) in enumerate(zip(dominant, clean))]
    anchors = [r for r, flag in enumerate(anchor) if flag]
    print(f"  body repair: {len(ids)} bodies, {len(anchors)} anchors, label offset {offset}")
    if len(anchors) < 2:
        return 0

    n_repaired = 0
    for left, right in zip(anchors[:-1], anchors[1:]):
        if right - left < 2:
            continue
        a, b = left + offset, right + offset
        if not (1 <= a <= NUM_VERTEBRAE and 1 <= b <= NUM_VERTEBRAE):
            continue
        seed_lut = np.zeros(n + 1, dtype=np.uint8)
        for rank in range(left, right + 1):
            expected = rank + offset
            if 1 <= expected <= NUM_VERTEBRAE:
                seed_lut[ids[rank]] = expected
        seeds = seed_lut[cores]
        region = ((lab >= a) & (lab <= b)) | (seeds > 0)
        box = foreground_bbox(region, 1)
        grown = grow_seeds(seeds[box], region[box], spacing)
        reached = region[box] & (grown > 0)
        view = lab[box]
        view[reached] = grown[reached]
        lab[box] = view
        n_repaired += right - left - 1
        print(f"  regrown {VERTEBRAE[a - 1][10:]} .. {VERTEBRAE[b - 1][10:]} from their bodies")
    return n_repaired


def label_positions(lab, affine, origin):
    counts = np.zeros(NUM_VERTEBRAE + 1, dtype=np.int64)
    height = np.full(NUM_VERTEBRAE + 1, np.nan)
    for k in range(1, NUM_VERTEBRAE + 1):
        sel = lab == k
        counts[k] = int(sel.sum())
        if counts[k] == 0:
            continue
        centroid = np.array(ndimage.center_of_mass(sel), dtype=np.float64) + np.asarray(origin)
        height[k] = float(affine[2, :3] @ centroid + affine[2, 3])
    return counts, height


def fix_adjacent_swaps(lab, affine, origin) -> str:
    """Names must increase from feet to head. Only a one-position swap is rewritten."""
    counts, height = label_positions(lab, affine, origin)
    present = [k for k in range(1, NUM_VERTEBRAE + 1) if counts[k] > 0]
    by_height = sorted(present, key=lambda k: height[k])
    if by_height == present:
        return "ok"
    if any(abs(present.index(k) - i) > 1 for i, k in enumerate(by_height)):
        return "NOT FIXED: labels are out of anatomical order by more than one position"
    lut = np.arange(NUM_VERTEBRAE + 1, dtype=np.uint8)
    for target, source in zip(present, by_height):
        lut[source] = target
    lab[...] = lut[lab]
    swapped = [VERTEBRAE[k - 1][10:] for k, target in zip(by_height, present) if k != target]
    return "swapped " + ", ".join(swapped)


def summarize(lab, affine, origin, spacing) -> dict:
    vox_ml = float(np.prod(spacing)) / 1000.0
    counts, height = label_positions(lab, affine, origin)
    pieces = np.zeros(NUM_VERTEBRAE + 1, dtype=np.int64)
    for k in range(1, NUM_VERTEBRAE + 1):
        if counts[k] == 0:
            continue
        _, n = connected_components(lab == k)
        pieces[k] = n
    wrong_contacts = 0
    for ax in range(3):
        moved = np.moveaxis(lab, ax, 0)
        a, b = moved[:-1], moved[1:]
        touching = (a > 0) & (b > 0) & (a != b)
        wrong_contacts += int((np.abs(a[touching].astype(np.int16) - b[touching].astype(np.int16)) > 1).sum())
    present = [k for k in range(1, NUM_VERTEBRAE + 1) if counts[k] > 0]
    inversions = sum(1 for a, b in zip(present, present[1:]) if height[a] >= height[b])
    return {
        "ml": counts * vox_ml,
        "pieces": pieces,
        "wrong_contacts": wrong_contacts,
        "inversions": inversions,
        "present": present,
    }


def print_report(before, after, removed_ml, n_merged, order_msg) -> None:
    print(f"  stray volume removed: {removed_ml:.2f} ml")
    print(f"  fragments relabelled or dropped: {n_merged}")
    print(f"  order check: {order_msg}")
    print(f"  order inversions {before['inversions']} -> {after['inversions']}")
    extra_before = int(sum(before["pieces"][1:]) - len(before["present"]))
    extra_after = int(sum(after["pieces"][1:]) - len(after["present"]))
    print(f"  extra pieces {extra_before} -> {extra_after}")
    print(f"  contacts between non-neighbours {before['wrong_contacts']} -> {after['wrong_contacts']}")
    for k in range(1, NUM_VERTEBRAE + 1):
        if before["ml"][k] == 0 and after["ml"][k] == 0:
            continue
        flag = ""
        neighbours = [after["ml"][j] for j in (k - 2, k - 1, k + 1, k + 2) if 1 <= j <= NUM_VERTEBRAE and after["ml"][j] > 0]
        if after["ml"][k] > 0 and len(neighbours) >= 2:
            ratio = after["ml"][k] / float(np.median(neighbours))
            if ratio < 0.5:
                flag = "  smaller than neighbours"
            elif ratio > 1.7:
                flag = "  larger than neighbours"
        print(
            f"  {VERTEBRAE[k - 1][10:]:4s}  {before['ml'][k]:6.1f} -> {after['ml'][k]:6.1f} ml"
            f"   pieces {int(before['pieces'][k])} -> {int(after['pieces'][k])}{flag}"
        )


def save_case(out_dir: Path, result: np.ndarray, affine, header) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = out_dir / "segmentations"
    seg_dir.mkdir(parents=True, exist_ok=True)
    combined = nib.Nifti1Image(result.astype(np.uint8), affine, header)
    combined.set_data_dtype(np.uint8)
    nib.save(combined, str(out_dir / "combined_labels.nii.gz"))
    for k, name in enumerate(VERTEBRAE, start=1):
        mask = nib.Nifti1Image((result == k).astype(np.uint8), affine, header)
        mask.set_data_dtype(np.uint8)
        nib.save(mask, str(seg_dir / f"{name}.nii.gz"))


def postprocess_array(full, spacing, affine, args):
    result = np.zeros_like(full)
    if not np.any(full):
        return result, None
    box = foreground_bbox(full > 0, 2)
    origin = [s.start for s in box]
    lab = full[box].copy()
    before = summarize(lab, affine, origin, spacing)
    removed_ml = remove_stray_components(lab, spacing, args.min_component_ml, args.max_gap_mm)
    lab = smooth_label_boundaries(lab, spacing, args.smooth_mm)
    n_merged = merge_fragments(lab, spacing, args.min_island_ml)
    repaired = repair_split_vertebrae(
        lab, spacing, affine, origin, args.core_fraction, args.core_window_mm, args.purity
    )
    if repaired:
        n_merged += merge_fragments(lab, spacing, args.min_island_ml)
    order_msg = fix_adjacent_swaps(lab, affine, origin)
    after = summarize(lab, affine, origin, spacing)
    print_report(before, after, removed_ml, n_merged, order_msg)
    result[box] = lab
    result[full == 0] = 0
    report = {
        "removed_ml": removed_ml,
        "fragments_changed": n_merged,
        "order": order_msg,
        "inversions_before": int(before["inversions"]),
        "inversions_after": int(after["inversions"]),
        "extra_pieces_before": int(sum(before["pieces"][1:]) - len(before["present"])),
        "extra_pieces_after": int(sum(after["pieces"][1:]) - len(after["present"])),
    }
    return result, report


def find_cases(pred_dir: Path, only: str | None) -> list[Path]:
    cases = []
    for child in sorted(pred_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if only and child.name != only:
            continue
        if (child / "combined_labels.nii.gz").is_file():
            cases.append(child)
    return cases


def main():
    root = project_root()
    parser = argparse.ArgumentParser(description="Postprocess vertebrae segmentation masks.")
    parser.add_argument("--pred_dir", default=str(root / "AbdomenAtlasDemoPredict_raw"))
    parser.add_argument("--ct_root", default=str(root / "data" / "AbdomenAtlasDemo"))
    parser.add_argument("--out_dir", default=str(root / "AbdomenAtlasDemoPredict"))
    parser.add_argument("--report_dir", default=str(root / "reports"))
    parser.add_argument("--case", default=None)
    parser.add_argument("--min_component_ml", default=3.0, type=float)
    parser.add_argument("--max_gap_mm", default=20.0, type=float)
    parser.add_argument("--smooth_mm", default=5.0, type=float)
    parser.add_argument("--min_island_ml", default=0.5, type=float)
    parser.add_argument("--core_fraction", default=0.6, type=float)
    parser.add_argument("--core_window_mm", default=25.0, type=float)
    parser.add_argument("--purity", default=0.8, type=float)
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out_dir)
    report_dir = Path(args.report_dir) if args.report_dir else None
    cases = find_cases(pred_dir, args.case)
    if not cases:
        raise SystemExit(f"No cases with combined_labels.nii.gz under {pred_dir}")
    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
    for case_dir in cases:
        print(f"Refining {case_dir.name}")
        img = nib.load(str(case_dir / "combined_labels.nii.gz"))
        full = np.asanyarray(img.dataobj).astype(np.uint8)
        full[full > NUM_VERTEBRAE] = 0
        spacing = [float(s) for s in img.header.get_zooms()[:3]]
        result, report = postprocess_array(full, spacing, img.affine, args)
        save_case(out_dir / case_dir.name, result, img.affine, img.header)
        if report_dir is not None and report is not None:
            report["case"] = case_dir.name
            with (report_dir / f"{case_dir.name}_postprocessing_qa.json").open("w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
        print(f"  saved {out_dir / case_dir.name}")


if __name__ == "__main__":
    main()
