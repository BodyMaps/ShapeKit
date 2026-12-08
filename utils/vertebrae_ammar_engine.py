#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
postprocessing_vertebrae.py

Cleans up the vertebrae masks that the SuPreM Swin UNETR model predicts. This is step 4 of the
warm-up in SuPreM/direct_inference/vertebrae.md. It reads the AbdomenAtlasDemoPredict folder and
writes a refined copy with the same layout. The input folder is never touched.

Labels (same as class_map_part_vertebrae in SuPreM):
    1 = L5, 2 = L4, 3 = L3, 4 = L2, 5 = L1, 6 = T12, ..., 17 = T1, 18 = C7, ..., 24 = C1
A bigger number means closer to the head.

How to run (--ct_root is optional, without it rule R1 is skipped):
    python postprocessing_vertebrae.py --pred_root ./AbdomenAtlasDemoPredict --out_root ./refined/AbdomenAtlasDemoPredict --ct_root /path/to/AbdomenAtlasDemo

Problems seen in the model masks, and what each rule does about them.
The rule numbers are historical: R8, R9 and R7 run after R6, in that order.

R1  Mask on air or fat.
    Voxels darker than --hu_min (-100 HU) cannot be bone, so they are removed. Needs the CT.
R2  Loose pieces and a label used twice.
    Every label is cut into connected pieces. The biggest piece is a vertebra. A second piece is also a
    vertebra if it is at least --dup_frac of the biggest one (the model used the label twice). The rest
    are fragments.
R3  Pieces that are not on the spine.
    A vertebra-sized piece whose centre is more than --max_lateral_mm from the spine line (the median
    centre of its nearest neighbours) is deleted. A piece much smaller than its neighbours
    (--min_vert_frac) becomes a fragment, but only if its label is used twice or it is out of order.
    A small piece with a unique label in the right place is kept: it can be a collapsed vertebra, or one
    cut by the edge of the scan.
R4  Fragments.
    A fragment level with a vertebra of its own label and within --own_mm of it (a body cut off from its
    arch) goes back to that vertebra. Any other fragment that touches a vertebra, or is within
    --attach_mm of one, joins the vertebra it touches most. A fragment that touches nothing keeps its
    own label if a vertebra with that label is within --own_mm. Only real strays are deleted.
R5  One bone with two labels.
    Two neighbouring pieces with a large flat contact, which together are no taller than one normal
    vertebra, are merged. Only done when one of the two labels is also used by another vertebra, so
    no level disappears.
R6  Labels in the wrong order.
    Vertebrae are sorted from head to feet and the labels must drop by at least one level per step.
    A dynamic program picks the labelling that keeps most of the model's own labels. Skipping a level
    costs --skip_cost unless the gap is wide enough to hide a missing vertebra. If no valid level is
    left for a piece (cost --drop_cost) it keeps the model's labels. Nothing is deleted here.
R8  Size guard.
    Neighbouring vertebrae are about the same size. If a fragment move from R4 made the sizes jump, the
    move is undone. Judged group by group, biggest first.
R9  A stretch of labels shifted by one level, or a collapsed vertebra whose bone went to its neighbours.
    A disc shows up as a dip in the mask area of a band at the front of the spine, and the stretches
    between the dips are vertebral bodies. If at least 5 neighbouring bodies are clean and of normal
    height they must carry consecutive labels, one per body. The consecutive labelling that agrees with
    most of the model's labels wins, and the bodies that disagree are relabelled: body, pedicle and
    lamina voxels up to about 55 mm behind the front. Disc planes follow the curve of the spine, and
    right next to a disc plane the neighbour's own label stays.
    In a stretch that was shifted, the spinous and transverse processes behind it still carry the old
    labels. Each of those voxels takes the label of the relabelled voxel that reaches it first through
    the mask (a flood outwards), but only if that label is one level away and inside the range R9 worked
    on. When no stretch was shifted nothing behind the bodies is touched.
    R9 does nothing where bodies cannot be told apart (fused or very oblique spine). It is undone if the
    vertebra sizes do not become more even, or if more than half of the vertebra voxels would change.
    --no_r9 switches it off.
R7  Holes.
    Holes fully enclosed in a vertebra are filled. The spinal canal is open at both ends, so it is never
    filled.

Output for every case: combined_labels.nii.gz and segmentations/vertebrae_*.nii.gz (all 24 files, same
layout as the input). A CSV report has the before and after counts of simple problems and how many
voxels each rule changed.

Needs numpy, scipy and nibabel.
"""

import argparse
import csv
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import nibabel as nib
from scipy import ndimage, signal

LEVELS = (["L5", "L4", "L3", "L2", "L1"]
          + ["T%d" % i for i in range(12, 0, -1)]
          + ["C%d" % i for i in range(7, 0, -1)])
NUM_LABELS = len(LEVELS)  # 24
CLASS_NAMES = {k + 1: "vertebrae_" + LEVELS[k] for k in range(NUM_LABELS)}
S26 = np.ones((3, 3, 3), dtype=bool)
NEG = -1.0e9


def level_name(label):
    return LEVELS[label - 1] if 1 <= label <= NUM_LABELS else "none"


# geometry helpers
class Geometry(object):
    """voxel index to world position in mm, from the NIfTI affine"""

    def __init__(self, affine):
        self.affine = np.asarray(affine, dtype=np.float64)
        self.M = self.affine[:3, :3]
        self.t = self.affine[:3, 3]
        self.vox = np.sqrt((self.M ** 2).sum(axis=0))  # voxel size in mm along each array axis
        self.vox_mm3 = float(abs(np.linalg.det(self.M)))
        # area of the face between two voxels that touch along axis d
        self.face_mm2 = np.array([self.vox[1] * self.vox[2],
                                  self.vox[0] * self.vox[2],
                                  self.vox[0] * self.vox[1]])

    def world(self, ijk):
        return np.asarray(ijk, dtype=np.float64) @ self.M.T + self.t


def box_offset(box):
    return np.array([s.start for s in box], dtype=np.float64)


def pad_box(box, shape, pads):
    return tuple(slice(max(0, s.start - p), min(n, s.stop + p)) for s, n, p in zip(box, shape, pads))


def union_box(a, b):
    return tuple(slice(min(x.start, y.start), max(x.stop, y.stop)) for x, y in zip(a, b))


def mask_stats(mask, box, geom):
    """centre, volume and head-to-feet extent of a mask that sits inside box"""
    idx = np.argwhere(mask)
    if idx.shape[0] == 0:
        return None
    xyz = geom.world(idx + box_offset(box))
    s = xyz[:, 2]
    return {"nvox": int(idx.shape[0]),
            "vol": idx.shape[0] * geom.vox_mm3,
            "c": xyz.mean(axis=0),
            "s_min": float(s.min()),
            "s_max": float(s.max())}


# input / output
def to_uint8_labels(arr):
    if arr.dtype.kind == "f":
        arr = np.rint(arr)
    arr = arr.astype(np.int64)
    arr[(arr < 0) | (arr > NUM_LABELS)] = 0
    return arr.astype(np.uint8)


def load_labels(case_dir):
    """read combined_labels.nii.gz, or build it from segmentations/ if that file is missing"""
    path = os.path.join(case_dir, "combined_labels.nii.gz")
    if os.path.isfile(path):
        img = nib.load(path)
        return img, to_uint8_labels(np.asanyarray(img.dataobj))
    seg_dir = os.path.join(case_dir, "segmentations")
    img, lab = None, None
    for L in range(1, NUM_LABELS + 1):
        f = os.path.join(seg_dir, CLASS_NAMES[L] + ".nii.gz")
        if not os.path.isfile(f):
            continue
        im = nib.load(f)
        m = np.asanyarray(im.dataobj) > 0
        if lab is None:
            img, lab = im, np.zeros(m.shape, dtype=np.uint8)
        lab[m] = L
    if lab is None:
        raise FileNotFoundError("no combined_labels.nii.gz or segmentations/ in %s" % case_dir)
    return img, lab


def save_labels(out_dir, out, ref_img):
    seg_dir = os.path.join(out_dir, "segmentations")
    os.makedirs(seg_dir, exist_ok=True)
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(np.uint8)
    hdr.set_slope_inter(None, None)
    nib.save(nib.Nifti1Image(out.astype(np.uint8), ref_img.affine, header=hdr),
             os.path.join(out_dir, "combined_labels.nii.gz"))
    for L in range(1, NUM_LABELS + 1):
        nib.save(nib.Nifti1Image((out == L).astype(np.uint8), ref_img.affine, header=hdr),
                 os.path.join(seg_dir, CLASS_NAMES[L] + ".nii.gz"))


# which pieces of one label are whole vertebrae
def classify_label_pieces(stats, dup_frac, level_frac=0.5):
    """stats = the pieces of ONE label. A piece is its own vertebra if it is at least dup_frac of the
    biggest piece and sits at a different level from the vertebrae accepted so far (centres further
    apart along S than level_frac of the shorter piece's height). A big piece at the same level, like
    an arch cut off from its body, stays a fragment."""
    kinds = ["fragment"] * len(stats)
    if not stats:
        return kinds
    order = sorted(range(len(stats)), key=lambda i: -stats[i]["nvox"])
    biggest = stats[order[0]]["nvox"]
    accepted = []
    for i in order:
        st = stats[i]
        if st["nvox"] < dup_frac * biggest:
            break
        same_level = False
        for a in accepted:
            sa = stats[a]
            h = min(st["s_max"] - st["s_min"], sa["s_max"] - sa["s_min"])
            if abs(st["c"][2] - sa["c"][2]) <= level_frac * max(h, 1e-6):
                same_level = True
                break
        if not same_level:
            accepted.append(i)
            kinds[i] = "vertebra"
    return kinds


def same_level_partner(st, stats, kinds, level_frac=0.5):
    """index of the vertebra piece with the same label that fragment st sits level with, or None
    (for example a body cut off from its own arch)"""
    best, best_d = None, None
    for j, sj in enumerate(stats):
        if kinds[j] != "vertebra":
            continue
        h = min(st["s_max"] - st["s_min"], sj["s_max"] - sj["s_min"])
        d = abs(st["c"][2] - sj["c"][2])
        if d <= level_frac * max(h, 1e-6) and (best_d is None or d < best_d):
            best, best_d = j, d
    return best


# audit: counts of simple problems, worked out the same way before and after
AUDIT_KEYS = ["labels_present", "extra_pieces", "islands_under_1ml", "duplicate_labels",
              "order_errors", "missing_inside_range", "vertebra_voxels"]


def audit(lab, geom, dup_frac):
    res = dict((k, 0) for k in AUDIT_KEYS)
    res["vertebra_voxels"] = int(np.count_nonzero(lab))
    boxes = ndimage.find_objects(lab, max_label=NUM_LABELS)
    present, centres = [], []
    for L in range(1, NUM_LABELS + 1):
        box = boxes[L - 1]
        if box is None:
            continue
        cc, n = ndimage.label(lab[box] == L, structure=S26)
        if n == 0:
            continue
        sizes = np.bincount(cc.ravel(), minlength=n + 1)[1:]
        present.append(L)
        res["extra_pieces"] += n - 1
        res["islands_under_1ml"] += int(np.sum(sizes * geom.vox_mm3 < 1000.0))
        cboxes = ndimage.find_objects(cc)
        big = [ci for ci in range(n) if sizes[ci] >= dup_frac * sizes.max()]
        stats = []
        for ci in big:
            cb = cboxes[ci]
            gbox = tuple(slice(box[d].start + cb[d].start, box[d].start + cb[d].stop) for d in range(3))
            stats.append(mask_stats(cc[cb] == (ci + 1), gbox, geom))
        if classify_label_pieces(stats, dup_frac).count("vertebra") >= 2:
            res["duplicate_labels"] += 1
        centres.append(stats[int(np.argmax([s["nvox"] for s in stats]))]["c"][2])
    res["labels_present"] = len(present)
    if present:
        res["missing_inside_range"] = (max(present) - min(present) + 1) - len(present)
        errs = 0
        for a in range(len(present)):
            for b in range(a + 1, len(present)):
                # b has the bigger label, so it should sit higher up (larger S) than a
                if centres[b] < centres[a]:
                    errs += 1
        res["order_errors"] = errs
    return res


# R2 pieces
def split_into_pieces(lab, geom, dup_frac):
    pieces = []
    boxes = ndimage.find_objects(lab, max_label=NUM_LABELS)
    for L in range(1, NUM_LABELS + 1):
        box = boxes[L - 1]
        if box is None:
            continue
        cc, n = ndimage.label(lab[box] == L, structure=S26)
        if n == 0:
            continue
        cboxes = ndimage.find_objects(cc)
        label_pieces = []
        for ci in range(n):
            cb = cboxes[ci]
            gbox = tuple(slice(box[d].start + cb[d].start, box[d].start + cb[d].stop) for d in range(3))
            m = cc[cb] == (ci + 1)
            p = {"label": L, "box": gbox, "mask": m}
            p.update(mask_stats(m, gbox, geom))
            label_pieces.append(p)
        kinds = classify_label_pieces(label_pieces, dup_frac)
        for p, kind in zip(label_pieces, kinds):
            p["kind"] = kind
        for p, kind in zip(label_pieces, kinds):
            if kind == "fragment":
                j = same_level_partner(p, label_pieces, kinds)
                if j is not None:
                    p["partner"] = label_pieces[j]
        pieces.extend(label_pieces)
    return pieces


# R3 off-spine pieces and undersized "vertebrae"
def nearest_along_s(items, i, k):
    s = np.array([it["c"][2] for it in items])
    d = np.abs(s - s[i])
    d[i] = np.inf
    order = np.argsort(d, kind="stable")
    return [int(j) for j in order[:k] if np.isfinite(d[j])]


def touches_border(box, shape):
    return any(s.start == 0 or s.stop == n for s, n in zip(box, shape))


def fits_order(verts, i):
    """True if the label of piece i fits between the labels of the pieces above and below it"""
    order = sorted(range(len(verts)), key=lambda k: -verts[k]["c"][2])  # head to feet
    pos = order.index(i)
    L = verts[i]["label"]
    above = verts[order[pos - 1]]["label"] if pos > 0 else None
    below = verts[order[pos + 1]]["label"] if pos + 1 < len(order) else None
    return (above is None or above > L) and (below is None or below < L)


def screen_vertebra_pieces(pieces, shape, opt, log):
    for _ in range(5):
        changed = False
        verts = [p for p in pieces if p["kind"] == "vertebra"]
        if len(verts) < 3:
            break
        label_count = {}
        for p in verts:
            label_count[p["label"]] = label_count.get(p["label"], 0) + 1
        for i, p in enumerate(verts):
            nb = nearest_along_s(verts, i, 4)
            ref_c = np.median(np.stack([verts[j]["c"] for j in nb]), axis=0)
            ref_vol = float(np.median([verts[j]["vol"] for j in nb]))
            lateral = float(np.hypot(p["c"][0] - ref_c[0], p["c"][1] - ref_c[1]))
            if lateral > opt.max_lateral_mm:
                p["kind"] = "delete"
                log["R3_off_spine_deleted"] += 1
                log["vox_deleted"] += p["nvox"]
                changed = True
            elif (p["vol"] < opt.min_vert_frac * ref_vol and not touches_border(p["box"], shape)
                  and (label_count[p["label"]] > 1 or not fits_order(verts, i))):
                # small alone is not a reason to take a level away: only if the label is used
                # twice or the piece is out of order. A collapsed vertebra, or one cut by the edge
                # of the scan, is small for a good reason and keeps its level.
                p["kind"] = "fragment"
                log["R3_demoted_to_fragment"] += 1
                changed = True
                break  # neighbours changed, start the loop again
        if not changed:
            break


# R4 fragments join the vertebra they touch
def partner_within_reach(p, inst, geom, opt):
    """id of the same-label vertebra this fragment sits level with, if it is within --own_mm, else 0"""
    partner = p.get("partner")
    if partner is None or partner.get("kind") != "vertebra" or "id" not in partner:
        return 0
    pads = [int(math.ceil(opt.own_mm / float(v))) + 1 for v in geom.vox]
    big = pad_box(p["box"], inst.shape, pads)
    local = np.zeros(tuple(s.stop - s.start for s in big), dtype=bool)
    inner = tuple(slice(p["box"][d].start - big[d].start, p["box"][d].stop - big[d].start) for d in range(3))
    local[inner] = p["mask"]
    reach = ndimage.distance_transform_edt(~local, sampling=geom.vox) <= opt.own_mm
    return partner["id"] if np.any(inst[big][reach] == partner["id"]) else 0


def attach_fragments(pieces, inst, geom, opt, log):
    pads = [int(math.ceil(opt.attach_mm / float(v))) + 1 for v in geom.vox]
    frags = sorted([p for p in pieces if p["kind"] == "fragment"], key=lambda p: -p["nvox"])
    # a fragment level with a vertebra of its own label (a body cut off from its arch)
    # goes back to that vertebra, even if a neighbour touches it more
    for p in frags:
        own = partner_within_reach(p, inst, geom, opt)
        if own:
            region = inst[p["box"]]
            region[p["mask"]] = own
            p["kind"] = "attached"
            log["R4_fragments_kept_own_label"] += 1
            log["vox_attached"] += p["nvox"]
    frags = [p for p in frags if p["kind"] == "fragment"]
    for _ in range(2):
        left = []
        for p in frags:
            big = pad_box(p["box"], inst.shape, pads)
            local = np.zeros(tuple(s.stop - s.start for s in big), dtype=bool)
            inner = tuple(slice(p["box"][d].start - big[d].start, p["box"][d].stop - big[d].start)
                          for d in range(3))
            local[inner] = p["mask"]
            near = ndimage.binary_dilation(local, structure=S26, iterations=1)
            if opt.attach_mm > 0:
                near |= ndimage.distance_transform_edt(~local, sampling=geom.vox) <= opt.attach_mm
            near &= ~local
            region = inst[big]  # view, writes go into inst
            ids = region[near]
            ids = ids[ids > 0]
            if ids.size == 0:
                left.append(p)
                continue
            target = int(np.argmax(np.bincount(ids)))
            region[local] = target
            p["kind"] = "attached"
            log["R4_fragments_attached"] += 1
            log["vox_attached"] += p["nvox"]
        frags = left
        if not frags:
            break
    # a fragment that touches nothing keeps its own label if a vertebra with that label is within
    # --own_mm (e.g. the front ring of C1 drawn apart from the rest of C1). Only real strays go
    own_ids = {}
    for q in pieces:
        if q.get("kind") == "vertebra" and "id" in q:
            own_ids.setdefault(q["label"], []).append(q["id"])
    opads = [int(math.ceil(opt.own_mm / float(v))) + 1 for v in geom.vox]
    for p in frags:
        target = 0
        if own_ids.get(p["label"]):
            big = pad_box(p["box"], inst.shape, opads)
            local = np.zeros(tuple(s.stop - s.start for s in big), dtype=bool)
            inner = tuple(slice(p["box"][d].start - big[d].start, p["box"][d].stop - big[d].start) for d in range(3))
            local[inner] = p["mask"]
            reach = ndimage.distance_transform_edt(~local, sampling=geom.vox) <= opt.own_mm
            found = inst[big][reach]
            found = found[np.isin(found, own_ids[p["label"]])]
            if found.size:
                target = int(np.argmax(np.bincount(found)))
        if target:
            region = inst[p["box"]]
            region[p["mask"]] = target
            p["kind"] = "attached"
            log["R4_fragments_kept_own_label"] += 1
            log["vox_attached"] += p["nvox"]
        else:
            p["kind"] = "delete"
            log["R4_fragments_deleted"] += 1
            log["vox_deleted"] += p["nvox"]


# instance bookkeeping
def instance_stats(inst, orig, geom):
    stats = {}
    boxes = ndimage.find_objects(inst)
    for k, box in enumerate(boxes, start=1):
        if box is None:
            continue
        m = inst[box] == k
        st = mask_stats(m, box, geom)
        if st is None:
            continue
        st["box"] = box
        st["votes"] = np.bincount(orig[box][m], minlength=NUM_LABELS + 1)[:NUM_LABELS + 1].astype(np.float64)
        stats[k] = st
    return stats


def refresh_instance(inst, orig, geom, k, box):
    m = inst[box] == k
    st = mask_stats(m, box, geom)
    if st is None:
        return None
    # tighten the box
    idx = np.argwhere(m)
    lo, hi = idx.min(axis=0), idx.max(axis=0) + 1
    tight = tuple(slice(box[d].start + int(lo[d]), box[d].start + int(hi[d])) for d in range(3))
    st["box"] = tight
    mm = inst[tight] == k
    st["votes"] = np.bincount(orig[tight][mm], minlength=NUM_LABELS + 1)[:NUM_LABELS + 1].astype(np.float64)
    return st


def contact_mm2(inst, a, b, box, geom):
    sub = inst[box]
    A, B = sub == a, sub == b
    total = 0.0
    for d in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[d] = slice(0, -1)
        hi[d] = slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        n = np.count_nonzero(A[lo] & B[hi]) + np.count_nonzero(B[lo] & A[hi])
        total += n * geom.face_mm2[d]
    return total


# R5 one bone painted with two labels
def merge_split_bones(inst, orig, stats, geom, opt, log):
    while True:
        order = sorted(stats, key=lambda k: -stats[k]["c"][2])  # head to feet
        if len(order) < 3:
            return
        merged = False
        major = dict((k, int(np.argmax(stats[k]["votes"][1:])) + 1) for k in order)
        for n in range(len(order) - 1):
            a, b = order[n], order[n + 1]
            sa, sb = stats[a], stats[b]
            # only merge when one of the two labels is also used by another vertebra. If both
            # labels are used once, merging would wipe out a level (it did on a neck scan)
            if not any(major[k] in (major[a], major[b]) for k in order if k not in (a, b)):
                continue
            mid = 0.5 * (sa["c"][2] + sb["c"][2])
            others = sorted([k for k in order if k not in (a, b)], key=lambda k: abs(stats[k]["c"][2] - mid))[:4]
            typ_h = float(np.median([stats[k]["s_max"] - stats[k]["s_min"] for k in others]))
            typ_v = float(np.median([stats[k]["vol"] for k in others]))
            pair_h = max(sa["s_max"], sb["s_max"]) - min(sa["s_min"], sb["s_min"])
            pair_v = sa["vol"] + sb["vol"]
            if pair_h > opt.split_height * typ_h or pair_v > 1.5 * typ_v:
                continue
            small, large = (a, b) if sa["vol"] <= sb["vol"] else (b, a)
            ss = stats[small]
            xsec = ss["vol"] / max(ss["s_max"] - ss["s_min"], float(geom.vox.min()))
            box = union_box(sa["box"], sb["box"])
            if contact_mm2(inst, a, b, box, geom) < opt.split_contact * xsec:
                continue
            region = inst[box]
            region[region == small] = large
            del stats[small]
            stats[large] = refresh_instance(inst, orig, geom, large, box)
            log["R5_split_bones_merged"] += 1
            merged = True
            break
        if not merged:
            return


# R6 head-to-feet order by dynamic programming
def typical_gaps(gaps):
    """for each gap between two vertebrae, the median of the gaps around it (not counting itself)"""
    n = len(gaps)
    if n < 2:
        return None
    typ = np.full(n, np.nan)
    for k in range(n):
        w = np.array([gaps[m] for m in range(max(0, k - 3), min(n, k + 4)) if m != k], dtype=np.float64)
        w = w[w > 0]
        if w.size == 0:
            continue
        med = float(np.median(w))
        w = w[(w > 0.5 * med) & (w < 1.6 * med)]
        if w.size:
            typ[k] = float(np.median(w))
    return typ


def order_labels(seq, opt):
    """seq = vertebra stats sorted head to feet. Gives one label per vertebra, 0 means dropped"""
    N = len(seq)
    if N == 0:
        return []
    V = np.zeros((N, NUM_LABELS + 1))
    for i, st in enumerate(seq):
        v = st["votes"][1:NUM_LABELS + 1]
        if v.sum() > 0:
            V[i, 1:] = v / v.sum()
    S = np.array([st["c"][2] for st in seq])
    typ = typical_gaps(S[:-1] - S[1:])

    def expected_missing(j, i):
        if typ is None:
            return None
        seg = typ[j:i]
        seg = seg[np.isfinite(seg)]
        if seg.size == 0:
            return None
        return max(0, int(round((S[j] - S[i]) / float(np.median(seg)))) - 1)

    best = np.full((N, NUM_LABELS + 1), NEG)
    back = {}
    for i in range(N):
        exps = [expected_missing(j, i) for j in range(i)]
        for L in range(1, NUM_LABELS + 1):
            cand, arg = V[i, L] - opt.drop_cost * i, None  # every instance before i dropped
            for j in range(i):
                drops = i - j - 1
                exp = exps[j]
                for Lp in range(L + 1, NUM_LABELS + 1):
                    if best[j, Lp] <= NEG / 2:
                        continue
                    skips = Lp - L - 1
                    cost = 0.0 if exp is None else opt.skip_cost * abs(skips - exp)
                    val = best[j, Lp] + V[i, L] - cost - opt.drop_cost * drops
                    if val > cand + 1e-12:
                        cand, arg = val, (j, Lp)
            best[i, L] = cand
            back[(i, L)] = arg
    final, end = NEG, None
    for i in range(N):
        for L in range(1, NUM_LABELS + 1):
            val = best[i, L] - opt.drop_cost * (N - 1 - i)
            if val > final + 1e-12:
                final, end = val, (i, L)
    labels = [0] * N
    node = end
    while node is not None:
        i, L = node
        labels[i] = L
        node = back[(i, L)]
    return labels


# R8 size guard: neighbouring vertebrae have similar sizes
def unevenness(vol):
    """sum of |log(size ratio)| over neighbouring vertebrae. A normal spine changes size slowly,
    so smaller is better"""
    r = 0.0
    for L in range(1, NUM_LABELS):
        a, b = vol[L], vol[L + 1]
        if a > 0 and b > 0:
            r += abs(math.log(b / a))
    return r


def size_guard(out, moves, log, eps=0.01):
    """moves = {(original label, new label): fragments that R4 gave to another vertebra}.
    A group goes back to its original label if that makes the sizes along the spine more even.
    Biggest groups first. Returns a list that says what was undone."""
    undone = []
    if not moves:
        return undone
    vol = np.bincount(out.ravel(), minlength=NUM_LABELS + 1)[:NUM_LABELS + 1].astype(np.float64)
    order = sorted(moves, key=lambda k: -sum(p["nvox"] for p in moves[k]))
    for orig, new in order:
        n = 0
        for p in moves[(orig, new)]:
            n += int(np.count_nonzero(p["mask"] & (out[p["box"]] == new)))
        if n == 0:
            continue
        trial = vol.copy()
        trial[new] -= n
        trial[orig] += n
        if unevenness(trial) < unevenness(vol) - eps:
            for p in moves[(orig, new)]:
                region = out[p["box"]]  # view
                region[p["mask"] & (region == new)] = orig
            vol = trial
            log["R8_moves_undone"] += 1
            log["R8_voxels_undone"] += n
            undone.append("kept %s piece out of %s" % (level_name(orig), level_name(new)))
    return undone


# R7 enclosed holes
def fill_holes(out, log):
    boxes = ndimage.find_objects(out, max_label=NUM_LABELS)
    for L in range(1, NUM_LABELS + 1):
        box = boxes[L - 1]
        if box is None:
            continue
        region = out[box]  # view
        m = region == L
        add = ndimage.binary_fill_holes(m) & ~m & (region == 0)
        n = int(np.count_nonzero(add))
        if n:
            region[add] = L
            log["R7_hole_voxels_filled"] += n


# R9 body blocks: one label per vertebral body, counted along a clearly visible spine
R9_BAND_MM = 20.0      # depth of the band at the front whose area shows the discs
R9_HALF_MM = 12.0      # half width of that band
R9_VALLEY = 0.18       # a disc is a dip at least this deep (fraction of a normal body area)
R9_RATIO = (0.72, 1.40)  # height compared with its neighbours: in this range it is one vertebra
R9_MAX_SLOPE = 0.85    # spine steeper than this (dy/dz) is too oblique for axial slices
R9_MIN_RUN = 5         # clean neighbouring blocks needed before any label is changed
R9_PURE = 0.80         # a block is "mixed" if its label has less than this share
R9_MARGIN_MM = 2.0     # right next to a disc plane the neighbour's own label stays
R9_ZONE_EXTRA = 12.0   # zone = body depth + this much behind the front (pedicles, laminae)
R9_ZONE_MAX = 55.0     # never deeper than this, the processes behind it follow by flood (r9_posterior)
R9_MAX_CHANGE = 0.50   # if R9 would change more than this share of the vertebra voxels, undo it


def ras_views(arr, affine):
    """arr turned and flipped so its axes run R, A, S, plus the voxel sizes in that order.
    None if the scan is oblique"""
    M = np.asarray(affine, dtype=np.float64)[:3, :3]
    col = np.sqrt((M ** 2).sum(axis=0))
    w = np.argmax(np.abs(M), axis=0)
    if sorted(w.tolist()) != [0, 1, 2] or np.any(np.abs(M[w, np.arange(3)]) < 0.9 * col):
        return None
    perm = [int(np.where(w == j)[0][0]) for j in range(3)]
    view = np.transpose(arr, perm)
    for j in range(3):
        if M[w[perm[j]], perm[j]] < 0:
            view = np.flip(view, axis=j)
    return view, col[perm]


def r9_profile(v, vox):
    """for every slice along S: where the front of the mask is (mm), the midline column, the mask area
    of a band at the front (cm2, it dips at every disc) and the slope dy/dz of the spine"""
    nx, ny, nz = v.shape
    vx, vy, vz = [float(a) for a in vox]
    U = v > 0
    has = U.any(axis=(0, 1))
    if has.sum() < 20:
        return None
    yf = np.full(nz, np.nan)
    for k in np.nonzero(has)[0]:
        cnt = U[:, :, k].sum(axis=0)
        cum = np.cumsum(cnt[::-1])
        yf[k] = (ny - 1 - int(np.searchsorted(cum, 0.015 * cum[-1]))) * vy
    ok = ~np.isnan(yf)
    yf = np.interp(np.arange(nz), np.nonzero(ok)[0], yf[ok])
    w = max(1, int(round(8.0 / vz)))
    ysm = ndimage.uniform_filter1d(ndimage.maximum_filter1d(yf, size=2 * w + 1, mode="nearest"),
                                   size=2 * w + 1, mode="nearest")
    prof = np.zeros(nz)
    xmid = np.zeros(nz)
    for k in np.nonzero(has)[0]:
        band = U[:, max(0, int((ysm[k] - R9_BAND_MM) / vy)):, k]
        xs = np.nonzero(band.any(axis=1))[0]
        if xs.size == 0:
            continue
        xc = int(np.median(xs))
        x0, x1 = max(0, int(xc - R9_HALF_MM / vx)), min(nx, int(xc + R9_HALF_MM / vx) + 1)
        prof[k] = band[x0:x1].sum() * vx * vy / 100.0
        xmid[k] = xc
    wt = max(1, int(round(12.0 / vz)))
    slope = np.gradient(ndimage.uniform_filter1d(ysm, size=2 * wt + 1, mode="nearest"), vz)
    return {"has": has, "ysm": ysm, "xmid": xmid, "prof": prof, "slope": slope}


def r9_blocks(P, vz):
    """vertebral bodies = the stretches between disc dips. Each block has z0, z1 (mm) and ok"""
    prof, has = P["prof"], P["has"]
    nz = len(prof)
    zg = np.arange(0.0, nz * vz, 1.0)
    pg = ndimage.uniform_filter1d(np.interp(zg, np.arange(nz) * vz, prof), size=3, mode="nearest")
    pos = pg[pg > 0.2]
    if pos.size < 30:
        return None
    amp = float(np.percentile(pos, 75))
    # the spine is the longest stretch with a visible front band, stray labels far away are ignored
    on = pg > 0.15 * amp
    gap = 12
    idx = np.nonzero(on)[0]
    if idx.size == 0:
        return None
    starts = [idx[0]]
    ends = []
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > gap:
            ends.append(a)
            starts.append(b)
    ends.append(idx[-1])
    j = int(np.argmax([e - s for s, e in zip(starts, ends)]))
    z_lo, z_hi = float(starts[j]), float(ends[j] + 1)
    pk, pr = signal.find_peaks(-pg, prominence=R9_VALLEY * amp, distance=8)
    cuts = [z_lo] + [float(z) for z in pk if z_lo + 4 < z < z_hi - 4] + [z_hi]
    blocks = [{"z0": cuts[i], "z1": cuts[i + 1], "h": cuts[i + 1] - cuts[i]} for i in range(len(cuts) - 1)]
    n = len(blocks)
    for i, b in enumerate(blocks):
        b["end"] = i in (0, n - 1)
    inner = [b["h"] for b in blocks if not b["end"]]
    for i, b in enumerate(blocks):
        refs = [blocks[q]["h"] for q in range(max(0, i - 4), min(n, i + 5)) if q != i and not blocks[q]["end"]]
        ref = float(np.median(refs)) if refs else (float(np.median(inner)) if inner else b["h"])
        b["ratio"] = b["h"] / ref if ref > 0 else 0.0
        a = int(b["z0"] / vz)
        c = max(int(b["z1"] / vz), a + 1)
        b["slope"] = float(np.max(np.abs(P["slope"][a:c])))
        b["ok"] = ((0.55 if b["end"] else R9_RATIO[0]) <= b["ratio"] <= R9_RATIO[1]) and b["slope"] <= R9_MAX_SLOPE
    return blocks, amp


def r9_zone_depth(v, vox, P, b):
    """how deep the vertebral body is (first run of mask from the front at the midline),
    turned into the depth of the zone to relabel"""
    nx, ny, nz = v.shape
    vx, vy, vz = [float(a) for a in vox]
    a, c = int(b["z0"] / vz), int(b["z1"] / vz)
    q = int(0.25 * (c - a))
    runs = []
    for k in range(a + q, max(c - q, a + q + 1)):
        if not P["has"][k]:
            continue
        xc = int(P["xmid"][k])
        col = v[max(0, int(xc - 10.0 / vx)):min(nx, int(xc + 10.0 / vx) + 1), :, k].any(axis=0)
        ys = np.nonzero(col)[0]
        if ys.size == 0:
            continue
        j, n, gap = int(ys.max()), 0, 0
        while j >= 0:
            if col[j]:
                n += 1
                gap = 0
            else:
                gap += 1
                if gap * vy > 2.0:
                    break
            j -= 1
        runs.append(n * vy)
    d = float(np.median(runs)) if len(runs) >= 3 else 30.0
    d = min(42.0, max(12.0, d))
    return min(R9_ZONE_MAX, d + 3.0 + R9_ZONE_EXTRA)


def r9_planes(P, blocks, vz):
    """disc planes between neighbouring blocks. On a curved spine a disc is tilted:
    z = z_cut - slope * (y - y_ref), with slope and y_ref taken at the cut"""
    cs = np.array([b["z0"] for b in blocks[1:]], dtype=np.float64)
    ks = np.minimum((cs / vz).astype(int), len(P["slope"]) - 1)
    return cs, P["slope"][ks], P["ysm"][ks] - 10.0


def r9_rows(z, ys, cs, sl, yref):
    """for every y row of an axial slice at height z: the block it is in (0 = lowest), and the cut heights"""
    cut = cs[None, :] - sl[None, :] * (ys[:, None] - yref[None, :])
    cut = np.maximum.accumulate(cut, axis=1)
    return (z >= cut).sum(axis=1), cut


def r9_votes(v, vox, P, blocks, cs, sl, yref):
    nx, ny, nz = v.shape
    vx, vy, vz = [float(a) for a in vox]
    nb = len(blocks)
    H = np.zeros((nb, NUM_LABELS + 1))
    zs = np.array([b["zone"] for b in blocks])
    for k in np.nonzero(P["has"])[0]:
        z = k * vz
        zd = zs[min(nb - 1, int((z >= cs).sum()))]
        xc = int(P["xmid"][k])
        y0 = max(0, int((P["ysm"][k] - zd) / vy))
        x0, x1 = max(0, int(xc - 30.0 / vx)), min(nx, int(xc + 30.0 / vx) + 1)
        s = v[x0:x1, y0:, k]
        if not (s > 0).any():
            continue
        bi, _ = r9_rows(z, np.arange(y0, ny) * vy, cs, sl, yref)
        flat = (bi[None, :] * (NUM_LABELS + 1) + s.astype(np.int64))[s > 0]
        H += np.bincount(flat, minlength=nb * (NUM_LABELS + 1)).reshape(nb, NUM_LABELS + 1)[:, :NUM_LABELS + 1]
    return H


def r9_align(frac):
    """frac = (n, 25) label shares per block, lowest block first. The labels have to be consecutive,
    one per block. A label that is clearly present in these blocks but gets no block costs half a block
    (the model used a label this choice cannot place). Returns the label of the lowest block, its score
    and its lead over the second best choice."""
    n = frac.shape[0]
    pmax = frac.max(axis=0)
    pmax[pmax < 0.15] = 0.0
    sc = []
    for base in range(1, NUM_LABELS - n + 2):
        hit = float(sum(frac[i, base + i] for i in range(n)))
        lost = float(pmax[1:base].sum() + pmax[base + n:].sum())
        sc.append((hit - 0.5 * lost, base, hit))
    if not sc:
        return None
    sc.sort(reverse=True)
    return sc[0][1], sc[0][2], sc[0][0] - (sc[1][0] if len(sc) > 1 else 0.0)


R9_POST_BELOW_MM = 45.0   # spinous processes slope down this far below their own level
R9_POST_ABOVE_MM = 10.0
R9_POST_STEPS = 90        # how far (in voxels) a label may travel along a process


def r9_posterior(v, zone, vox, z_lo, z_hi, lab_lo, lab_hi):
    """The spinous and transverse processes sit behind or beside the relabelled zone and still carry the
    old labels. Inside the label range R9 worked on, each of those voxels takes the label of the zone voxel
    that reaches it first through the mask (a flood outwards from the zone), but only if that label is one
    level away from its own. Other labels are not touched. Returns how many voxels changed."""
    vx, vy, vz = [float(a) for a in vox]
    nz = v.shape[2]
    a = max(0, int((z_lo - R9_POST_BELOW_MM) / vz))
    b = min(nz, int((z_hi + R9_POST_ABOVE_MM) / vz) + 2)
    if b <= a:
        return 0
    sub = v[:, :, a:b]
    inr = (sub >= lab_lo) & (sub <= lab_hi)
    zs = zone[:, :, a:b]
    free = inr & ~zs
    if not free.any():
        return 0
    idx = np.nonzero(free.any(axis=(1, 2)))[0], np.nonzero(free.any(axis=(0, 2)))[0], np.nonzero(free.any(axis=(0, 1)))[0]
    box = tuple(slice(max(0, int(q[0]) - R9_POST_STEPS), int(q[-1]) + R9_POST_STEPS + 1) for q in idx)
    sb, fb, sr = sub[box], free[box], (inr & zs)[box]
    cur = np.where(sr, sb, 0).astype(np.uint8)
    reach = sr.copy()
    ones = np.ones((3, 3, 3), dtype=bool)
    for _ in range(R9_POST_STEPS):
        grown = ndimage.grey_dilation(cur, footprint=ones)
        new = fb & ~reach & (grown > 0)
        if not new.any():
            break
        cur[new] = grown[new]
        reach |= new
    d = np.abs(cur.astype(np.int16) - sb.astype(np.int16))
    take = fb & reach & (d == 1)
    n = int(take.sum())
    if n:
        sb[take] = cur[take]
    return n


def r9_body_blocks(v, vox, log):
    """v = uint8 label volume with axes R, A, S, changed in place. Returns (changes, info)"""
    changes, info = [], {}
    nx, ny, nz = v.shape
    vx, vy, vz = [float(a) for a in vox]
    P = r9_profile(v, vox)
    if P is None:
        return changes, info
    res = r9_blocks(P, vz)
    if res is None:
        return changes, info
    blocks, amp = res
    info["blocks"] = blocks
    cs, sl, yref = r9_planes(P, blocks, vz)
    for b in blocks:
        b["zone"] = r9_zone_depth(v, vox, P, b)
    H = r9_votes(v, vox, P, blocks, cs, sl, yref)
    for i, b in enumerate(blocks):
        b["hist"] = H[i]
        b["nvox"] = int(H[i].sum())
        b["frac"] = H[i] / H[i].sum() if H[i].sum() > 0 else np.zeros(NUM_LABELS + 1)
        b["maj"] = int(np.argmax(H[i][1:])) + 1 if H[i].sum() > 0 else 0
    runs, cur = [], []
    for i, b in enumerate(blocks):
        if b["ok"]:
            cur.append(i)
        else:
            if cur:
                runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    info["runs"] = runs
    plan = []
    for run in runs:
        if len(run) < R9_MIN_RUN:
            continue
        al = r9_align(np.stack([blocks[i]["frac"] for i in run]))
        if al is None:
            continue
        base, score, lead = al
        info.setdefault("align", []).append((run[0], run[-1], base, score, lead))
        if score < 0.45 * len(run) or lead < max(1.0, 0.08 * len(run)):
            continue
        for j, i in enumerate(run):
            blocks[i]["target"] = base + j
        for i in run:
            b = blocks[i]
            if b["nvox"] > 0 and (b["maj"] != b["target"] or b["frac"][b["target"]] < R9_PURE):
                plan.append(i)
    info["plan"] = plan
    if not plan:
        return changes, info
    tgt = np.array([b.get("target", 0) if i in plan else 0 for i, b in enumerate(blocks)], dtype=np.int64)
    nb_all = np.array([b.get("target", 0) for b in blocks], dtype=np.int64)
    zs = np.array([b["zone"] for b in blocks])
    mz = R9_MARGIN_MM
    done = np.zeros(len(blocks), dtype=np.int64)
    changed_total = 0
    zone = np.zeros(v.shape, dtype=bool)
    for k in np.nonzero(P["has"])[0]:
        z = k * vz
        zd = zs[min(len(blocks) - 1, int((z >= cs).sum()))]
        xc = int(P["xmid"][k])
        y0 = max(0, int((P["ysm"][k] - zd) / vy))
        x0, x1 = max(0, int(xc - 30.0 / vx)), min(nx, int(xc + 30.0 / vx) + 1)
        s = v[x0:x1, y0:, k]
        if not (s > 0).any():
            continue
        zone[x0:x1, y0:, k] = True
        ys = np.arange(y0, ny) * vy
        bi, cut = r9_rows(z, ys, cs, sl, yref)
        t_row = tgt[bi]
        if not (t_row > 0).any():
            continue
        bad = (s > 0) & (s != t_row[None, :].astype(s.dtype)) & (t_row[None, :] > 0)
        # right next to a disc plane the model's label for the neighbouring body stays
        r = np.arange(len(bi))
        lo = np.where(bi > 0, cut[r, np.maximum(bi - 1, 0)], -1e9)
        up = np.where(bi < len(blocks) - 1, cut[r, np.minimum(bi, cut.shape[1] - 1)], 1e9)
        t_lo = np.where(bi > 0, nb_all[np.maximum(bi - 1, 0)], 0)
        t_up = np.where(bi < len(blocks) - 1, nb_all[np.minimum(bi + 1, len(blocks) - 1)], 0)
        keep = (((z - lo) < mz)[None, :] & (s == t_lo[None, :].astype(s.dtype))) | \
               (((up - z) < mz)[None, :] & (s == t_up[None, :].astype(s.dtype)))
        bad &= ~keep
        cnt = int(bad.sum())
        if cnt:
            s[bad] = np.broadcast_to(t_row[None, :], s.shape)[bad].astype(s.dtype)
            changed_total += cnt
            np.add.at(done, bi[bad.any(axis=0)], bad.sum(axis=0)[bad.any(axis=0)])
    for i in plan:
        b = blocks[i]
        b["changed"] = int(done[i])
        if done[i]:
            if b["maj"] == b["target"]:
                changes.append("R9 body %s cleaned (mixed labels)" % level_name(b["target"]))
            else:
                changes.append("R9 body %s (was %s)" % (level_name(b["target"]), level_name(b["maj"])))
    info["changed_vox"] = changed_total
    info["posterior_vox"] = 0
    if any(blocks[i]["maj"] > 0 and blocks[i]["maj"] != blocks[i]["target"] for i in plan):
        # a stretch was shifted, so the processes behind the whole planned stretch follow their body
        z_lo = min(blocks[i]["z0"] for i in plan)
        z_hi = max(blocks[i]["z1"] for i in plan)
        used = [blocks[i]["target"] for i in plan] + [blocks[i]["maj"] for i in plan if blocks[i]["maj"] > 0]
        info["posterior_vox"] = r9_posterior(v, zone, vox, z_lo, z_hi, min(used), max(used))
    return changes, info


def r9_apply(out, geom, log):
    """runs R9 on the tight box around the vertebrae. Undone if the sizes get less even, or if it would
    change more than R9_MAX_CHANGE of all vertebra voxels"""
    ax = [np.nonzero(out.any(axis=tuple(a for a in range(3) if a != d)))[0] for d in range(3)]
    if any(a.size == 0 for a in ax):
        return []
    box = tuple(slice(int(a[0]), int(a[-1]) + 1) for a in ax)
    got = ras_views(out[box], geom.affine)
    if got is None:
        return ["R9 skipped (scan is not axis aligned)"]
    view, vox = got
    work = np.ascontiguousarray(view)
    old = work.copy()
    changes, info = r9_body_blocks(work, vox, log)
    n = int(np.count_nonzero(work != old))
    if n == 0:
        return []
    vol_old = np.bincount(old.ravel(), minlength=NUM_LABELS + 1)[:NUM_LABELS + 1].astype(np.float64)
    vol_new = np.bincount(work.ravel(), minlength=NUM_LABELS + 1)[:NUM_LABELS + 1].astype(np.float64)
    why = None
    if n > R9_MAX_CHANGE * vol_old[1:].sum():
        why = "would change %.0f%% of the vertebra voxels" % (100.0 * n / vol_old[1:].sum())
    elif unevenness(vol_new) > unevenness(vol_old) + 0.02:
        why = "vertebra sizes would become less even"
    if why:
        log["R9_undone"] += 1
        return ["R9 undone: " + why]
    view[...] = work
    log["R9_voxels_relabelled"] += n
    log["R9_blocks_relabelled"] += len(changes)
    log["R9_process_voxels"] += int(info.get("posterior_vox", 0))
    return changes


# one case
LOG_KEYS = ["R1_low_hu_voxels_removed", "R3_off_spine_deleted", "R3_demoted_to_fragment",
            "R4_fragments_kept_own_label", "R4_fragments_attached", "R4_fragments_deleted", "R5_split_bones_merged",
            "R6_vertebrae_relabelled", "R6_vertebrae_dropped", "R8_moves_undone", "R8_voxels_undone",
            "R9_blocks_relabelled", "R9_voxels_relabelled", "R9_process_voxels", "R9_undone",
            "R7_hole_voxels_filled",
            "vox_attached", "vox_deleted"]


def process_case(job):
    case, opt = job
    t0 = time.time()
    log = dict((k, 0) for k in LOG_KEYS)
    in_dir = os.path.join(opt.pred_root, case)
    ref_img, lab = load_labels(in_dir)
    geom = Geometry(ref_img.affine)
    before = audit(lab, geom, opt.dup_frac)
    orig = lab.copy()

    # R1 not bone (only the part of the CT around the vertebrae is read, to save memory)
    if opt.ct_root:
        ct_path = os.path.join(opt.ct_root, case, "ct.nii.gz")
        if os.path.isfile(ct_path):
            ct_img = nib.load(ct_path)
            fg = ndimage.find_objects((lab > 0).astype(np.uint8))
            if tuple(ct_img.shape[:3]) != lab.shape:
                print("[%s] CT shape %s differs from mask shape %s, R1 skipped" % (case, ct_img.shape, lab.shape))
            elif fg and fg[0] is not None:
                box = fg[0]
                key = box + (0,) if len(ct_img.shape) == 4 else box
                ct_block = np.asanyarray(ct_img.dataobj[key])
                sub = lab[box]  # view
                low = (sub > 0) & (ct_block < opt.hu_min)
                log["R1_low_hu_voxels_removed"] = int(np.count_nonzero(low))
                sub[low] = 0
                del ct_block
            del ct_img
        else:
            print("[%s] no CT at %s, R1 skipped" % (case, ct_path))

    # R2 pieces, R3 off-spine
    pieces = split_into_pieces(lab, geom, opt.dup_frac)
    screen_vertebra_pieces(pieces, lab.shape, opt, log)

    # every vertebra piece gets its own id
    inst = np.zeros(lab.shape, dtype=np.int16)
    k = 0
    for p in pieces:
        if p["kind"] == "vertebra":
            k += 1
            region = inst[p["box"]]
            region[p["mask"]] = k
            p["id"] = k

    # R4 fragments
    attach_fragments(pieces, inst, geom, opt, log)
    attached = [p for p in pieces if p["kind"] == "attached"]
    del pieces

    # R5 split bones
    stats = instance_stats(inst, orig, geom)
    merge_split_bones(inst, orig, stats, geom, opt, log)

    # R6 order
    ids = sorted(stats, key=lambda q: -stats[q]["c"][2])
    seq = [stats[q] for q in ids]
    labels = order_labels(seq, opt)
    lut = np.zeros(int(inst.max()) + 1, dtype=np.uint8)
    changes = []
    for q, st, L in zip(ids, seq, labels):
        lut[q] = L
        was = int(np.argmax(st["votes"][1:])) + 1 if st["votes"][1:].sum() > 0 else 0
        if L == 0:
            # no valid level left: keep the model's labels there, do not delete bone
            log["R6_vertebrae_dropped"] += 1
            changes.append("%s kept as predicted (no free level)" % level_name(was))
        elif L != was:
            log["R6_vertebrae_relabelled"] += 1
            changes.append("%s>%s" % (level_name(was), level_name(L)))
    # fragments that R4 gave to a vertebra with another label (needed by R8)
    was_by_id = dict((q, int(np.argmax(st["votes"][1:])) + 1) for q, st in zip(ids, seq) if st["votes"][1:].sum() > 0)
    moves = {}
    for p in attached:
        here = inst[p["box"]][p["mask"]]
        here = here[here > 0]
        if here.size == 0:
            continue
        q = int(np.argmax(np.bincount(here)))
        if q < len(lut) and was_by_id.get(q, 0) not in (0, p["label"]) and lut[q] not in (0, p["label"]):
            moves.setdefault((p["label"], int(lut[q])), []).append(p)
    out = lut[inst]
    dropped_ids = [q for q, L in zip(ids, labels) if L == 0]
    if dropped_ids:
        keep = np.isin(inst, dropped_ids)
        out[keep] = orig[keep]
        del keep
    del inst

    # R8 size guard
    undone = size_guard(out, moves, log)
    if undone:
        changes.append("size guard: " + ", ".join(undone))

    # R9 body blocks
    if not opt.no_r9:
        try:
            changes += r9_apply(out, geom, log)
        except Exception as e:  # R9 is an add-on, an odd scan must not lose the rest of the clean-up
            changes.append("R9 skipped (%s: %s)" % (type(e).__name__, e))

    # R7 holes
    fill_holes(out, log)

    after = audit(out, geom, opt.dup_frac)
    out_dir = os.path.join(opt.out_root, case)
    save_labels(out_dir, out, ref_img)

    row = {"case": case}
    for key in AUDIT_KEYS:
        row["before_" + key] = before[key]
        row["after_" + key] = after[key]
    row.update(log)
    row["voxels_changed"] = int(np.count_nonzero(out != orig))
    row["pct_of_input_vertebra_voxels_changed"] = round(
        100.0 * row["voxels_changed"] / max(1, before["vertebra_voxels"]), 3)
    row["relabel_detail"] = "; ".join(changes)
    row["seconds"] = round(time.time() - t0, 1)
    print("[%s] pieces %d->%d, duplicates %d->%d, order errors %d->%d, voxels changed %.2f%% (%s) %.1fs"
          % (case, before["extra_pieces"], after["extra_pieces"], before["duplicate_labels"],
             after["duplicate_labels"], before["order_errors"], after["order_errors"],
             row["pct_of_input_vertebra_voxels_changed"], row["relabel_detail"] or "no relabel",
             row["seconds"]))
    sys.stdout.flush()
    return row


def find_cases(pred_root):
    cases = []
    for name in sorted(os.listdir(pred_root)):
        d = os.path.join(pred_root, name)
        if os.path.isdir(d) and (os.path.isfile(os.path.join(d, "combined_labels.nii.gz"))
                                 or os.path.isdir(os.path.join(d, "segmentations"))):
            cases.append(name)
    return cases


def main():
    ap = argparse.ArgumentParser(description="Post-process AI vertebrae masks (SuPreM warm-up step 4).")
    ap.add_argument("--pred_root", required=True, help="AbdomenAtlasDemoPredict folder from inference.py")
    ap.add_argument("--out_root", required=True, help="where the refined folder is written")
    ap.add_argument("--ct_root", default="", help="AbdomenAtlasDemo folder with <case>/ct.nii.gz (turns on R1)")
    ap.add_argument("--report", default="postprocessing_report.csv", help="CSV report path")
    ap.add_argument("--cases", nargs="*", default=None, help="only these case folders")
    ap.add_argument("--workers", type=int, default=1, help="cases processed in parallel")
    ap.add_argument("--hu_min", type=float, default=-100.0, help="R1: voxels below this HU are not bone")
    ap.add_argument("--dup_frac", type=float, default=0.5, help="R2: second piece this big is a vertebra")
    ap.add_argument("--max_lateral_mm", type=float, default=35.0, help="R3: max distance from spine line")
    ap.add_argument("--min_vert_frac", type=float, default=0.25, help="R3: min volume vs neighbours")
    ap.add_argument("--attach_mm", type=float, default=3.0, help="R4: fragments this close join a vertebra")
    ap.add_argument("--own_mm", type=float, default=10.0,
                    help="R4: a fragment level with its own-label vertebra and this close stays with it")
    ap.add_argument("--split_contact", type=float, default=0.5, help="R5: contact / cross-section to merge")
    ap.add_argument("--split_height", type=float, default=1.25, help="R5: max merged height vs typical")
    ap.add_argument("--no_r9", action="store_true", help="switch rule R9 (body blocks) off")
    ap.add_argument("--skip_cost", type=float, default=0.3, help="R6: cost per unexplained skipped level")
    ap.add_argument("--drop_cost", type=float, default=0.75, help="R6: cost for dropping a vertebra")
    opt = ap.parse_args()

    if os.path.abspath(opt.pred_root) == os.path.abspath(opt.out_root):
        sys.exit("out_root must differ from pred_root, the input is never overwritten")
    cases = opt.cases if opt.cases else find_cases(opt.pred_root)
    if not cases:
        sys.exit("no cases found in %s" % opt.pred_root)
    os.makedirs(opt.out_root, exist_ok=True)
    print("%d cases, writing to %s" % (len(cases), opt.out_root))

    jobs = [(c, opt) for c in cases]
    if opt.workers > 1:
        pool = Pool(opt.workers)
        rows = pool.map(process_case, jobs)
        pool.close()
        pool.join()
    else:
        rows = [process_case(j) for j in jobs]

    report_dir = os.path.dirname(os.path.abspath(opt.report))
    os.makedirs(report_dir, exist_ok=True)
    with open(opt.report, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    tot = lambda key: sum(int(r[key]) for r in rows)
    print("TOTAL over %d cases: extra pieces %d->%d, islands<1ml %d->%d, duplicate labels %d->%d, "
          "order errors %d->%d, relabelled %d, holes filled %d voxels"
          % (len(rows), tot("before_extra_pieces"), tot("after_extra_pieces"),
             tot("before_islands_under_1ml"), tot("after_islands_under_1ml"),
             tot("before_duplicate_labels"), tot("after_duplicate_labels"),
             tot("before_order_errors"), tot("after_order_errors"),
             tot("R6_vertebrae_relabelled"), tot("R7_hole_voxels_filled")))
    print("report: %s" % os.path.abspath(opt.report))


if __name__ == "__main__":
    main()
