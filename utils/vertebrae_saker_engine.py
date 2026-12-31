#!/usr/bin/env python3
"""
postprocessing_vertebrae.py - automatic clean-up of AI-predicted vertebra masks.

    python postprocessing_vertebrae.py --pred_dir AbdomenAtlasDemoPredict_raw \
                                       --ct_dir   AbdomenAtlasDemo \
                                       --out_dir  AbdomenAtlasDemoPredict

Each case is <pred_dir>/<case>/combined_labels.nii.gz + <ct_dir>/<case>/ct.nii.gz.
The input is never changed. Rules, applied in this order (distances in mm; only the thin
surface trim in rule 5 works voxel by voxel):

  1 blobs      remove small pieces that are far from the spine or are not bone
  2 bodies     follow the vertebral bodies, find the discs between them on the CT
  3 renumber   choose the single consecutive numbering that best fits the model's labels
  4 one bone   give every part of a bone (body, arch, processes) the name of its body
  5 clean-up   fix leftover fragments, fill enclosed holes, trim non-bone at the surface

If too little of the spine is visible to number it, only rules 1 and 5 are used.

Labels: 1..5 = L5..L1, 6..17 = T12..T1, 18..24 = C7..C1 (they increase towards the head).
Needs: numpy, scipy, nibabel, scikit-image.
"""
import argparse
import json
import os
import sys
import time
import traceback

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric

NAMES = (["background"] + [f"L{i}" for i in range(5, 0, -1)]
         + [f"T{i}" for i in range(12, 0, -1)] + [f"C{i}" for i in range(7, 0, -1)])
C2, C1 = 23, 24
CONN26 = np.ones((3, 3, 3), bool)

# Typical height (mm) of one vertebral body plus one disc, L5..C2. Only the proportions
# matter: the patient's own size is estimated as a scale factor in rule 3.
HEIGHT = np.array([0, 37, 37, 36, 35, 34, 31, 29, 28, 27, 26, 25, 24, 23, 22, 21, 21, 20,
                   18, 17, 17, 17, 18, 38], float)

P = dict(
    big_piece_mm3=1000.0,    # rule 1: pieces above this size are kept if near the spine
    link_mm=60.0,            # rule 1: largest gap between two big pieces of one spine
    far_mm=10.0,             # rule 1: small pieces further than this from the spine go
    min_piece_mm3=50.0,      # rule 1/5: smallest separate piece worth keeping
    bone_hu=150.0,           # rule 1: mean HU a small piece needs to count as bone
    end_mm=30.0,             # rule 2: the curve starts and stops within this of the ends
    ds=0.5,                  # rule 2: step along the centre line
    probe_mm=6.0,            # rule 2: radius of the disc sampled across the spine
    canal_mm=15.0,           # rule 4: how far behind the centre line the arch begins
    purity=0.90,             # rule 4: share of a body that must carry the label ...
    cover=0.90,              # rule 4: ... and share of the label that must lie in that body
    majority=0.65,           # rule 4: share needed for a solid rear piece to get one name
    edge_piece_mm3=300.0,    # rule 4: smallest rear part of a bone cut off by the scan
    smooth_mm=2.0,           # rule 4: smoothing of names inside re-decided bone
    trim_hu=50.0,            # rule 5: surface voxels darker than this are not bone
)


# ----------------------------------------------------------------------------- helpers
def pieces(mask):
    lab, n = ndi.label(mask, CONN26)
    return lab, np.bincount(lab[mask], minlength=n + 1)          # n[0] is always 0


def bounding_box(mask, zoom, pad_mm):
    out = []
    for ax in range(3):
        on = np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i != ax)))
        p = int(np.ceil(pad_mm / zoom[ax]))
        out.append(slice(max(0, on[0] - p), min(mask.shape[ax], on[-1] + 1 + p)))
    return tuple(out)


# ------------------------------------------------------------------------ rule 1: blobs
def linked_to_largest(lab, size, big, zoom):
    """
    The largest piece is the spine. Another big piece belongs to it only if the gap to what
    is already kept is at most link_mm (room for a vertebra or two that the model missed).
    """
    ids = np.flatnonzero(big)
    if len(ids) < 2:
        return big
    skin = {}
    for i, box in enumerate(ndi.find_objects(lab), 1):
        if big[i]:
            m = np.pad(lab[box] == i, 1)
            edge = np.argwhere(m & ~ndi.binary_erosion(m)) - 1
            skin[i] = (edge + [b.start for b in box]) * zoom
    keep = np.zeros_like(big)
    todo = [ids[size[ids].argmax()]]
    keep[todo] = True
    while todo:
        tree = cKDTree(skin[todo.pop()])
        for i in ids:
            if not keep[i] and tree.query(skin[i])[0].min() <= P["link_mm"]:
                keep[i] = True
                todo.append(i)
    return keep


def remove_blobs(seg, ct, zoom):
    """Keep the spine; keep a small piece only if it is close to the spine and is bone."""
    lab, n = pieces(seg > 0)
    size = n * zoom.prod()
    big = size >= P["big_piece_mm3"]
    if not big.any():
        return seg.copy()
    big = linked_to_largest(lab, size, big, zoom)
    # anything outside this box is further than far_mm from every big piece
    box = bounding_box(big[lab], zoom, P["far_mm"])
    out = np.zeros_like(seg)
    lab, seg, ct = lab[box], seg[box], ct[box]
    dist = ndi.distance_transform_edt(~big[lab], sampling=zoom)
    ids = np.arange(len(n))
    nearest = ndi.minimum(dist, lab, ids)
    with np.errstate(invalid="ignore", divide="ignore"):         # pieces outside the box
        hu = ndi.mean(ct, lab, ids)
    keep = big | ((nearest <= P["far_mm"]) & (hu >= P["bone_hu"]) & (size >= P["min_piece_mm3"]))
    keep[0] = False
    out[box] = np.where(keep[lab], seg, 0)
    return out


# ----------------------------------------------------------------------- rule 2: bodies
def centre_line(mask, zoom):
    """Curve through the vertebral bodies: the thickest, front-most, central bone column."""
    w = 2.0                                              # coarse grid is enough here
    shape = np.maximum(np.round(np.array(mask.shape) * zoom / w).astype(int), 1)
    grid = np.meshgrid(*[(np.arange(n) + .5) * w / z - .5 for n, z in zip(shape, zoom)],
                       indexing="ij")
    m = ndi.map_coordinates(ndi.gaussian_filter(mask.astype(np.float32), .5 * w / zoom),
                            grid, order=1, mode="nearest") > .5
    # close disc gaps so the bodies form one column
    p = 6
    q = np.pad(m, p)
    q = ndi.distance_transform_edt(~q) * w <= 6
    q = ndi.distance_transform_edt(q) * w > 6
    m2 = q[p:-p, p:-p, p:-p]
    radius = ndi.distance_transform_edt(np.pad(m2, 1))[1:-1, 1:-1, 1:-1] * w

    nx, ny, nz = m.shape
    mid = np.array([np.median(np.nonzero(m[:, :, k])[0]) if m[:, :, k].any() else np.nan
                    for k in range(nz)])
    ok = ~np.isnan(mid)
    mid = ndi.gaussian_filter1d(np.interp(np.arange(nz), np.flatnonzero(ok), mid[ok]), 10)
    side = np.abs(np.arange(nx)[:, None] - mid[None]) * w
    y = np.arange(ny)[None, :, None]
    front = np.where(m2 & (side <= 12)[:, None, :], y, -1).max((0, 1))
    front = ndi.median_filter(front, 5)
    depth = np.maximum(0, (front[None, None] - y) * w - radius)
    score = radius / (1 + (depth / 8) ** 2) / (1 + (side[:, None, :] / 20) ** 2)

    zz = np.flatnonzero(m.any((0, 1)))
    end = int(P["end_mm"] / w)

    def best(a, b):
        i = np.unravel_index(score[:, :, a:b].argmax(), (nx, ny, min(b, nz) - a))
        return i[0], i[1], i[2] + a
    start, stop = best(zz[0], zz[0] + end), best(max(zz[-1] + 1 - end, zz[0]), zz[-1] + 1)
    mcp = MCP_Geometric(1 / (.5 + score) ** 3)
    mcp.find_costs([start], [stop])
    path = np.array(mcp.traceback(stop)) * w + w / 2

    ds = P["ds"]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    u = np.arange(0, arc[-1], ds)
    line = np.stack([np.interp(u, arc, path[:, i]) for i in range(3)], 1)
    line = ndi.gaussian_filter1d(line, 8 / ds, axis=0, mode="nearest")
    t = np.gradient(line, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    t0, t1 = t[:int(10 / ds)].mean(0), t[-int(10 / ds):].mean(0)
    ext = np.arange(ds, 60, ds)[:, None]
    line = np.r_[line[0] - t0 / np.linalg.norm(t0) * ext[::-1], line,
                 line[-1] + t1 / np.linalg.norm(t1) * ext]
    return line


def profile_along(line, seg, ct, zoom):
    """Walk along the line; at each step sample CT and labels on a small cross-section."""
    ds = P["ds"]
    t = np.gradient(line, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    u = np.array([1., 0, 0]) - t[:, :1] * t
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(t, u)
    r = np.arange(-P["probe_mm"], P["probe_mm"] + .1, 1.5)
    a, b = [g.ravel() for g in np.meshgrid(r, r)]
    ok = a ** 2 + b ** 2 <= P["probe_mm"] ** 2
    pts = line[:, None] + u[:, None] * a[ok][:, None] + v[:, None] * b[ok][:, None]
    idx = (pts / zoom - .5).transpose(2, 0, 1)
    hu = ndi.map_coordinates(ct.astype(np.float32), idx, order=1, mode="constant",
                             cval=-1000).mean(1)
    lab = ndi.map_coordinates(seg, idx, order=0, mode="constant")
    votes = np.stack([(lab == k).mean(1) for k in range(25)], 1)
    filled = 1 - votes[:, 0]
    # A disc is darker than the bone around it, and the model leaves a gap there.
    base = np.maximum(ndi.percentile_filter(hu, 60, int(40 / ds)), 1)
    dark = np.clip((base - ndi.gaussian_filter1d(hu, .8 / ds)) / base, 0, 1)
    gap = 1 - ndi.gaussian_filter1d(filled, .8 / ds)
    disc = np.clip(1.2 * dark + .6 * gap, 0, 1.2)
    share = votes[:, 1:] / np.maximum(filled, 1e-3)[:, None] * (filled > .2)[:, None]
    return disc, share, filled


# --------------------------------------------------------------------- rule 3: renumber
def number_bodies(disc, share, filled):
    """
    Cut the line into bodies and name them, both at once, by dynamic programming.
    Names must be consecutive. The score rewards (a) agreement with the model's labels,
    (b) cuts placed on discs, (c) plausible heights; it punishes a disc left inside a body.
    The first and last body may be cut off by the scan. C1 has no body: see rule 4.
    Returns [(label, start, stop)] in steps along the line.
    """
    ds = P["ds"]
    inside = np.flatnonzero(filled > .5)
    if not len(inside):
        return []
    a0, a1 = inside[0], inside[-1] + 1
    n = a1 - a0
    vote = np.vstack([np.zeros(24), np.cumsum(share[a0:a1], 0)]) * ds
    d = disc[a0:a1]
    dsum = np.r_[0, np.cumsum(d ** 2)] * ds
    edge = int(5 / ds)

    def body(j, i, lab, h):
        agree = (vote[i, lab - 1] - vote[j, lab - 1]) / h * 10
        hidden = dsum[np.maximum(i - edge, 0)] - dsum[np.minimum(j + edge, n)]
        return agree - 2.5 * np.maximum(hidden, 0)

    def height(length, h):
        return -1.5 * (np.log(length * ds / h) / .15) ** 2

    best = (-np.inf, None)
    for scale in np.arange(.75, 1.3, .05):
        F = np.full((C1 + 1, n + 1), -1e9)
        B = np.zeros((C1 + 1, n + 1), int)
        for lab in range(1, C1):
            h = HEIGHT[lab] * scale
            lens = np.arange(int(.55 * h / ds), int(1.6 * h / ds))
            for i in range(1, n + 1):
                if lab > 1:
                    j = i - lens
                    j = j[j >= 0]
                    if len(j):
                        s = F[lab - 1][j] + body(j, i, lab, h) + height(i - j, h) + 10 * d[j]
                        k = s.argmax()
                        F[lab, i], B[lab, i] = s[k], j[k]
                if 4 <= i * ds <= 1.6 * h:                           # first body, may be cut
                    s = body(0, i, lab, h) + (height(i, h) if i * ds > h else 0)
                    if s > F[lab, i]:
                        F[lab, i], B[lab, i] = s, -1
            if lab > 1:                                           # last body, may be cut
                for j in range(max(0, n - int(1.6 * h / ds)), n - int(4 / ds)):
                    s = F[lab - 1][j] + body(j, n, lab, h) + 10 * d[j]
                    s += height(n - j, h) if (n - j) * ds > h else 0
                    if s > F[lab, n]:
                        F[lab, n], B[lab, n] = s, j
        lab = int(F[:, n].argmax())
        if F[lab, n] > best[0]:
            i, out, score = n, [], F[lab, n]
            while i > 0:
                j = B[lab, i]
                out.append((lab, a0 + max(j, 0), a0 + i))
                i, lab = j, lab - 1
            best = (score, out[::-1])
    if best[1] is None:
        return []
    # at a cut end, a slice of the next bone may have been added: stop at the last clear disc
    out = best[1]
    lab, s, e = out[-1]
    k = s + int(.6 * (e - s))
    if disc[k:e].max() >= .6:
        out[-1] = (lab, s, k + int(disc[k:e].argmax()))
    lab, s, e = out[0]
    k = s + int(.4 * (e - s))
    if disc[s:k].max() >= .6:
        out[0] = (lab, s + int(disc[s:k].argmax()), e)
    return out


# --------------------------------------------------------------------- rule 4: one bone
def ball(radius, zoom):
    n = [int(radius // z) for z in zoom]
    g = np.meshgrid(*[np.arange(-k, k + 1) * z for k, z in zip(n, zoom)], indexing="ij")
    return sum(x * x for x in g) <= radius ** 2 + 1e-6


def measure_lean(bodies, along, depth, side):
    """
    Spinous processes lean down, differently at each level and in each patient. For every
    body, find the lean at which the processes behind it separate best (deepest gaps).
    """
    ds, leans = P["ds"], np.arange(0, 1.45, .1)
    mid = (side < 7) & (depth > P["canal_mm"] + 3)
    table = []
    for _, s, e in bodies:
        h = (e - s) * ds
        lo, hi = s * ds - 1.5 * h, e * ds + .5 * h
        row = []
        for k in leans:
            w = along[mid] + k * (depth[mid] - P["canal_mm"])
            c = np.histogram(w, np.arange(lo, hi, 1.))[0].astype(float)
            c = ndi.gaussian_filter1d(c, 1)
            row.append(c.std() / max(c.mean(), 1e-6))
        table.append(row)
    return leans[ndi.gaussian_filter1d(np.array(table), 1., axis=0).argmax(1)]


def assign_bones(seg, ct, zoom, line, bodies, stats):
    """
    Give every mask voxel to the body it is best connected to *through bone*.
    Each body sends out a shortest-path search. Dark voxels and narrow dark gaps between
    bright bone (joints, discs) are expensive to cross, so names stop at joints. A name
    also pays for appearing far above or below its own level, after correcting for lean.
    Where the model's label already agrees with its body, that connected part is kept.
    """
    ds = P["ds"]
    coords = np.argwhere(seg > 0)
    at = tuple(coords.T)
    raw = seg[at]
    mm = (coords + .5) * zoom
    dist, pos = cKDTree(line).query(mm)
    along = pos * ds
    t = np.gradient(line, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    back_dir = np.array([0, -1., 0]) + t[:, 1:2] * t               # towards the back, RAS
    back_dir /= np.linalg.norm(back_dir, axis=1)[:, None]
    rel = mm - line[pos]
    depth, side = (rel * back_dir[pos]).sum(1), np.abs(rel[:, 0])

    g = np.clip(ndi.gaussian_filter(ct.astype(np.float32), .4 / zoom), -100, 900)
    gap = (ndi.grey_closing(g, footprint=ball(2.6, zoom)) - g)[at]
    slow = 1 + (np.clip(250 - g[at], 0, 300) / 60) ** 2 + (gap / 80) ** 2

    # bone graph (26 neighbours)
    index = np.full(seg.shape, -1, np.int32)
    index[at] = np.arange(len(coords))
    src, dst, cost = [], [], []
    for off in [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                if (i, j, k) > (0, 0, 0)]:
        a = tuple(slice(max(0, -o), s - max(0, o)) for o, s in zip(off, seg.shape))
        b = tuple(slice(max(0, o), s - max(0, -o)) for o, s in zip(off, seg.shape))
        p, q = index[a].ravel(), index[b].ravel()
        ok = (p >= 0) & (q >= 0)
        p, q = p[ok], q[ok]
        src.append(p)
        dst.append(q)
        cost.append(np.linalg.norm(np.array(off) * zoom) * (slow[p] + slow[q]) / 2)
    src, dst, cost = map(np.concatenate, (src, dst, cost))

    # starting points: the middle half of every body
    near = dist <= P["probe_mm"]
    seeds = {}
    for lab, s, e in bodies:
        q = (e - s) // 4
        seeds[lab] = near & (pos >= s + q) & (pos < e - q)
    middle = np.any(list(seeds.values()), 0)

    # labels the model got right: most of the body has it, and it lies in no other body
    keep = np.zeros(len(coords), np.uint8)
    trusted = []

    def main_part(lab, where):
        full = np.zeros(seg.shape, bool)
        full[tuple(coords[raw == lab].T)] = True
        comp, n = pieces(full)
        comp = comp[at]
        n = np.bincount(comp[where & (raw == lab)], minlength=len(n))
        n[0] = 0
        return comp == n.argmax() if n.any() else np.zeros(len(coords), bool)
    for lab, _, _ in bodies:
        mine, said = seeds[lab], (raw == lab) & middle       # away from the slanted discs
        if not mine.any() or not said.any():
            continue
        if (raw[mine] == lab).mean() >= P["purity"] and mine[said].mean() >= P["cover"]:
            part = main_part(lab, mine) & ~(middle & ~mine)
            if lab == C2:                        # the front ring of C1 often gets called C2
                part &= depth > -P["probe_mm"]
            keep[part] = lab
            trusted.append(lab)
    stats["trusted_labels"] = [NAMES[k] for k in trusted]

    span = {lab: (s, e) for lab, s, e in bodies}
    lean = dict(zip(span, measure_lean(bodies, along, depth, side)))
    stats["lean"] = {NAMES[k]: round(float(v), 1) for k, v in lean.items()}
    # C1 is a ring without a body: start from the model's own C1, next to the top of C2
    if bodies[-1][0] == C2 and (raw == C1).any():
        ring = main_part(C1, np.ones(len(coords), bool))
        if ring.sum() * zoom.prod() >= P["big_piece_mm3"]:
            seeds[C1] = ring & ~seeds[C2]
            keep[seeds[C1] & (keep == 0)] = C1
            span[C1] = (bodies[-1][2] - int(15 / ds), len(line))
            lean[C1] = 0

    def search(labels, walls):
        best = np.full(len(coords), np.inf)
        out = np.zeros(len(coords), np.uint8)
        for lab in labels:
            s, e = span[lab]
            w = along + lean[lab] * np.maximum(depth - P["canal_mm"], 0)
            extra = np.maximum(0, w - e * ds - 2) + np.maximum(0, s * ds - w - 2)
            local = (pos > s - 3 * (e - s)) & (pos < e + 2 * (e - s))
            if walls:                            # other bones' settled parts are walls
                local &= (keep == 0) | (keep == lab)
            ids = np.flatnonzero(local)
            back = np.full(len(coords), -1, np.int32)
            back[ids] = np.arange(len(ids))
            first = back[np.flatnonzero(seeds[lab] & local)]
            if not len(first):
                continue
            ok = local[src] & local[dst]
            graph = coo_matrix((cost[ok], (back[src[ok]], back[dst[ok]])),
                               shape=(len(ids),) * 2).tocsr()
            d = dijkstra(graph, directed=False, indices=first, min_only=True) + extra[ids]
            win = d < best[ids]
            best[ids[win]] = d[win]
            out[ids[win]] = lab
        return out

    # a good bone next to a bad one: the model often let the good name spill over, so the
    # part that is better connected to the bad neighbour is decided again
    bad = [lab for lab, _, _ in bodies if lab not in trusted]
    edge = sorted({k for b in bad for k in (b - 1, b, b + 1) if k in span})
    if bad:
        spill = np.isin(search(edge, walls=False), bad)
        keep[spill & np.isin(keep, [k for k in edge if k in trusted])] = 0
    out = search(list(seeds), walls=True)
    out[keep > 0] = keep[keep > 0]

    # one spinous process = one name: cut the midline rear bone at narrow dark gaps; if a
    # solid piece is mostly one bone, the rest of it follows (settled parts stay)
    solid = np.zeros(seg.shape, bool)
    solid[tuple(coords[(depth > P["canal_mm"]) & (side < 6) & (gap < 80)].T)] = True
    comp, n = ndi.label(solid)
    comp = comp[at]
    count = np.zeros((n + 1, C1 + 1), int)
    np.add.at(count, (comp, out), 1)
    total = count.sum(1)
    major = (count.max(1) >= P["majority"] * total) & (total * zoom.prod() >= 200)
    major[0] = False
    follow = major[comp] & (keep == 0)
    out[follow] = count.argmax(1)[comp[follow]]
    lost = out == 0                              # pieces no bone reaches: closest named bone
    if lost.any() and (~lost).any():
        _, k = cKDTree(mm[~lost]).query(mm[lost])
        out[lost] = out[~lost][k]
    # a cut scan can show the rear part of a bone whose body is outside the picture: bone
    # that lies clearly beyond the first/last body (lean-corrected) is the next bone along
    for (lab, s, e), other, step in ((bodies[0], bodies[min(1, len(bodies) - 1)], -1),
                                     (bodies[-1], bodies[max(-2, -len(bodies))], 1)):
        new = lab + step
        if new < 1 or new >= C1:
            continue
        # the end body may itself be cut: judge its full height from the body next to it
        full = int((other[2] - other[1]) * HEIGHT[lab] / HEIGHT[other[0]])
        s, e = (s, max(e, s + full)) if step > 0 else (min(s, e - full), e)
        w = along + lean[lab] * np.maximum(depth - P["canal_mm"], 0)
        margin = np.where(depth > P["canal_mm"], 5, 1)
        beyond = (w > e * ds + margin) if step > 0 else (w < s * ds - margin)
        part = np.zeros(seg.shape, bool)
        part[tuple(coords[beyond & (out == lab)].T)] = True
        comp, n = pieces(part)
        n[0] = 0
        ok = (n * zoom.prod() >= P["edge_piece_mm3"])[comp[at]]
        out[ok] = new
        keep[ok] = new
        stats.setdefault("cut_bones", []).extend([NAMES[new]] if ok.any() else [])

    res = np.zeros_like(seg)
    res[at] = out
    # smooth the names (not the outline) of re-decided bone: local majority, about 3 mm
    free = np.zeros(seg.shape, bool)
    free[at] = keep == 0
    if free.any():
        box = bounding_box(free, zoom, 10)
        view, top = res[box], np.zeros([b.stop - b.start for b in box], np.float32)
        new = view.copy()
        for lab in np.unique(view[free[box]]):
            v = ndi.gaussian_filter((view == lab).astype(np.float32), P["smooth_mm"] / zoom)
            win = v > top
            top[win], new[win] = v[win], lab
        view[free[box]] = new[free[box]]
    moved, front = res[at] != raw, depth <= P["canal_mm"]
    for name, part in (("3_renumber_bodies", moved & front), ("4_name_rear_parts", moved & ~front)):
        stats["rules"][name] = dict(voxels_changed=int(part.sum()), ml_removed=0.0,
                                    ml_changed=round(float(part.sum() * zoom.prod() / 1000), 2))
    return res


# --------------------------------------------------------------------- rule 5: clean-up
def tidy(seg, ct, zoom):
    """Re-home leftover fragments, fill enclosed holes, trim dark surface voxels."""
    out = seg.copy()
    vox = zoom.prod()
    boxes = ndi.find_objects(out)
    present = [k for k, b in enumerate(boxes, 1) if b is not None]
    for lab, box in enumerate(boxes, 1):                          # leftover fragments
        if box is None:
            continue
        box = tuple(slice(max(0, b.start - 2), b.stop + 2) for b in box)
        view = out[box]
        comp, n = pieces(view == lab)
        n[0] = 0
        for i in np.flatnonzero(n):
            if i == n.argmax() or n[i] * vox >= P["big_piece_mm3"]:
                continue
            part = comp == i
            ring = ndi.binary_dilation(part, CONN26) & ~part
            around = view[ring]
            around = around[(around > 0) & (around != lab)]
            if len(around):
                view[part] = np.bincount(around).argmax()
                continue
            # a loose bit above the top bone is skull, below the bottom bone it is sacrum
            shift = np.nonzero(part)[2].mean() - np.nonzero(comp == n.argmax())[2].mean()
            outside = (lab == present[-1] and shift > 0) or (lab == present[0] and shift < 0)
            if outside or n[i] * vox < P["min_piece_mm3"]:
                view[part] = 0
    smooth = ndi.median_filter(ct, 3)
    for _ in range(2):                                            # non-bone at the surface
        surface = (out > 0) & ndi.binary_dilation(out == 0)
        out[surface & (smooth < P["trim_hu"])] = 0
    for lab, box in enumerate(ndi.find_objects(out), 1):          # enclosed holes
        if box is None:
            continue
        view = out[box]
        full = ndi.binary_fill_holes(np.pad(view == lab, 1))[1:-1, 1:-1, 1:-1]
        view[full & (view == 0)] = lab
    return out


# ------------------------------------------------------------------------------- report
def describe(seg, zoom):
    ml = zoom.prod() / 1000
    rows = {}
    for lab, box in enumerate(ndi.find_objects(seg), 1):
        if box is not None:
            m = seg[box] == lab
            _, n = pieces(m)
            z = np.nonzero(m)[2].mean() + box[2].start
            rows[NAMES[lab]] = dict(volume_ml=round(float(m.sum() * ml), 2),
                                    pieces=int(len(n) - 1), height_mm=round(float(z * zoom[2]), 1))
    return rows


def refine(seg, ct, zoom, stats, stages=None):
    """
    All five rules on RAS-oriented arrays. If the visible spine is too short to number, it
    is not renumbered: only rules 1 and 5 are used, and the report says so.
    """
    def log(name, before, after):
        stats["rules"][name] = dict(
            voxels_changed=int((before != after).sum()),
            ml_changed=round(float((before != after).sum() * zoom.prod() / 1000), 2),
            ml_removed=round(float(((before > 0) & (after == 0)).sum() * zoom.prod() / 1000), 2))
        if stages is not None:
            stages[name] = after.copy()
    stats["rules"] = {}
    if not seg.any():
        return seg.copy()
    full = seg
    box = bounding_box(seg > 0, zoom, 15)
    seg, ct = seg[box], ct[box]
    a = remove_blobs(seg, ct, zoom)
    log("1_blobs", seg, a)
    box2 = bounding_box(a > 0, zoom, 15)
    a2, ct2 = a[box2], ct[box2]
    # the curve needs a separate lower and upper end region to run between
    visible = np.ptp(np.flatnonzero((a2 > 0).any((0, 1)))) * zoom[2]
    bodies = []
    if visible > 2 * P["end_mm"]:
        line = centre_line(a2 > 0, zoom)
        disc, share, filled = profile_along(line, a2, ct2, zoom)
        bodies = number_bodies(disc, share, filled)
    if not bodies:
        stats["warning"] = (f"only {visible:.0f} mm of spine could be used: names were not "
                            "checked, only rules 1 and 5 were applied")
    stats["bodies"] = [dict(name=NAMES[k], height_mm=(e - s) * P["ds"],
                            model_said={NAMES[i + 1]: round(float(v), 2) for i, v in
                                        enumerate(share[s:e].sum(0) / max(share[s:e].sum(), 1e-6))
                                        if v > .02}) for k, s, e in bodies]
    b = assign_bones(a2, ct2, zoom, line, bodies, stats) if bodies else a2.copy()
    c = tidy(b, ct2, zoom)
    log("5_cleanup", b, c)
    out = np.zeros_like(full)
    tmp = np.zeros_like(seg)
    tmp[box2] = c
    out[box] = tmp
    return out


def process_case(pred_dir, ct_dir, out_dir, case):
    t0 = time.time()
    img = nib.load(os.path.join(pred_dir, case, "combined_labels.nii.gz"))
    ct_img = nib.load(os.path.join(ct_dir, case, "ct.nii.gz"))
    raw = np.asarray(img.dataobj).astype(np.uint8)
    if raw.shape != ct_img.shape or not np.allclose(img.affine, ct_img.affine, atol=1e-3):
        raise ValueError(f"{case}: mask and CT do not share the same grid")
    ct = np.asarray(ct_img.dataobj).astype(np.int16, copy=False)
    to_ras = nib.io_orientation(img.affine)
    seg = nib.apply_orientation(raw, to_ras).astype(np.uint8)
    ct = nib.apply_orientation(ct, to_ras)
    zoom = np.zeros(3)
    zoom[to_ras[:, 0].astype(int)] = img.header.get_zooms()[:3]

    stats = dict(case=case, before=describe(seg, zoom))
    new = refine(np.ascontiguousarray(seg), ct, zoom, stats)
    stats["after"] = describe(new, zoom)

    final = nib.apply_orientation(new, inverse_orientation(to_ras)).astype(np.uint8)
    assert final.shape == raw.shape

    folder = os.path.join(out_dir, case, "segmentations")
    os.makedirs(folder, exist_ok=True)
    header = img.header.copy()
    nib.save(nib.Nifti1Image(final, img.affine, header),
             os.path.join(out_dir, case, "combined_labels.nii.gz"))
    for lab in range(1, 25):                       # separate masks come from the same array
        nib.save(nib.Nifti1Image((final == lab).astype(np.uint8), img.affine, header),
                 os.path.join(folder, f"vertebrae_{NAMES[lab]}.nii.gz"))
    stats["seconds"] = round(time.time() - t0, 1)
    return stats


def inverse_orientation(ornt):
    inv = np.zeros_like(ornt)
    for i, (ax, flip) in enumerate(ornt):
        inv[int(ax)] = [i, flip]
    return inv


def main():
    ap = argparse.ArgumentParser(description="Automatic clean-up of vertebra masks")
    ap.add_argument("--pred_dir", required=True, help="folder with the raw predictions")
    ap.add_argument("--ct_dir", required=True, help="folder with <case>/ct.nii.gz")
    ap.add_argument("--out_dir", required=True, help="folder for the refined copies")
    ap.add_argument("--cases", nargs="*", help="optional: only these case folders")
    ap.add_argument("--report", help="optional JSON file with what each rule changed")
    args = ap.parse_args()
    if os.path.abspath(args.pred_dir) == os.path.abspath(args.out_dir):
        ap.error("--out_dir must differ from --pred_dir: raw predictions are never overwritten")
    cases = sorted(c for c in os.listdir(args.pred_dir)
                   if os.path.isfile(os.path.join(args.pred_dir, c, "combined_labels.nii.gz")))
    cases = [c for c in cases if not args.cases or c in args.cases]
    if not cases:
        ap.error("no <case>/combined_labels.nii.gz found in --pred_dir")
    report, failed = [], []
    for case in cases:
        try:
            s = process_case(args.pred_dir, args.ct_dir, args.out_dir, case)
        except Exception as err:                   # one bad case must not stop the others
            traceback.print_exc()
            print(f"{case}: FAILED ({type(err).__name__}: {err})")
            failed.append(case)
            report.append(dict(case=case, error=f"{type(err).__name__}: {err}"))
            continue
        report.append(s)
        print(f"{case}: done in {s['seconds']} s")
        if "warning" in s:
            print(f"   WARNING: {s['warning']}")
        for name, r in s["rules"].items():
            print(f"   {name:28s} {r['ml_changed']:8.2f} ml changed, {r['ml_removed']:.2f} ml removed")
    if args.report:
        with open(args.report, "w") as f:
            json.dump(report, f, indent=1)
    if failed:
        sys.exit(f"{len(failed)} of {len(cases)} cases failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
