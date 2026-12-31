"""Automatic post-processing of SuPreM vertebra masks.

Error targeted: the model finds the bone but gives one vertebra two level names.
Deleting "extra" components would then remove real bone, so this script RENAMES first
and deletes only small pieces that are far from their own vertebra.

Steps (geometry of the predicted masks only; CT is not used):
  1. Find thoracolumbar vertebral bodies by eroding the union of all labels.
  2. Name the bodies T1-L5 from top to bottom with one ordered assignment that agrees
     best with the original labels.
  3. Give each body one name. Arches and processes follow the body their pedicles join.
     Rename detached pieces that touch another vertebra.
  4. Delete small far-away or tiny isolated pieces. Keep and flag anything uncertain.
Cervical levels only get step 4. No voxel is ever added to the foreground.

Usage: python postprocessing_vertebrae.py --input AbdomenAtlasDemoPredict_original \
                                          --output AbdomenAtlasDemoPredict
"""
import argparse, csv
from pathlib import Path
import nibabel as nib
import numpy as np
from nibabel import orientations as ornt
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

LEVELS = [f"C{i}" for i in range(1, 8)] + [f"T{i}" for i in range(1, 13)] + [f"L{i}" for i in range(1, 6)]
FIRST = LEVELS.index("T1") + 1          # working labels are 1..24 = C1..L5
S26 = np.ones((3, 3, 3), bool)

EROSION_MM = 5.0       # removes thin posterior elements, leaves body cores
MIN_CORE_MM3 = 800.0   # smaller cores are not treated as bodies
END_SUPPORT = 0.5      # top and bottom body must carry this share of their own name
FULL_SUPPORT = 0.8     # needed for every body when a level is skipped
SUSPECT_SHARE = 0.15   # a label is suspect behind the bodies if this share of its body voxels was wrong
SKIP_PENALTY = 0.5     # cost of skipping a level; a perfect match scores 1
PEDICLE_MM2 = 30.0     # contact with its own body that proves an arch chunk is named correctly
BRIDGE_MM = 1.5        # half-width of a bridge that is cut when judging a mislabelled arch
FAR_MM = 40.0          # a piece farther than this from its vertebra is a stray
MAX_DELETE_MM3 = 5000. # never delete anything larger than this
TINY_MM3 = 30.0        # isolated specks


def components(mask):
    lab, n = ndi.label(mask, S26)
    return lab, np.bincount(lab.ravel(), minlength=n + 1)


def grown(box, shape, pad):
    return tuple(slice(max(0, s.start - p), min(n, s.stop + p)) for s, n, p in zip(box, shape, pad))


def name_bodies(overlap):
    """Strictly descending level per body (top to bottom), maximum label agreement."""
    overlap = overlap / overlap.sum(1, keepdims=True)     # every body counts equally
    n, m = overlap.shape
    pen = SKIP_PENALTY
    best = np.full((n, m), -np.inf); back = np.zeros((n, m), int)
    best[0] = overlap[0]
    for i in range(1, n):
        for k in range(i, m):
            prev = [best[i - 1, j] - pen * (k - j - 1) for j in range(k)]
            back[i, k] = int(np.argmax(prev)); best[i, k] = overlap[i, k] + max(prev)
    out = [int(np.argmax(best[-1]))]
    for i in range(n - 1, 0, -1):
        out.append(int(back[i, out[-1]]))
    return out[::-1]


def oversized(cl, size, cores):
    """Cores much larger than the bodies directly above and below."""
    if len(cores) < 3:
        return []
    z = [p[2] for p in ndi.center_of_mass(cl > 0, cl, cores)]
    c = [cores[i] for i in np.argsort(z)]
    return [k for i, k in enumerate(c)
            if size[k] > 1.8 * np.median([size[n] for n in c[max(0, i - 1):i] + c[i + 1:i + 2]])]


def follow_pedicles(piece, body, spacing):
    """Name each voxel of a piece after the body it reaches first, walking inside the piece."""
    touch = np.zeros_like(body)
    grow = ndi.grey_dilation(body, footprint=S26)
    touch[piece] = grow[piece]
    n = np.bincount(touch[piece], minlength=25); n[0] = 0
    if not n.any():
        return None
    seeds = [l for l in range(25) if n[l] >= 0.2 * n.sum()]
    if len(seeds) == 1:
        return np.where(piece, seeds[0], 0)
    ids = np.full(piece.shape, -1); ids[piece] = np.arange(piece.sum())
    rows, cols, w = [], [], []
    for d in np.ndindex(3, 3, 3):
        d = np.array(d) - 1
        if tuple(d) <= (0, 0, 0):
            continue
        a = ids[tuple(slice(max(0, -k), m - max(0, k)) for k, m in zip(d, ids.shape))]
        b = ids[tuple(slice(max(0, k), m - max(0, -k)) for k, m in zip(d, ids.shape))]
        both = (a >= 0) & (b >= 0)
        rows.append(a[both]); cols.append(b[both]); w.append(np.full(both.sum(), np.linalg.norm(d * spacing)))
    n = int(piece.sum())
    g = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    start = touch[piece]
    dist = np.stack([dijkstra(g, directed=False, indices=np.flatnonzero(start == l), min_only=True) for l in seeds])
    out = np.zeros_like(body); out[piece] = np.array(seeds)[dist.argmin(0)]
    return out


def cut_bridges(mask, spacing):
    """Split a mask at thin bridges; every voxel gets the number of its chunk."""
    d = ndi.distance_transform_edt(np.pad(mask, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    seeds, _ = components(d > BRIDGE_MM)
    if not seeds.any():
        return components(mask)[0]
    out = seeds.copy()
    while True:                                          # grow the seeds back inside the mask
        ring = mask & (out == 0) & ndi.binary_dilation(out > 0, S26)
        if not ring.any():
            break
        out[ring] = ndi.grey_dilation(out, footprint=S26)[ring]
    rest, _ = components(mask & (out == 0))
    out[rest > 0] = rest[rest > 0] + out.max()
    return out


def refine(lab, spacing):
    """lab: int array in RAS+ order, 0 background, 1..24 = C1..L5. Returns new array, log."""
    log, vox = [], float(np.prod(spacing))
    pad = [int(np.ceil(EROSION_MM / s)) + 2 for s in spacing]
    full = np.zeros_like(lab)
    if not lab.any():
        return full, log
    region = grown(ndi.find_objects((lab > 0).astype(np.uint8))[0], lab.shape, pad)
    old = lab[region]; new = old.copy(); fg = old > 0

    def note(action, level, to, mask_or_n, why):
        n = int(mask_or_n if np.isscalar(mask_or_n) else mask_or_n.sum())
        log.append(dict(action=action, level=level, to=to, volume_mm3=round(n * vox, 1), reason=why))

    # 1. body cores; an oversized core (two bodies joined by a bone bridge) is eroded further
    depth = ndi.distance_transform_edt(np.pad(fg, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    core = depth > EROSION_MM
    cl, size = components(core)
    big = [c for c in range(1, len(size)) if size[c] * vox >= MIN_CORE_MM3]
    fused = oversized(cl, size, big)
    for c in fused:
        box = ndi.find_objects(cl)[c - 1]
        here = cl[box] == c
        for extra in np.arange(1.0, 6.1, 0.5):
            sub, ss = components(here & (depth[box] > EROSION_MM + extra))
            parts = [j for j in range(1, len(ss)) if ss[j] * vox >= MIN_CORE_MM3 / 4]
            if len(parts) > 1:
                _, idx = ndi.distance_transform_edt(~np.isin(sub, parts), sampling=spacing, return_indices=True)
                near = sub[tuple(idx)]; top = cl.max()
                for n, j in enumerate(parts[1:], 1):
                    cl[box][here & (near == j)] = top + n
                note("split", "", "", int(size[c]), f"joined core split into {len(parts)} bodies")
                break
    size = np.bincount(cl.ravel())
    big = [c for c in range(1, len(size)) if size[c] * vox >= MIN_CORE_MM3]
    keep = []
    for c in big:
        votes = np.bincount(old[cl == c], minlength=25)
        if votes[FIRST:].sum() > 0.5 * votes.sum():      # ignore cervical bodies
            keep.append((c, votes[FIRST:].astype(float)))
    z = ndi.center_of_mass(core, cl, [c for c, _ in keep]) if keep else []
    order = sorted(range(len(keep)), key=lambda i: -z[i][2])
    keep = [keep[i] for i in order]
    owner = {}
    # 2. ordered names. Trusted when the top and bottom bodies agree with their names and the
    #    bodies between them fill every level (counting), or when every body agrees strongly.
    ok = 0 < len(keep) <= 17
    if ok:
        names = name_bodies(np.array([v for _, v in keep]))
        support = [v[k] / v.sum() for (_, v), k in zip(keep, names)]
        counted = names[-1] - names[0] + 1 == len(names)
        ok = min(support[0], support[-1]) >= END_SUPPORT and (counted or min(support) >= FULL_SUPPORT)
        for (c, v), k, q in zip(keep, names, support):
            seen = ", ".join(f"{LEVELS[FIRST - 1 + j]} {100 * v[j] / v.sum():.0f}%" for j in np.argsort(-v) if v[j] > 0.02 * v.sum())
            note("body", LEVELS[FIRST - 1 + int(v.argmax())], LEVELS[FIRST - 1 + k], int(size[c]), f"original labels: {seen}")
    if not ok:
        note("flag", "", "", 0, f"{len(keep)} body cores, order not trustworthy; renaming skipped")
    else:
        for a, b in zip(names, names[1:]):
            if b - a > 1:
                note("flag", LEVELS[FIRST - 1 + a], LEVELS[FIRST - 1 + b], 0, "level skipped between bodies")
        for (c, _), k in zip(keep, names):
            owner[c] = FIRST + k
        # 3a. one name per body: grow each core back by the erosion depth, inside the mask
        idc = np.zeros_like(cl)
        for c in owner:
            idc[cl == c] = c
        d, ind = ndi.distance_transform_edt(idc == 0, sampling=spacing, return_indices=True)
        near = fg & (d <= EROSION_MM + max(spacing))
        lut = np.zeros(cl.max() + 1, old.dtype)
        for c, l in owner.items():
            lut[c] = l
        target = lut[idc[tuple(ind)]]
        body = np.zeros_like(old); body[near] = target[near]
        for l in sorted(set(owner.values())):
            for src in np.unique(old[body == l]):
                if src != l:
                    note("rename_body", LEVELS[src - 1], LEVELS[l - 1], (body == l) & (old == src), "one vertebral body, one name")
        suspect = set()
        for src in range(FIRST, 25):
            at_bodies = body[(old == src) & (body > 0)]
            if at_bodies.size and np.mean(at_bodies != src) >= SUSPECT_SHARE:
                suspect.add(src)
        new[near] = target[near]
        # 3b. arches and processes: a mislabelled part takes the name of the body its pedicles join
        for src in sorted(suspect):
            pl, sz = components((old == src) & (body == 0))
            for j, box in enumerate(ndi.find_objects(pl), 1):
                if sz[j] * vox < TINY_MM3:
                    continue
                r = grown(box, old.shape, (2, 2, 2)); piece = pl[r] == j
                part = follow_pedicles(piece, body[r], spacing)
                if part is None:
                    continue
                for to in np.unique(part[piece]):
                    if to != src:
                        note("rename_arch", LEVELS[src - 1], LEVELS[to - 1], piece & (part == to), "joined to this body")
                new[r][piece] = part[piece]

        # what kept a suspect name: cut thin bridges, then judge each chunk by what it joins
        beside = {l + k for l in suspect for k in (-1, 1) if FIRST <= l + k <= 24} - suspect
        for src in sorted(suspect) + sorted(beside):
            left = (new == src) & (old == src) & (body == 0)
            found = ndi.find_objects(left.astype(np.uint8))
            if not found:
                continue
            r = grown(found[0], old.shape, (2, 2, 2))
            left = left[r]; chunk = cut_bridges(left, spacing); before = new[r].copy()
            for j, box in enumerate(ndi.find_objects(chunk), 1):
                if box is None:
                    continue
                q = grown(box, chunk.shape, (2, 2, 2)); piece = chunk[q] == j
                ring = ndi.binary_dilation(piece, S26) & ~left[q]
                own = np.count_nonzero(body[r][q][ring] == src) * vox ** (2 / 3)
                if piece.sum() * vox < TINY_MM3 or own >= PEDICLE_MM2:       # joined to its own body: keep
                    continue
                nb = np.bincount(before[q][ring], minlength=25); nb[0] = 0
                if src in beside:      # stricter: must join the other vertebra more than its own
                    nb[src] += np.count_nonzero(ndi.binary_dilation(piece, S26) & ~piece & left[q])
                to = int(nb.argmax())
                if nb.any() and to != src and to >= FIRST:
                    new[r][q][piece] = to
                    note("rename_arch", LEVELS[src - 1], LEVELS[to - 1], piece, "chunk behind a thin bridge")

    # 3c / 4. detached pieces, largest first
    for _ in range(3):
        changed = False
        for l in range(1, 25):
            found = ndi.find_objects((new == l).astype(np.uint8))
            if not found:
                continue
            view = new[grown(found[0], new.shape, (2, 2, 2))]     # edits below write through to new
            pl, sz = components(view == l)
            if len(sz) <= 2:
                continue
            anchor = int(np.argmax(sz[1:]) + 1)
            if owner:
                at_body = pl[body[grown(found[0], new.shape, (2, 2, 2))] == l]
                at_body = at_body[at_body > 0]
                if at_body.size:
                    anchor = int(np.bincount(at_body).argmax())
            dist = ndi.distance_transform_edt(pl != anchor, sampling=spacing)
            boxes = ndi.find_objects(pl)
            for j in np.argsort(-sz[1:]) + 1:
                if j == anchor:
                    continue
                r = grown(boxes[j - 1], view.shape, (2, 2, 2)); piece = pl[r] == j
                ring = ndi.binary_dilation(piece, S26) & ~piece
                nb = view[r][ring]; nb = nb[(nb > 0) & (nb != l)]
                v = sz[j] * vox; far = dist[r][piece].min()
                if nb.size:
                    to = int(np.bincount(nb).argmax())
                    if owner and to >= FIRST and l >= FIRST:
                        view[r][piece] = to; changed = True
                        note("rename_piece", LEVELS[l - 1], LEVELS[to - 1], piece, "detached from its vertebra, touches another")
                elif (far > FAR_MM and v <= MAX_DELETE_MM3) or v < TINY_MM3:
                    view[r][piece] = 0; changed = True
                    note("delete", LEVELS[l - 1], "", piece, f"isolated, {far:.0f} mm from its vertebra")
        if not changed:
            break
    # what is still detached is kept on purpose
    for l in range(1, 25):
        _, sz = components(new == l)
        if len(sz) > 2:
            note("flag", LEVELS[l - 1], "", int(sz[1:].sum() - sz[1:].max()), "detached piece kept for review")
        elif len(sz) == 1 and (old == l).any():
            note("flag", LEVELS[l - 1], "", 0, "level is empty after processing")
    assert not np.any((new > 0) & ~fg)
    full[region] = new
    return full, log


def run_case(src, dst):
    comb = nib.load(src / "combined_labels.nii.gz")
    raw = np.asanyarray(comb.dataobj)
    lab = np.zeros(comb.shape, np.int16); code = {}
    for i, lev in enumerate(LEVELS, 1):
        m = np.asanyarray(nib.load(src / "segmentations" / f"vertebrae_{lev}.nii.gz").dataobj) > 0
        if np.any(lab[m]):
            raise ValueError(f"{src.name}: {lev} overlaps another level")
        lab[m] = i
        if m.any():
            v, c = np.unique(raw[m], return_counts=True); code[i] = v[c.argmax()]
    # integer used for each level in combined_labels, learned from the files themselves
    # (SuPreM may number the spine upward or downward)
    if not code:
        raise ValueError(f"{src.name}: all vertebra masks are empty")
    if len(set(code.values())) != len(code):
        raise ValueError(f"{src.name}: two levels share one number in combined_labels: {code}")
    lut = np.zeros(25, comb.get_data_dtype())
    for step in (1, -1):
        base = {float(v) - step * i for i, v in code.items()}
        if len(base) == 1:
            code = {i: base.copy().pop() + step * i for i in range(1, 25)}
            break
    for i, v in code.items():
        lut[i] = v
    to_ras = ornt.io_orientation(comb.affine)
    ras = ornt.apply_orientation(lab, to_ras)
    sp = np.empty(3); sp[to_ras[:, 0].astype(int)] = comb.header.get_zooms()[:3]
    out, log = refine(ras, sp)
    back = ornt.ornt_transform(np.array([[0, 1], [1, 1], [2, 1]]), to_ras)
    out = ornt.apply_orientation(out, back)
    unknown = set(np.unique(out)) - {0} - set(code)
    if unknown:
        raise ValueError(f"{src.name}: no combined_labels number known for {[LEVELS[i - 1] for i in unknown]}")
    if out.shape != lab.shape:
        raise RuntimeError("orientation round trip failed")
    (dst / "segmentations").mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(lut[out], comb.affine, comb.header),
             dst / "combined_labels.nii.gz")
    for i, lev in enumerate(LEVELS, 1):
        ref = nib.load(src / "segmentations" / f"vertebrae_{lev}.nii.gz")
        nib.save(nib.Nifti1Image((out == i).astype(ref.get_data_dtype()), ref.affine, ref.header),
                 dst / "segmentations" / f"vertebrae_{lev}.nii.gz")
    print(f"\n{src.name}: renamed {np.count_nonzero((lab != out) & (out > 0))} voxels, "
          f"deleted {np.count_nonzero((lab > 0) & (out == 0))} of {np.count_nonzero(lab)}")
    for r in log:
        print("  {action:13s}{level:>4s} -> {to:4s}{volume_mm3:>10.1f} mm3  {reason}".format(**r))
    return [dict(case=src.name, **r) for r in log]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    a = ap.parse_args()
    if a.input.resolve() == a.output.resolve():
        ap.error("--output must differ from --input")
    cases = sorted(p for p in a.input.iterdir() if (p / "combined_labels.nii.gz").is_file())
    if not cases:
        ap.error(f"no cases found in {a.input}")
    rows = [r for c in cases for r in run_case(c, a.output / c.name)]
    log = a.output.parent / (a.output.name + "_edit_log.csv")   # kept outside the submission folder
    with open(log, "w", newline="") as f:
        w = csv.DictWriter(f, ["case", "action", "level", "to", "volume_mm3", "reason"]); w.writeheader(); w.writerows(rows)
    print("\nEdit log:", log)


if __name__ == "__main__":
    main()
