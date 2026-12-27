#!/usr/bin/env python3
"""Post-process SuPreM vertebrae predictions.

Requires NumPy, SciPy and scikit-image. Install nibabel for NIfTI I/O.
Run with --help for the input and output options.
"""
from __future__ import annotations
import argparse
import gzip
import json
import struct
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

try:
    import nibabel as nib
except ImportError:
    nib = None

NAMES = ["background"] + [f"vertebrae_L{i}" for i in range(5, 0, -1)] + [
    f"vertebrae_T{i}" for i in range(12, 0, -1)
] + [f"vertebrae_C{i}" for i in range(7, 0, -1)]
CONNECT = np.ones((3, 3, 3), dtype=bool)


def load_volume(path):
    if nib is not None:
        im = nib.load(str(path))
        return np.asanyarray(im.dataobj), im, im.affine
    with gzip.open(path, "rb") as f:
        h = f.read(352)
        if struct.unpack_from("<i", h)[0] != 348:
            raise ValueError("Fallback requires little-endian NIfTI-1")
        ndim, *dims = struct.unpack_from("<8h", h, 40)
        if ndim != 3 or struct.unpack_from("<h", h, 254)[0] <= 0:
            raise ValueError("Fallback requires a 3D NIfTI with sform")
        shape = tuple(dims[:3])
        dt = np.dtype({2:"u1", 4:"<i2", 8:"<i4", 16:"<f4", 64:"<f8", 512:"<u2"}[
            struct.unpack_from("<h", h, 70)[0]])
        offset = int(struct.unpack_from("<f", h, 108)[0])
        f.read(offset - 352)
        a = np.frombuffer(f.read(int(np.prod(shape)) * dt.itemsize), dtype=dt).reshape(shape, order="F")
    slope, inter = struct.unpack_from("<2f", h, 112)
    if slope not in (0, 1) or inter != 0:
        a = a.astype(np.float32) * (slope or 1) + inter
    aff = np.eye(4)
    aff[:3] = np.array(struct.unpack_from("<12f", h, 280)).reshape(3, 4)
    return a, h, aff


def save_volume(path, array, reference, affine):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if nib is not None:
        header = reference.header.copy()
        header.set_data_dtype(np.uint8)
        header.set_slope_inter(1., 0.)
        im = nib.Nifti1Image(np.asarray(array, dtype=np.uint8), affine, header)
        q, qc = reference.get_qform(coded=True)
        s, sc = reference.get_sform(coded=True)
        im.set_qform(q, int(qc))
        im.set_sform(s, int(sc))
        nib.save(im, str(path))
        return
    h = bytearray(reference)
    struct.pack_into("<8h", h, 40, 3, *array.shape, 1, 1, 1, 1)
    struct.pack_into("<2h", h, 70, 2, 8)
    struct.pack_into("<3f", h, 108, 352., 1., 0.)
    struct.pack_into("<2f", h, 124, float(array.max()), float(array.min()))
    h[348:352] = bytes(4)
    with gzip.open(path, "wb", compresslevel=1) as f:
        f.write(h)
        for i in range(0, array.shape[2], 16):
            f.write(np.asarray(array[:, :, i:i+16], dtype=np.uint8).tobytes(order="F"))


def expand_box(box, shape, pad):
    return tuple(slice(max(0, s.start - int(p)), min(n, s.stop + int(p)))
                 for s, n, p in zip(box, shape, pad))


def global_box(parent, child):
    return tuple(slice(p.start+c.start, p.start+c.stop) for p, c in zip(parent, child))


def inner_box(parent, child):
    return tuple(slice(c.start-p.start, c.stop-p.start) for p, c in zip(parent, child))


def ellipsoid(radius_mm, spacing):
    n = np.ceil(radius_mm / spacing).astype(int)
    grid = np.ogrid[tuple(slice(-v, v+1) for v in n)]
    return sum((a*s)**2 for a, s in zip(grid, spacing)) <= radius_mm**2 + 1e-6


def count_labels_chunked(labels, n):
    """Count labels in chunks to save memory."""
    counts = np.zeros(n + 1, dtype=np.int64)
    for z in range(0, labels.shape[2], 8):
        counts += np.bincount(labels[:, :, z:z+8].ravel(), minlength=n+1)
    return counts

def component_anchors(raw, affine, spacing):
    """Find the largest component and smaller fragments of each label."""
    anchors = np.zeros(raw.shape, dtype=np.uint8)
    fragments, centers, volumes = [], {}, {}
    voxel_mm3 = float(np.prod(spacing))
    for k, box in enumerate(ndi.find_objects(raw, max_label=24), start=1):
        if box is None:
            continue
        cc, n = ndi.label(raw[box] == k, structure=CONNECT)
        counts = count_labels_chunked(cc, n)
        counts[0] = 0
        main_id = int(counts.argmax())
        objects = ndi.find_objects(cc)
        main_box = objects[main_id-1]
        main = cc[main_box] == main_id
        full_main_box = global_box(box, main_box)
        anchors[full_main_box][main] = k
        centers[k] = (affine @ np.r_[np.array(ndi.center_of_mass(main)) +
                                     [s.start for s in full_main_box], 1])[:3]
        volumes[k] = float(counts[main_id] * voxel_mm3)
        for j, local in enumerate(objects, start=1):
            if j != main_id and counts[j]:
                fragments.append((k, global_box(box, local), cc[local] == j))
    return anchors, fragments, centers, volumes


def repair_numbering(raw, centers, affine, spacing):
    """Correct inconsistent L5-T1 labels using ordered vertebral cores."""
    from skimage.segmentation import watershed
    if not all(k in centers for k in range(1,18)):
        return raw, {"status":"skipped_incomplete_thoracolumbar_chain"}, []
    pts=np.array([(np.linalg.inv(affine) @ np.r_[centers[k],1])[:3] for k in range(1,18)])
    pad=np.ceil(70./spacing)
    loc=tuple(slice(max(0,int(v-d)),min(n,int(w+d)+1))
              for v,w,d,n in zip(pts.min(0),pts.max(0),pad,raw.shape))
    local=raw[loc]
    mask=(local>0)&(local<=17)
    dt=ndi.distance_transform_edt(mask,sampling=spacing)
    vv=float(abs(np.linalg.det(affine[:3,:3])))
    selected=None
    for radius in (6.,5.5,5.,4.5):
        cc,n=ndi.label(dt>radius,structure=ndi.generate_binary_structure(3,1))
        sizes=count_labels_chunked(cc,n); sizes[0]=0
        objects=ndi.find_objects(cc)
        cores=[]
        for j in np.flatnonzero(sizes*vv>=200):
            box=objects[j-1]
            m=cc[box]==j
            pos=np.array(ndi.center_of_mass(m))+[s.start+t.start for s,t in zip(loc,box)]
            world=(affine@np.r_[pos,1])[:3]
            counts=np.bincount(local[box][m],minlength=25)
            cores.append((world,j,box,m,counts))
        cores.sort(key=lambda c:c[0][2])
        if len(cores)!=17:
            continue
        gaps=np.diff([c[0][2] for c in cores])
        if not np.all((gaps>7)&(gaps<60)):
            continue
        if int(np.argmax(cores[0][4]))!=1 or int(np.argmax(cores[-1][4]))!=17:
            continue
        if any(c[4][max(1,k-1):min(17,k+1)+1].sum()/c[4].sum()<.90
               for k,c in enumerate(cores,1)):
            continue
        selected=(radius,cores)
        break
    if selected is None:
        return raw, {"status":"skipped_uncertain_core_chain"}, []
    radius,cores=selected
    markers=np.zeros(local.shape,dtype=np.int32)
    info=[]
    affected=set()
    for k,(world,j,box,m,cnt) in enumerate(cores,1):
        markers[box][m]=k
        fraction=float(cnt[k]/cnt.sum())
        dom=int(cnt.argmax())
        info.append({"expected":NAMES[k],"dominant_raw":NAMES[dom],"expected_fraction":round(fraction,3),
                     "center_superior_mm":round(float(world[2]),2)})
        if fraction<.88:
            affected.add(k)
    if not affected:
        return raw, {"status":"chain_consistent_no_watershed","radius_mm":radius,"cores":info}, []
    # Separate adjacent vertebrae using the core markers.
    basins=watershed(-dt,markers,mask=mask,connectivity=1)
    target_set=set(affected)
    for k in affected:
        target_set.update(j for j in (k-1,k+1) if 1<=j<=17)
    keep=(basins>0)&(np.abs(local.astype(np.int16)-basins)==1)&(
        np.isin(basins,list(target_set))|np.isin(local,list(affected)))
    result=raw.copy()
    result[loc][keep]=basins[keep].astype(np.uint8)
    changes=[]
    pair=local[keep].astype(np.int32)*25+basins[keep]
    for i,n in enumerate(np.bincount(pair,minlength=625)):
        if n:
            fr,to=divmod(i,25)
            changes.append({"from":NAMES[fr],"to":NAMES[to],"voxels":int(n),
                            "mm3":round(float(n*vv),2),"reason":"ordered_body_core_watershed"})
    return result, {"status":"repaired","radius_mm":radius,"cores":info,
                    "affected_levels":[NAMES[k] for k in sorted(affected)]}, changes

def refine(raw, ct, affine, *, min_fragment_mm3=25., search_mm=12.,
           close_radius_mm=2., hole_mm3=120.):
    """Remove or relabel fragments and repair small gaps."""
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    voxel_mm3 = float(abs(np.linalg.det(affine[:3, :3])))
    anchors, fragments, centers, volumes = component_anchors(raw, affine, spacing)
    original_components = len(centers) + len(fragments)
    original_raw = raw
    raw, chain, audit = repair_numbering(raw,centers,affine,spacing)
    if raw is not original_raw:
        del anchors,fragments
        anchors, fragments, centers, volumes = component_anchors(raw, affine, spacing)
    out = raw.copy()
    pad = np.ceil(search_mm / spacing).astype(int)
    # Distances are measured in millimeters.
    diag = float(np.linalg.norm(spacing))
    # Check vertebral order from L5 to C1.
    ordered = sorted(centers)
    inversions = [[i,j] for i,j in zip(ordered,ordered[1:]) if centers[j][2] <= centers[i][2]]

    for k, box, frag in fragments:
        volume = float(frag.sum() * voxel_mm3)
        hu = ct[box][frag]
        loc = expand_box(box, raw.shape, pad)
        local_anchors = anchors[loc]
        inside = inner_box(loc, box)
        metrics = {}
        for j in np.unique(local_anchors):
            j = int(j)
            if j == 0:
                continue
            d = ndi.distance_transform_edt(local_anchors != j, sampling=spacing)[inside][frag]
            metrics[j] = (float(d.min()), float(np.median(d)), float(np.quantile(d, .80)), float(np.mean(d <= diag+1e-6)))
        own = metrics.get(k, (float("inf"),float("inf"),float("inf"),0.))
        other = [(j, m) for j, m in metrics.items() if abs(j-k) == 1]
        best, bm = min(other, key=lambda x:x[1][1], default=(0, (float("inf"),float("inf"),float("inf"),0.)))
        median_hu = float(np.median(hu))
        # Reassign a fragment if it clearly belongs to a neighboring level.
        if (best and bm[0] <= diag + 1e-6 and ((bm[1] <= max(3., diag+1.) and bm[2] <= max(4.5, diag+2.))
                     or (volume>=150 and bm[3]>=.02 and bm[3]*frag.sum()>=8 and bm[1]<=12.))
                and bm[1] + 1.0 < own[1] and median_hu >= 100
                and [min(k,best),max(k,best)] not in inversions):
            new, reason = best, "adjacent_level_reassignment"
        # Keep nearby fragments supported by the CT.
        elif (volume >= min_fragment_mm3 and own[0] <= max(3.5,diag+1.)
              and own[1] <= 6. and median_hu >= 100
              and (not best or own[1] <= bm[1]+1.)):
            new, reason = k, "retain_near_same_level"
        elif (volume >= 150. and median_hu >= 100 and metrics
              and min((m[0] for j,m in metrics.items() if abs(j-k)<=1),default=float("inf")) <= 5.):
            # Keep large ambiguous bone fragments.
            new, reason = k, "retain_ambiguous_bone_fragment"
        else:
            new, reason = 0, "remove_disconnected_island"
        out[box][frag] = new
        if new != k:
            audit.append({"from":NAMES[k],"to":NAMES[new],"voxels":int(frag.sum()),
                          "mm3":round(volume,2),"median_hu":round(median_hu,2),"reason":reason,
                          "own_median_distance_mm":None if not np.isfinite(own[1]) else round(own[1],2),
                          "adjacent_median_distance_mm":None if not np.isfinite(bm[1]) else round(bm[1],2)})

    initial_components = len(centers) + len(fragments)
    del anchors,fragments
    # Fill small holes and repair local boundaries.
    foot = ellipsoid(close_radius_mm, spacing)
    # Avoid merging adjacent vertebrae.
    guard = ellipsoid(1.25, spacing)
    boxes = ndi.find_objects(out,max_label=24)
    for k, box in enumerate(boxes, start=1):
        if box is None:
            continue
        loc = expand_box(box, out.shape, np.ceil((close_radius_mm+2)/spacing))
        local = out[loc]
        m = local == k
        original_bg = original_raw[loc] == 0
        c = ct[loc]
        # Find small enclosed holes.
        holes = ndi.binary_fill_holes(m) & ~m
        hc, n = ndi.label(holes,structure=CONNECT)
        hs = count_labels_chunked(hc, n) * voxel_mm3
        hs[0] = np.inf
        small_holes = hs[hc] <= hole_mm3
        close = ndi.binary_closing(m,structure=foot) & ~m
        bone_threshold = max(120., float(np.quantile(c[m], .10))-50.)
        other = (local != 0) & (local != k)
        near_other = ndi.binary_dilation(other,structure=guard)
        support = ndi.convolve(m.astype(np.uint8), CONNECT.astype(np.uint8), mode="constant")
        candidate = ((small_holes & (c>=-100)) | (close & (c>=bone_threshold) & (support>=12)))
        candidate &= (local == 0) & original_bg & ~near_other
        candidate &= ndi.binary_dilation(m,structure=CONNECT)
        if candidate.any():
            nvox = int(candidate.sum())
            local[candidate] = k
            audit.append({"from":"background","to":NAMES[k],"voxels":nvox,
                          "mm3":round(nvox*voxel_mm3,2),"reason":"bounded_CT_supported_repair"})
    return out, {"fragment_events":audit,"anchor_order_inversions":inversions,"numbering_chain":chain,
                 "original_components":original_components,"components_after_numbering":initial_components}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ct-root", required=True, type=Path)
    parser.add_argument("--pred-root", required=True, type=Path)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    if args.out_root.resolve() in (args.pred_root.resolve(),args.ct_root.resolve()):
        parser.error("Use a separate output directory; original predictions must remain intact.")
    cases=args.cases or sorted(p.name for p in args.pred_root.iterdir() if (p/"combined_labels.nii.gz").is_file())
    if not cases:
        parser.error("No input cases found")
    for name in cases:
        ct, ref, affine = load_volume(args.ct_root/name/"ct.nii.gz")
        raw, _, raw_aff = load_volume(args.pred_root/name/"combined_labels.nii.gz")
        if ct.shape != raw.shape or not np.allclose(affine,raw_aff,atol=1e-4):
            raise ValueError(f"{name}: CT and prediction grids differ")
        if not np.issubdtype(raw.dtype,np.integer) or raw.min()<0 or raw.max()>24:
            raise ValueError(f"{name}: expected integer labels 0..24 only")
        raw = raw.astype(np.uint8,copy=False)
        result, record = refine(raw,ct,affine)
        dst=args.out_root/name
        save_volume(dst/"combined_labels.nii.gz",result,ref,affine)
        for k in range(1,25):
            save_volume(dst/"segmentations"/f"{NAMES[k]}.nii.gz",result==k,ref,affine)
        record["case"] = name
        record["changed_voxels"] = int(np.count_nonzero(raw!=result))
        record["removed_voxels"] = int(np.count_nonzero((raw>0)&(result==0)))
        record["added_voxels"] = int(np.count_nonzero((raw==0)&(result>0)))
        record["relabelled_voxels"] = int(np.count_nonzero((raw>0)&(result>0)&(raw!=result)))
        if args.audit_dir:
            args.audit_dir.mkdir(parents=True,exist_ok=True)
            (args.audit_dir/f"{name}.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
        print(name,{k:v for k,v in record.items() if k!="fragment_events"},flush=True)

if __name__ == "__main__":
    main()
