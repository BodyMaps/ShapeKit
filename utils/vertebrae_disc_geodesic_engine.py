"""CT-guided vertebra label refinement; native-grid, CPU-only.

This file implements an independent pipeline from basic NumPy/SciPy operators.
Conceptual background: Liu et al., ShapeKit (2025), general component and
anatomical-adjacency reasoning. The processing dependencies are NumPy, SciPy
and nibabel.

Pipeline components:
1. Contiguous conflicted-span detection + exact Dynamic Programming (DP)
   1-to-1 CT intervertebral disc-sequence alignment between clean bounding
   anchors, resolving local off-by-one level shifts and merged double bodies
   without hardcoding case IDs or coordinates.
2. Full-stack oblique-disc vertebral body labeling across the aligned span,
   eliminating thin boundary strips caused by per-plane z-window truncation.
3. Directed CT-weighted 3D geodesic propagation from refined vertebral body
   cores into posterior arches/laminae/spinous processes (using unblurred CT
   to preserve facet-joint clefts and an anatomical inferior-slope prior in
   the posterior arch), replacing flat anterior disc-plane slicing of sloping
   thoracic spinous processes.
4. Midline posterior spinous-process consistency for isolated spinous fins,
   and axial-distance ectopic fragment reassignment in component cleanup.
"""

from __future__ import annotations

import time

import numpy as np
from scipy import ndimage, signal, sparse
from scipy.sparse.csgraph import dijkstra

NAMES = (
    ["L5", "L4", "L3", "L2", "L1"] + [f"T{i}" for i in range(12, 0, -1)] + [f"C{i}" for i in range(7, 0, -1)]
)

PARAMETERS = {
    "body_radius_mm": 9.0,
    "body_x_extent_mm": 30.0,
    "body_posterior_extent_mm": 20.0,
    "body_anterior_extent_mm": 35.0,
    "disc_max_mean_hu": 180.0,
    "disc_min_prominence_hu": 25.0,
    "boundary_margin_mm": 2.0,
    "core_conflict_fraction": 0.05,
    "core_conflict_mm3": 200.0,
    "max_pair_volume_loss_fraction": 0.40,
    "remote_component_mm3": 300.0,
    "remote_distance_mm": 90.0,
    "low_hu_speck_mm3": 15.0,
    "low_hu_speck_threshold": 80.0,
    "bridge_gap_mm": 3.0,
    "bridge_min_component_mm3": 100.0,
    "bridge_bone_hu": 150.0,
    "bridge_max_added_fraction": 0.01,
    "arch_radius_mm": 55.0,
    "max_component_loss_fraction": 0.50,
    "arch_seam_area_mm2": 500.0,
    # DP 1-to-1 disc alignment + directed CT-weighted 3D geodesic parameters
    "span_seam_strong_mm2": 150.0,
    "span_seam_moderate_mm2": 80.0,
    "dp_disc_max_hu": 190.0,
    "dp_min_gap_mm": 14.0,
    "dp_max_gap_mm": 46.0,
    "geodesic_seed_posterior_mm": 14.0,
    "geodesic_seed_x_mm": 20.0,
    "geodesic_cleft_hu": 220.0,
    "geodesic_cleft_penalty": 25.0,
    "geodesic_posterior_y_mm": 15.0,
    "geodesic_posterior_up_factor": 4.5,
    "spinous_posterior_y_mm": 38.0,
    "spinous_midline_x_mm": 10.0,
    "spinous_majority_fraction": 0.55,
    "ectopic_axial_distance_mm": 80.0,
    "ectopic_target_max_distance_mm": 60.0,
    "ectopic_max_volume_mm3": 500.0,
}
CONNECT26 = np.ones((3, 3, 3), dtype=bool)


def body_geometry(raw, ct, spacing):
    """Axial maximum-thickness centers, then a CT-only central intensity profile."""
    nz = raw.shape[2]
    centers = np.full((nz, 2), np.nan)
    radius = np.zeros(nz)
    prior_points = []
    objects = ndimage.find_objects(raw, max_label=24)
    for k in range(1, 18):
        bb = objects[k - 1]
        if bb is None:
            continue
        xyz = np.column_stack(np.nonzero(raw[bb] == k)) + np.array([b.start for b in bb])
        ylo, yhi = np.quantile(xyz[:, 1], [0.55, 0.85])
        body = xyz[(xyz[:, 1] >= ylo) & (xyz[:, 1] <= yhi)]
        prior_points.append(
            [float(np.median(body[:, 2])), float(np.median(body[:, 0])), float(np.quantile(xyz[:, 1], 0.65))]
        )
    prior_points = np.array(sorted(prior_points))
    prior = np.column_stack(
        [np.interp(np.arange(nz), prior_points[:, 0], prior_points[:, j]) for j in [1, 2]]
    )
    xx, yy = np.indices(raw.shape[:2])
    for z in range(nz):
        mask = (raw[:, :, z] > 0) & (raw[:, :, z] <= 17)
        if not mask.any():
            continue
        d = ndimage.distance_transform_edt(mask, sampling=spacing[:2])
        near = (((xx - prior[z, 0]) * spacing[0]) ** 2 + ((yy - prior[z, 1]) * spacing[1]) ** 2 <= 22**2) & (
            (yy - prior[z, 1]) * spacing[1] >= -12
        )
        d[~near] = 0
        idx = np.unravel_index(np.argmax(d), d.shape)
        radius[z] = d[idx]
        if radius[z] >= 7:
            centers[z] = idx
    valid = np.isfinite(centers[:, 0])
    zz = np.arange(nz)
    if valid.sum() < 10:
        return None
    for axis in range(2):
        centers[:, axis] = np.interp(zz, zz[valid], centers[valid, axis])
        centers[:, axis] = ndimage.median_filter(
            centers[:, axis], size=max(3, int(9 / spacing[2]) // 2 * 2 + 1)
        )
        centers[:, axis] = ndimage.gaussian_filter1d(centers[:, axis], 6 / spacing[2])
    hu = np.zeros(nz)
    votes = np.zeros((25, nz), dtype=np.float64)
    for z in range(nz):
        x, y = centers[z]
        rx = int(np.ceil(9 / spacing[0]))
        ry = int(np.ceil(9 / spacing[1]))
        x0 = max(0, int(x) - rx)
        x1 = min(raw.shape[0], int(x) + rx + 2)
        y0 = max(0, int(y) - ry)
        y1 = min(raw.shape[1], int(y) + ry + 2)
        xx = (np.arange(x0, x1) - x) * spacing[0]
        yy = (np.arange(y0, y1) - y) * spacing[1]
        rr = xx[:, None] ** 2 + yy[None, :] ** 2
        central = rr <= 7**2
        body = rr <= 9**2
        hu[z] = np.mean(np.clip(ct[x0:x1, y0:y1, z][central], -100, 600))
        votes[:, z] = np.bincount(raw[x0:x1, y0:y1, z][body], minlength=25)
    hu = ndimage.gaussian_filter1d(hu, max(0.4, 0.8 / spacing[2]))
    label_centers = {}
    for k in range(1, 18):
        v = ndimage.gaussian_filter1d(votes[k], max(0.5, 1.5 / spacing[2]))
        if v.max() < 3:
            continue
        support = v >= 0.25 * v.max()
        idx = zz[support]
        label_centers[k] = float(np.average(idx, weights=v[support]))
    candidates, props = signal.find_peaks(-hu, distance=max(1, int(10 / spacing[2])), prominence=12)
    return {
        "centers": centers,
        "radius": radius,
        "hu": hu,
        "votes": votes,
        "label_centers": label_centers,
        "disc_candidates": candidates,
        "disc_prominences": props["prominences"],
    }


def component_parts(labels, k, connectivity=26):
    """Label only a tight per-class bounding box, avoiding full-volume int arrays."""
    objects = ndimage.find_objects(labels, max_label=24)
    box = objects[k - 1]
    if box is None:
        return None, None, [], None
    local = labels[box] == k
    cc, _ = ndimage.label(local, structure=CONNECT26 if connectivity == 26 else None)
    sizes = np.bincount(cc.ravel())
    sizes[0] = 0
    parts = ndimage.find_objects(cc)
    order = np.argsort(sizes)[::-1]
    order = order[sizes[order] > 0]
    return box, cc, [(int(i), int(sizes[i]), parts[int(i) - 1]) for i in order], sizes


def label_statistics(labels, spacing):
    objects = ndimage.find_objects(labels, max_label=24)
    out = []
    vv = float(np.prod(spacing))
    for k, box in enumerate(objects, 1):
        if box is None:
            out.append(
                {
                    "label": k,
                    "name": NAMES[k - 1],
                    "volume_cm3": 0,
                    "components_6": 0,
                    "components_26": 0,
                    "largest_fraction_26": 0,
                }
            )
            continue
        mask = labels[box] == k
        cc, n = ndimage.label(mask, structure=CONNECT26)
        counts = np.bincount(cc.ravel())[1:]
        _, n6 = ndimage.label(mask)
        out.append(
            {
                "label": k,
                "name": NAMES[k - 1],
                "volume_cm3": float(mask.sum() * vv / 1000),
                "components_6": int(n6),
                "components_26": int(n),
                "largest_fraction_26": float(counts.max() / counts.sum()) if n else 0,
            }
        )
    return out


def anchors_from_components(raw, geometry, spacing):
    """Largest component touching the central body tube; retain a thin L1."""
    anchors = {}
    centers = geometry["centers"]
    vv = float(np.prod(spacing))
    objects = ndimage.find_objects(raw, max_label=24)
    for k in range(1, 18):
        box = objects[k - 1]
        if box is None:
            continue
        mask = raw[box] == k
        cc, n = ndimage.label(mask, structure=CONNECT26)
        sizes = np.bincount(cc.ravel())
        sizes[0] = 0
        ox, oy, oz = [b.start for b in box]
        xx = (np.arange(mask.shape[0]) + ox)[:, None]
        yy = (np.arange(mask.shape[1]) + oy)[None, :]
        touches = np.zeros(n + 1, dtype=np.int64)
        for z in range(mask.shape[2]):
            c = centers[z + oz]
            tube = ((xx - c[0]) * spacing[0]) ** 2 + ((yy - c[1]) * spacing[1]) ** 2 <= PARAMETERS[
                "body_radius_mm"
            ] ** 2
            touches += np.bincount(cc[:, :, z][tube], minlength=n + 1)
        possible = np.flatnonzero((touches * vv >= 30) & (sizes > 0))
        possible = possible[possible > 0]
        if not len(possible):
            continue
        chosen = int(possible[np.argmax(sizes[possible])])
        bb = ndimage.find_objects(cc)[chosen - 1]
        m = cc[bb] == chosen
        center = (
            np.asarray(ndimage.center_of_mass(m)) + np.array([b.start for b in bb]) + np.array([ox, oy, oz])
        )
        anchors[k] = {
            "z": float(center[2]),
            "volume_mm3": float(sizes[chosen] * vv),
            "core_mm3": float(touches[chosen] * vv),
        }
    return anchors


def fit_oblique_plane(ct, spacing, centers, z, k_lo, k_hi, gap_mm, hu_val, prom_val):
    dz = spacing[2]
    cx, cy = centers[z]
    delta = max(1, int(6 / dz))
    za = max(0, z - delta)
    zb = min(ct.shape[2] - 1, z + delta)
    tangent = (centers[zb] - centers[za]) * spacing[:2] / max(dz, (zb - za) * dz)
    tangent = np.clip(tangent, -0.6, 0.6)
    extent = 12
    grid = np.arange(-extent, extent + 0.01, 2.0)
    gx, gy = np.meshgrid(grid, grid, indexing="ij")
    inside = gx**2 + gy**2 <= extent**2
    gx, gy = gx[inside], gy[inside]
    best = None
    for tx in tangent[0] + np.array([-0.15, 0.0, 0.15]):
        for ty in tangent[1] + np.array([-0.15, 0.0, 0.15]):
            for shift in [-1.0, 0.0, 1.0]:
                zz = z + (shift - tx * gx - ty * gy) / dz
                sample = ndimage.map_coordinates(
                    ct, np.array([cx + gx / spacing[0], cy + gy / spacing[1], zz]), order=1, mode="nearest"
                )
                cost = float(
                    np.mean(np.clip(sample, -100, 600))
                    + 20 * ((tx - tangent[0]) ** 2 + (ty - tangent[1]) ** 2)
                    + 3 * shift**2
                )
                if best is None or cost < best[0]:
                    best = (cost, float(tx), float(ty), float(shift))
    return {
        "lower_label": k_lo,
        "upper_label": k_hi,
        "center": [float(cx), float(cy), float(z + best[3] / dz)],
        "normal": [best[1], best[2], 1.0],
        "central_HU": float(hu_val),
        "prominence_HU": float(prom_val),
        "fitted_cost": best[0],
        "anchor_gap_mm": float(gap_mm),
    }


def select_disc_planes(raw, ct, spacing, g, anchors):
    """Select locally supported interlevel valleys, not a forced vertebra size."""
    planes = []
    skipped = []
    dz = spacing[2]
    centers = g["centers"]
    hu = g["hu"]
    for k in range(1, 17):
        if k not in anchors or k + 1 not in anchors:
            skipped.append({"pair": [k, k + 1], "reason": "no body-supported anchor"})
            continue
        a = anchors[k]["z"]
        b = anchors[k + 1]["z"]
        gap = (b - a) * dz
        if gap < 8 or gap > 65:
            skipped.append(
                {"pair": [k, k + 1], "reason": "ambiguous anchor order/spacing", "gap_mm": float(gap)}
            )
            continue
        middle = (a + b) / 2
        window = max(4, 0.35 * gap) / dz
        options = []
        for z, prom in zip(g["disc_candidates"], g["disc_prominences"]):
            if abs(z - middle) > window or not a < z < b:
                continue
            if hu[z] > PARAMETERS["disc_max_mean_hu"] or prom < PARAMETERS["disc_min_prominence_hu"]:
                continue
            cost = float(hu[z] - 0.15 * prom + 0.12 * ((z - middle) * dz) ** 2)
            options.append((cost, int(z), float(prom)))
        if not options:
            skipped.append(
                {"pair": [k, k + 1], "reason": "no confident CT valley", "anchor_gap_mm": float(gap)}
            )
            continue
        _, z, prom = min(options)
        planes.append(fit_oblique_plane(ct, spacing, centers, z, k, k + 1, gap, hu[z], prom))
    return planes, skipped


def interface_bone_evidence(raw, ct, spacing, geometry):
    """Raw label seams inside thick CT-supported bone, independent of any plane."""
    centers = geometry["centers"]
    nz = raw.shape[2]
    arch_r = PARAMETERS["arch_radius_mm"]
    low = np.maximum(0, np.floor(centers.min(axis=0) - (arch_r + 2) / spacing[:2]).astype(int))
    high = np.minimum(
        raw.shape[:2], np.ceil(centers.max(axis=0) + (arch_r + 2) / spacing[:2]).astype(int) + 1
    )
    b = (slice(low[0], high[0]), slice(low[1], high[1]), slice(None))
    labels = raw[b]
    image = ndimage.gaussian_filter(ct[b], sigma=np.minimum(2, 1 / spacing))
    xx, yy = np.indices(labels.shape[:2])
    xx = xx + low[0]
    yy = yy + low[1]
    areas_core = np.zeros(18)
    areas_arch = np.zeros(18)
    previous = None
    for z in range(nz):
        lab = labels[:, :, z]
        bone = image[:, :, z] > 180
        thickness = ndimage.distance_transform_edt(lab > 0, sampling=spacing[:2]) > 3
        dd2 = ((xx - centers[z, 0]) * spacing[0]) ** 2 + ((yy - centers[z, 1]) * spacing[1]) ** 2
        valid_arch = bone & thickness & (dd2 <= arch_r**2)
        valid_core = valid_arch & (dd2 <= PARAMETERS["body_radius_mm"] ** 2)
        for valid, areas in [(valid_core, areas_core), (valid_arch, areas_arch)]:
            for axis in [0, 1]:
                a = [slice(None), slice(None)]
                c = a.copy()
                a[axis] = slice(None, -1)
                c[axis] = slice(1, None)
                a = tuple(a)
                c = tuple(c)
                left = lab[a]
                right = lab[c]
                take = (
                    valid[a]
                    & valid[c]
                    & (left > 0)
                    & (right > 0)
                    & (left <= 17)
                    & (right <= 17)
                    & (np.abs(left.astype(int) - right.astype(int)) == 1)
                )
                pair = np.minimum(left[take], right[take])
                areas += np.bincount(pair, minlength=18)[:18] * spacing[2] * spacing[1 - axis]
            if previous is not None:
                old, old_valid = previous
                take = (
                    valid
                    & old_valid
                    & (lab > 0)
                    & (old > 0)
                    & (lab <= 17)
                    & (old <= 17)
                    & (np.abs(lab.astype(int) - old.astype(int)) == 1)
                )
                pair = np.minimum(lab[take], old[take])
                areas += np.bincount(pair, minlength=18)[:18] * spacing[0] * spacing[1]
        previous = (lab, valid_arch)
    return areas_core, areas_arch


def find_conflicted_spans(anchors, statistics, seam_areas_core):
    """Group contiguous thoracolumbar body-conflicted boundaries bounded by clean anchors."""
    flagged = []
    for k in range(1, 17):
        if k not in anchors or (k + 1) not in anchors:
            continue
        strong = seam_areas_core[k] >= PARAMETERS["span_seam_strong_mm2"]
        moderate_frag = (seam_areas_core[k] >= PARAMETERS["span_seam_moderate_mm2"]) and (
            min(statistics[k - 1]["largest_fraction_26"], statistics[k]["largest_fraction_26"]) < 0.95
        )
        if strong or moderate_frag:
            flagged.append(k)
    if not flagged:
        return []
    spans = []
    start = flagged[0]
    end = flagged[0]
    for k in flagged[1:]:
        if k <= end + 2:
            end = k
        else:
            spans.append((start, end))
            start = end = k
    spans.append((start, end))
    result = []
    for s, e in spans:
        # Need at least 2 conflicted levels to trigger global 1-to-1 DP alignment
        if (e - s) < 2:
            continue
        k_lo = max(1, s - 1)
        k_hi = min(17, e + 1)
        if k_hi - k_lo >= 3 and all(k in anchors for k in range(k_lo, k_hi + 1)):
            result.append((k_lo, k_hi))
    return result


def dp_align_disc_planes(ct, spacing, g, anchors, k_lo, k_hi):
    """Exact DP selecting N = k_hi - k_lo CT intervertebral discs between clean anchors."""
    dz = spacing[2]
    z_lo = anchors[k_lo]["z"]
    z_hi = anchors[k_hi]["z"]
    N = k_hi - k_lo
    cands = [
        (int(z), float(g["hu"][z]), float(prom))
        for z, prom in zip(g["disc_candidates"], g["disc_prominences"])
        if z_lo + 6.0 / dz <= z <= z_hi - 6.0 / dz
        and g["hu"][z] <= PARAMETERS["dp_disc_max_hu"]
        and prom >= PARAMETERS["disc_min_prominence_hu"]
    ]
    if len(cands) < N:
        return None
    M = len(cands)
    avg_gap = (z_hi - z_lo) * dz / N
    INF = 1e18
    dp1 = np.full(M, INF)
    for j, (z, hu, prom) in enumerate(cands):
        d0 = (z - z_lo) * dz
        if 8.0 <= d0 <= 32.0:
            dp1[j] = (hu - 0.20 * prom) + 0.5 * (d0 - 0.5 * avg_gap) ** 2
    dp = np.full((N, M, M), INF)
    parent = np.full((N, M, M), -1, dtype=int)
    min_gap = PARAMETERS["dp_min_gap_mm"]
    max_gap = PARAMETERS["dp_max_gap_mm"]
    for i in range(1, N):
        for j in range(i, M):
            zj, huj, promj = cands[j]
            unary = huj - 0.20 * promj
            for p in range(i - 1, j):
                gap_pj = (zj - cands[p][0]) * dz
                if not (min_gap <= gap_pj <= max_gap):
                    continue
                if i == 1:
                    if dp1[p] < INF and dp1[p] + unary < dp[1, j, p]:
                        dp[1, j, p] = dp1[p] + unary
                        parent[1, j, p] = -1
                else:
                    for q in range(i - 2, p):
                        if dp[i - 1, p, q] >= INF:
                            continue
                        diff = gap_pj - (cands[p][0] - cands[q][0]) * dz
                        cost = dp[i - 1, p, q] + unary + 2.0 * (diff**2) + 1.5 * max(0.0, diff - 3.0) ** 2
                        if cost < dp[i, j, p]:
                            dp[i, j, p] = cost
                            parent[i, j, p] = q
    best_cost = INF
    best_jp = None
    for j in range(N - 1, M):
        d_end = (z_hi - cands[j][0]) * dz
        if not (6.0 <= d_end <= 32.0):
            continue
        for p in range(N - 2, j):
            if dp[N - 1, j, p] >= INF:
                continue
            tot = dp[N - 1, j, p] + 0.5 * (d_end - 0.5 * ((cands[j][0] - cands[p][0]) * dz)) ** 2
            if tot < best_cost:
                best_cost = tot
                best_jp = (j, p)
    if best_jp is None:
        return None
    seq = [0] * N
    j, p = best_jp
    seq[N - 1] = j
    seq[N - 2] = p
    for i in range(N - 1, 1, -1):
        q = parent[i, j, p]
        seq[i - 2] = q
        j, p = p, q
    planes = []
    for i, idx in enumerate(seq):
        z, hu, prom = cands[idx]
        gap = (cands[idx][0] - cands[seq[i - 1]][0]) * dz if i > 0 else (z - z_lo) * 2.0 * dz
        planes.append(fit_oblique_plane(ct, spacing, g["centers"], z, k_lo + i, k_lo + i + 1, gap, hu, prom))
    return planes


def refine_span_geodesic(raw, ct, spacing, g, planes, k_lo, k_hi):
    """Full-stack oblique-disc body labeling + directed CT-weighted 3D geodesic arch propagation."""
    t0 = time.monotonic()
    out = raw.copy()
    centers = g["centers"]
    span_labels = np.arange(k_lo, k_hi + 1, dtype=np.uint8)
    mask_S = np.isin(raw, span_labels)
    if not mask_S.any():
        return out, {"accepted": False, "reason": "empty span"}
    coords_nz = np.nonzero(mask_S)
    x0, x1 = int(coords_nz[0].min()), int(coords_nz[0].max()) + 1
    y0, y1 = int(coords_nz[1].min()), int(coords_nz[1].max()) + 1
    z0, z1 = int(coords_nz[2].min()), int(coords_nz[2].max()) + 1
    box = (slice(x0, x1), slice(y0, y1), slice(z0, z1))
    loc_raw = raw[box]
    loc_ct = ct[box]
    loc_S = np.isin(loc_raw, span_labels)

    cs = centers[z0:z1]
    dx = (np.arange(x0, x1)[:, None, None] - cs[:, 0][None, None, :]) * spacing[0]
    dy = (np.arange(y0, y1)[None, :, None] - cs[:, 1][None, None, :]) * spacing[1]
    body_region = (
        (np.abs(dx) <= PARAMETERS["body_x_extent_mm"])
        & (dy >= -PARAMETERS["body_posterior_extent_mm"])
        & (dy <= PARAMETERS["body_anterior_extent_mm"])
    )
    posterior_region = np.broadcast_to(dy < -PARAMETERS["geodesic_posterior_y_mm"], loc_raw.shape)

    xx_grid = np.arange(x0, x1)[:, None, None]
    yy_grid = np.arange(y0, y1)[None, :, None]
    zz_grid = np.arange(z0, z1)[None, None, :]
    above_count = np.zeros(loc_raw.shape, dtype=np.int16)
    min_abs_signed = np.full(loc_raw.shape, 999.0, dtype=np.float32)
    for p in planes:
        cx, cy, cz = p["center"]
        tx, ty, _ = p["normal"]
        norm = np.sqrt(1.0 + tx * tx + ty * ty)
        s = (
            tx * (xx_grid - cx) * spacing[0] + ty * (yy_grid - cy) * spacing[1] + (zz_grid - cz) * spacing[2]
        ) / norm
        above_count += s > 0
        np.minimum(min_abs_signed, np.abs(s), out=min_abs_signed)
    slab_label = (k_lo + above_count).astype(np.uint8)
    body_mask = loc_S & body_region
    seed_mask = (
        body_mask
        & (min_abs_signed >= PARAMETERS["boundary_margin_mm"])
        & (dy >= -PARAMETERS["geodesic_seed_posterior_mm"])
        & (np.abs(dx) <= PARAMETERS["geodesic_seed_x_mm"])
    )
    seed_labels = np.where(seed_mask, slab_label, 0).astype(np.uint8)

    # Guard: every vertebra in the span must have non-empty body seeds
    for k in span_labels:
        if not np.any(seed_labels == k):
            return out, {"accepted": False, "reason": f"empty body seed for {NAMES[int(k) - 1]}"}

    node_id = np.full(loc_raw.shape, -1, dtype=np.int32)
    fg_idx = np.flatnonzero(loc_S)
    V = len(fg_idx)
    node_id.ravel()[fg_idx] = np.arange(V, dtype=np.int32)

    cleft_hu = PARAMETERS["geodesic_cleft_hu"]
    cleft_pen = PARAMETERS["geodesic_cleft_penalty"]
    up_factor = PARAMETERS["geodesic_posterior_up_factor"]

    rows, cols, weights = [], [], []
    for axis in range(3):
        sl_a = [slice(None)] * 3
        sl_b = [slice(None)] * 3
        sl_a[axis] = slice(None, -1)
        sl_b[axis] = slice(1, None)
        sl_a, sl_b = tuple(sl_a), tuple(sl_b)
        u = node_id[sl_a]
        v = node_id[sl_b]
        valid = (u >= 0) & (v >= 0)
        # Prevent body k from leaking vertically across an intervertebral disc into body k+1
        cross_disc_in_body = body_region[sl_a] & body_region[sl_b] & (slab_label[sl_a] != slab_label[sl_b])
        valid &= ~cross_disc_in_body
        u_e = u[valid]
        v_e = v[valid]
        min_hu = np.minimum(loc_ct[sl_a][valid], loc_ct[sl_b][valid])
        pen = 1.0 + cleft_pen * np.clip((cleft_hu - min_hu) / cleft_hu, 0.0, 1.0) ** 2
        base_w = (spacing[axis] * pen).astype(np.float32)
        if axis == 2:
            in_post = posterior_region[sl_a][valid] | posterior_region[sl_b][valid]
            w_up = np.where(in_post, base_w * up_factor, base_w)
            rows.append(u_e)
            cols.append(v_e)
            weights.append(w_up)
            rows.append(v_e)
            cols.append(u_e)
            weights.append(base_w)
        else:
            rows.append(u_e)
            cols.append(v_e)
            weights.append(base_w)
            rows.append(v_e)
            cols.append(u_e)
            weights.append(base_w)

    K = len(span_labels)
    for i, k in enumerate(span_labels):
        s_nodes = node_id[seed_labels == k]
        super_id = V + i
        rows.append(np.full(len(s_nodes), super_id, dtype=np.int32))
        cols.append(s_nodes)
        weights.append(np.full(len(s_nodes), 1e-4, dtype=np.float32))

    G = sparse.csr_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
        shape=(V + K, V + K),
    )
    # Stream source distances. Strict comparison retains the first label on ties.
    del rows, cols, weights
    best_d = np.full(V, np.inf)
    propagated = np.zeros(V, dtype=np.uint8)
    for i, label in enumerate(span_labels):
        distances = dijkstra(G, directed=True, indices=V + i)[:V]
        better = distances < best_d
        propagated[better] = label
        best_d[better] = distances[better]
    reachable = np.isfinite(best_d)

    prop_vol = loc_raw.copy()
    prop_vol.ravel()[fg_idx[reachable]] = propagated[reachable]
    loc_out = loc_raw.copy()
    loc_out[loc_S] = prop_vol[loc_S]
    loc_out[body_mask] = slab_label[body_mask]

    # Midline posterior spinous-process consistency for isolated spinous fins
    spinous_zone = (
        loc_S
        & (dy < -PARAMETERS["spinous_posterior_y_mm"])
        & (np.abs(dx) < PARAMETERS["spinous_midline_x_mm"])
    )
    sp_cc, sp_n = ndimage.label(spinous_zone, structure=CONNECT26)
    sp_objs = ndimage.find_objects(sp_cc)
    unified_count = 0
    for cid in range(1, sp_n + 1):
        sbb = sp_objs[cid - 1]
        if sbb is None:
            continue
        m = sp_cc[sbb] == cid
        labs = loc_out[sbb][m]
        bc = np.bincount(labs, minlength=25)
        bc[0] = 0
        top_k = int(np.argmax(bc))
        frac = bc[top_k] / max(1, len(labs))
        if top_k > 0 and PARAMETERS["spinous_majority_fraction"] <= frac < 1.0:
            view = loc_out[sbb]
            view[m] = top_k
            unified_count += 1

    out[box] = loc_out
    vv = float(np.prod(spacing))
    changed_cm3 = float(np.count_nonzero(loc_out != loc_raw) * vv / 1000.0)
    return out, {
        "accepted": True,
        "span": [NAMES[k_lo - 1], NAMES[k_hi - 1]],
        "span_labels": [int(k_lo), int(k_hi)],
        "num_discs": len(planes),
        "planes": planes,
        "foreground_voxels": V,
        "unreachable_voxels": int((~reachable).sum()),
        "spinous_components_unified": unified_count,
        "changed_cm3": changed_cm3,
        "elapsed_seconds": time.monotonic() - t0,
    }


def apply_disc_planes(raw, ct, spacing, geometry, planes, statistics=None, anchors=None):
    """Apply DP + CT-geodesic refinement to contiguous conflicted spans, and
    pairwise plane refinement to any isolated conflicted boundaries outside them."""
    out = raw.copy()
    records = []
    centers = geometry["centers"]
    vv = float(np.prod(spacing))
    statistics = statistics if statistics is not None else label_statistics(raw, spacing)
    seam_pair = geometry.get("interface_areas")
    if seam_pair is None:
        seam_pair = interface_bone_evidence(raw, ct, spacing, geometry)
    seam_areas_core, seam_areas_arch = seam_pair

    # Stage 1: Check for contiguous multi-level conflicted body spans -> DP + CT-geodesic
    covered_pairs = set()
    if anchors is not None and "disc_candidates" in geometry and "hu" in geometry:
        spans = find_conflicted_spans(anchors, statistics, seam_areas_core)
        for k_lo, k_hi in spans:
            dp_planes = dp_align_disc_planes(ct, spacing, geometry, anchors, k_lo, k_hi)
            if dp_planes is None:
                records.append(
                    {
                        "stage": "dp_geodesic_span",
                        "span": [k_lo, k_hi],
                        "accepted": False,
                        "reason": "no valid 1-to-1 CT disc sequence",
                    }
                )
                continue
            cand_out, info = refine_span_geodesic(out, ct, spacing, geometry, dp_planes, k_lo, k_hi)
            info["stage"] = "dp_geodesic_span"
            records.append(info)
            if info.get("accepted"):
                out = cand_out
                for pair_k in range(k_lo, k_hi):
                    covered_pairs.add(pair_k)

    # Stage 2: Pairwise disc refinement for boundaries not handled by a DP span
    proposals = np.zeros_like(raw)
    conflicts = np.zeros_like(raw, dtype=bool)
    posterior_proposals = np.zeros_like(raw, dtype=bool)
    for p in planes:
        k = p["lower_label"]
        if k in covered_pairs:
            continue
        cx, cy, cz = p["center"]
        tx, ty, _ = p["normal"]
        margin = PARAMETERS["boundary_margin_mm"]
        fragmented = any(statistics[label - 1]["largest_fraction_26"] < 0.95 for label in [k, k + 1])
        has_core_evidence = fragmented or seam_areas_core[k] >= 25
        has_arch_evidence = seam_areas_arch[k] >= PARAMETERS["arch_seam_area_mm2"]
        if not has_core_evidence and not has_arch_evidence:
            records.append(
                dict(
                    p,
                    accepted=False,
                    reason="no independent major-fragment or bone-seam evidence",
                    core_conflict_fraction=0.0,
                    proposed_cm3=0.0,
                    posterior_only=False,
                )
            )
            continue
        volumes = np.array([row["volume_cm3"] for row in statistics])
        unusually_small = False
        for label in [k, k + 1]:
            lo = max(0, label - 3)
            hi = min(len(volumes), label + 2)
            neighbors = np.delete(volumes[lo:hi], label - 1 - lo)
            if len(neighbors) and volumes[label - 1] < 0.60 * np.median(neighbors):
                unusually_small = True
        if unusually_small and p["central_HU"] > 150 and not has_arch_evidence:
            records.append(
                dict(
                    p,
                    accepted=False,
                    reason="small level and weak CT valley: manual review",
                    core_conflict_fraction=0.0,
                    proposed_cm3=0.0,
                    posterior_only=False,
                )
            )
            continue
        # Generous z-window (1.05 * gap + 8 mm) avoids thin boundary strip truncation
        rz = int((1.05 * p["anchor_gap_mm"] + 8.0) / spacing[2])
        z0 = max(0, int(cz) - rz)
        z1 = min(raw.shape[2], int(cz) + rz + 1)
        cs = centers[z0:z1]
        x0 = max(0, int(np.floor(cs[:, 0].min() - 45 / spacing[0])))
        x1 = min(raw.shape[0], int(np.ceil(cs[:, 0].max() + 45 / spacing[0])) + 1)
        y0 = max(0, int(np.floor(cs[:, 1].min() - 55 / spacing[1])))
        y1 = min(raw.shape[1], int(np.ceil(cs[:, 1].max() + 55 / spacing[1])) + 1)
        box = (slice(x0, x1), slice(y0, y1), slice(z0, z1))
        labels = out[box]
        xx = (np.arange(x0, x1)[:, None, None] - cx) * spacing[0]
        yy = (np.arange(y0, y1)[None, :, None] - cy) * spacing[1]
        zz = (np.arange(z0, z1)[None, None, :] - cz) * spacing[2]
        signed = (tx * xx + ty * yy + zz) / np.sqrt(1 + tx * tx + ty * ty)
        dx = (np.arange(x0, x1)[:, None, None] - cs[:, 0][None, None, :]) * spacing[0]
        dy = (np.arange(y0, y1)[None, :, None] - cs[:, 1][None, None, :]) * spacing[1]
        arch = dx * dx + dy * dy <= PARAMETERS["arch_radius_mm"] ** 2
        body = (
            (np.abs(dx) <= PARAMETERS["body_x_extent_mm"])
            & (dy >= -PARAMETERS["body_posterior_extent_mm"])
            & (dy <= PARAMETERS["body_anterior_extent_mm"])
        )
        posterior = arch & (dy < -PARAMETERS["body_posterior_extent_mm"])
        family = (labels == k) | (labels == k + 1)
        wrong = (
            family
            & (body | posterior)
            & (((labels == k) & (signed > margin)) | ((labels == k + 1) & (signed < -margin)))
        )
        core = family & (dx * dx + dy * dy <= PARAMETERS["body_radius_mm"] ** 2) & (np.abs(signed) > 3)
        ncore = int((wrong & core).sum())
        fraction = ncore / max(1, int(core.sum()))
        target = np.where(signed > 0, k + 1, k).astype(np.uint8)
        posterior_only = False
        if ncore * vv < PARAMETERS["core_conflict_mm3"] or fraction < PARAMETERS["core_conflict_fraction"]:
            if has_arch_evidence:
                wrong = wrong & posterior
                posterior_only = True
            else:
                rec = dict(p)
                rec["raw_high_HU_seam_area_core_mm2"] = float(seam_areas_core[k])
                rec["raw_high_HU_seam_area_arch_mm2"] = float(seam_areas_arch[k])
                rec.update(
                    {
                        "core_conflict_mm3": ncore * vv,
                        "core_conflict_fraction": fraction,
                        "proposed_cm3": float(wrong.sum() * vv / 1000),
                        "posterior_only": False,
                    }
                )
                rec["accepted"] = False
                rec["reason"] = "core already consistent"
                records.append(rec)
                continue
        rec = dict(p)
        rec["raw_high_HU_seam_area_core_mm2"] = float(seam_areas_core[k])
        rec["raw_high_HU_seam_area_arch_mm2"] = float(seam_areas_arch[k])
        rec.update(
            {
                "core_conflict_mm3": ncore * vv,
                "core_conflict_fraction": fraction,
                "proposed_cm3": float(wrong.sum() * vv / 1000),
                "posterior_only": posterior_only,
            }
        )
        rec["protected_component_voxels"] = 0
        if posterior_only:
            protected = np.zeros(labels.shape, dtype=bool)
            for label in [k, k + 1]:
                global_box, global_cc, parts, _ = component_parts(out, label)
                if not parts:
                    continue
                starts = [max(a.start, b.start) for a, b in zip(box, global_box)]
                stops = [min(a.stop, b.stop) for a, b in zip(box, global_box)]
                if any(a >= b for a, b in zip(starts, stops)):
                    continue
                source = tuple(slice(a - b.start, c - b.start) for a, c, b in zip(starts, stops, global_box))
                dest = tuple(slice(a - b.start, c - b.start) for a, c, b in zip(starts, stops, box))
                protected[dest] |= global_cc[source] == parts[0][0]
            rec["protected_component_voxels"] = int((wrong & protected).sum())
            wrong &= ~protected
        safe = True
        for label in [k, k + 1]:
            lost = int((wrong & (labels == label)).sum())
            gained = int((wrong & (target == label)).sum())
            total = int(np.count_nonzero(out == label))
            if (lost - gained) > PARAMETERS["max_pair_volume_loss_fraction"] * total:
                safe = False
        if not safe:
            rec["accepted"] = False
            rec["reason"] = "large net label-volume loss"
            records.append(rec)
            continue
        current = proposals[box]
        collision = wrong & (current > 0) & (current != target)
        conflicts[box] |= collision
        current[wrong] = target[wrong]
        proposals[box] = current
        posterior_proposals[box] |= wrong & posterior
        rec["accepted"] = True
        records.append(rec)

    apply = (proposals > 0) & ~conflicts
    globally_protected = 0
    if apply.any():
        for label in range(1, 25):
            bb, cc, parts, _ = component_parts(out, label)
            if bb is None:
                continue
            active = apply[bb] & posterior_proposals[bb] & (proposals[bb] != label)
            if not active.any():
                continue
            protected = np.zeros(cc.shape, dtype=bool)
            for cid, size, component_box in parts:
                component = cc[component_box] == cid
                lost = int((active[component_box] & component).sum())
                if lost > PARAMETERS["max_component_loss_fraction"] * size:
                    protected[component_box] |= component
            rejected = active & protected
            globally_protected += int(rejected.sum())
            apply[bb] &= ~rejected
        out[apply] = proposals[apply]
    records.append({"stage": "composed_posterior_component_guard", "reverted_voxels": globally_protected})
    return out, records, int(conflicts.sum())


def clean_components(labels, ct, spacing, geometry):
    """Reassign enclosed label islands and distant ectopic fragments; discard tiny noise."""
    out = labels.copy()
    records = []
    vv = float(np.prod(spacing))
    centers = geometry["centers"]
    dz = float(spacing[2])

    # Precompute main-component z centroids for all 24 vertebrae for ectopic checks
    main_z = {}
    for k in range(1, 25):
        box, cc, parts, _ = component_parts(out, k)
        if not parts:
            continue
        cid, _, bb = parts[0]
        m = cc[bb] == cid
        com = (
            np.asarray(ndimage.center_of_mass(m))
            + np.array([b.start for b in bb])
            + np.array([b.start for b in box])
        )
        main_z[k] = float(com[2])

    for k in range(1, 25):
        box, cc, parts, _ = component_parts(out, k)
        if box is None:
            continue
        base = np.array([b.start for b in box])
        for rank, (cid, count, bb) in enumerate(parts):
            if rank == 0:
                continue
            volume = count * vv
            start = base + np.array([b.start for b in bb])
            stop = base + np.array([b.stop for b in bb])
            global_box = tuple(slice(int(a), int(b)) for a, b in zip(start, stop))
            m = cc[bb] == cid
            center = np.asarray(ndimage.center_of_mass(m)) + start
            z = int(np.clip(round(center[2]), 0, len(centers) - 1))
            radial = float(np.linalg.norm((center[:2] - centers[z]) * spacing[:2]))
            axial_dist = abs(float(center[2]) - main_z[k]) * dz if k in main_z else 0.0
            hu = float(np.median(ct[global_box][m]))
            action = "keep"
            new = k
            if volume < PARAMETERS["remote_component_mm3"] and radial > PARAMETERS["remote_distance_mm"]:
                action = "remove_remote_speck"
                new = 0
            padded = tuple(
                slice(max(0, int(a) - 2), min(out.shape[i], int(b) + 2))
                for i, (a, b) in enumerate(zip(start, stop))
            )
            local = out[padded]
            cm = np.zeros(local.shape, dtype=bool)
            relative = tuple(
                slice(int(a - b.start), int(c - b.start)) for a, c, b in zip(start, stop, padded)
            )
            cm[relative] = m
            shell = ndimage.binary_dilation(cm, structure=CONNECT26) & ~cm
            touching = local[shell]
            nonzero = touching[touching > 0]
            counts = np.bincount(nonzero, minlength=25)
            counts[k] = 0
            other = int(np.argmax(counts))
            nother = int(counts[other])
            nall = int((touching > 0).sum())
            if (
                action == "keep"
                and volume < 500
                and other > 0
                and abs(other - k) == 1
                and nother >= 10
                and nother / max(1, nall) > 0.85
                and (touching == 0).sum() / max(1, len(touching)) < 0.35
            ):
                action = "reassign_enclosed_island"
                new = other
            # Reassign small ectopic fragments >80 mm axially from their own vertebra
            # when they directly touch a locally present vertebra (e.g., C7 fragment on T7).
            if (
                action == "keep"
                and volume < PARAMETERS["ectopic_max_volume_mm3"]
                and axial_dist > PARAMETERS["ectopic_axial_distance_mm"]
                and other > 0
                and other in main_z
                and abs(float(center[2]) - main_z[other]) * dz < PARAMETERS["ectopic_target_max_distance_mm"]
                and nother >= 10
                and nother / max(1, nall) > 0.85
            ):
                action = "reassign_ectopic_fragment"
                new = other
            if (
                action == "keep"
                and volume < PARAMETERS["low_hu_speck_mm3"]
                and hu < PARAMETERS["low_hu_speck_threshold"]
                and not nall
            ):
                action = "remove_low_HU_speck"
                new = 0
            if new != k:
                view = out[global_box]
                view[m] = new
            records.append(
                {
                    "source": k,
                    "target": new,
                    "action": action,
                    "volume_mm3": volume,
                    "median_HU": hu,
                    "radial_distance_mm": radial,
                    "axial_distance_mm": axial_dist,
                    "center_crop_voxel": center.tolist(),
                }
            )
    return out, records


def shortest_bone_path(ct, allowed, start, end, spacing):
    """Small local six-neighbor Dijkstra path, in millimeters and HU."""
    import heapq

    shape = allowed.shape
    start = tuple(start)
    end = tuple(end)
    if not allowed[start] or not allowed[end]:
        return None
    queue = [(0.0, start)]
    distance = {start: 0.0}
    previous = {}
    steps = [(i, sgn) for i in range(3) for sgn in [-1, 1]]
    while queue:
        cost, p = heapq.heappop(queue)
        if cost != distance.get(p):
            continue
        if p == end:
            path = [p]
            while p != start:
                p = previous[p]
                path.append(p)
            return path
        for axis, sgn in steps:
            q = list(p)
            q[axis] += sgn
            if not 0 <= q[axis] < shape[axis]:
                continue
            q = tuple(q)
            if not allowed[q]:
                continue
            new = cost + spacing[axis] * (1 + max(0, 300 - float(ct[q])) / 300)
            if new < distance.get(q, float("inf")):
                distance[q] = new
                previous[q] = p
                heapq.heappush(queue, (new, q))
    return None


def bridge_short_gaps(labels, ct, spacing):
    out = labels.copy()
    records = []
    vv = float(np.prod(spacing))
    for k in range(1, 25):
        box, cc, parts, _ = component_parts(out, k)
        if len(parts) < 2:
            continue
        main = cc == parts[0][0]
        total = sum(x[1] for x in parts)
        added = 0
        dist, indices = ndimage.distance_transform_edt(~main, sampling=spacing, return_indices=True)
        base = np.array([b.start for b in box])
        for cid, count, bb in parts[1:]:
            if count * vv < PARAMETERS["bridge_min_component_mm3"]:
                continue
            comp = cc[bb] == cid
            local_distance = np.where(comp, dist[bb], np.inf)
            point = np.unravel_index(np.argmin(local_distance), comp.shape)
            gap = float(local_distance[point])
            if gap > PARAMETERS["bridge_gap_mm"]:
                continue
            qlocal = np.array(point) + np.array([s.start for s in bb])
            plocal = indices[(slice(None), *qlocal)]
            p = plocal + base
            q = qlocal + base
            pad = np.ceil(2 / spacing).astype(int) + 1
            low = np.maximum(0, np.minimum(p, q) - pad)
            high = np.minimum(out.shape, np.maximum(p, q) + pad + 1)
            b = tuple(slice(int(a), int(c)) for a, c in zip(low, high))
            local = out[b]
            image = ct[b]
            allowed = (image >= PARAMETERS["bridge_bone_hu"]) & ((local == 0) | (local == k))
            start = tuple(p - low)
            end = tuple(q - low)
            path = shortest_bone_path(image, allowed, start, end, spacing)
            rec = {
                "label": k,
                "component_mm3": count * vv,
                "gap_mm": gap,
                "start_crop_voxel": p.tolist(),
                "end_crop_voxel": q.tolist(),
            }
            if path is None:
                rec.update({"accepted": False, "reason": "no CT bone corridor"})
                records.append(rec)
                continue
            coords = tuple(np.asarray(path).T)
            new = int(np.count_nonzero(local[coords] == 0))
            if (added + new) > max(4, PARAMETERS["bridge_max_added_fraction"] * total):
                rec.update({"accepted": False, "reason": "added volume cap"})
                records.append(rec)
                continue
            local[coords] = k
            added += new
            rec.update({"accepted": True, "added_mm3": new * vv})
            records.append(rec)
    return out, records


def refine(raw, ct, spacing):
    """Refine a cropped RAS volume and preserve its set of observed levels."""
    present = observed_levels(raw)
    levels = present[present <= 17]
    if len(levels) < 3 or np.any(np.diff(levels) != 1):
        return raw, {"reason": "insufficient contiguous thoracolumbar levels"}
    geometry = body_geometry(raw, ct, spacing)
    if geometry is None:
        return raw, {"reason": "insufficient centerline support"}
    anchors = anchors_from_components(raw, geometry, spacing)
    if len(anchors) < 3:
        return raw, {"reason": "insufficient anchors"}
    planes, skipped = select_disc_planes(raw, ct, spacing, geometry, anchors)
    if not planes:
        return raw, {"reason": "no supported disc valleys"}
    refined, discs, collisions = apply_disc_planes(raw, ct, spacing, geometry, planes, anchors=anchors)
    refined, components = clean_components(refined, ct, spacing, geometry)
    refined, bridges = bridge_short_gaps(refined, ct, spacing)
    if not np.array_equal(present, observed_levels(refined)):
        return raw, {"reason": "level set changed"}
    return refined, {
        "disc_refinement": discs,
        "skipped_boundaries": skipped,
        "conflicting_voxels": collisions,
        "component_actions": components,
        "bridge_actions": bridges,
        "changed_voxels": int(np.count_nonzero(raw != refined)),
    }


def observed_levels(labels):
    counts = np.bincount(labels.ravel(), minlength=25)
    return np.flatnonzero(counts[1:]) + 1
