"""ShapeKit engine for the SuPreM vertebrae warm-up postprocessor.

SuPreM writes one combined volume with labels 1 = L5 ... 24 = C1.
ShapeKit stores the same levels as binary masks named ``vertebrae_L5``
through ``vertebrae_C1`` (combined ids 26..49). This engine converts
those masks to the 1..24 volume, runs the warm-up repair, and writes
the masks back. It does not read the CT.
"""

from types import SimpleNamespace

import numpy as np

from .warmup_core import VERTEBRAE, postprocess_array

DEFAULTS = {
    "min_component_ml": 3.0,
    "max_gap_mm": 20.0,
    "smooth_mm": 5.0,
    "min_island_ml": 0.5,
    "core_fraction": 0.6,
    "core_window_mm": 25.0,
    "purity": 0.8,
}


def labels_from_masks(segmentation_dict, shape):
    """Pack ShapeKit vertebra masks into SuPreM labels 1..24."""
    lab = np.zeros(shape, dtype=np.uint8)
    for level, name in enumerate(VERTEBRAE, start=1):
        mask = segmentation_dict.get(name)
        if mask is None:
            continue
        lab[np.asarray(mask) > 0] = level
    return lab


def postprocessing_vertebrae_warmup(patient_id, segmentation_dict, reference_img, logger, **overrides):
    """Same signature role as the other vertebrae engines, plus the affine image.

    ``overrides`` are the warm-up thresholds (millilitres and millimetres).
    The returned dict keeps every non-vertebra mask unchanged.
    """
    if not segmentation_dict:
        return segmentation_dict
    shape = np.asarray(next(iter(segmentation_dict.values()))).shape
    lab = labels_from_masks(segmentation_dict, shape)
    zooms = reference_img.header.get_zooms()[:3]
    spacing = np.array([abs(float(z)) for z in zooms], dtype=np.float64)
    args = SimpleNamespace(**{**DEFAULTS, **overrides})
    result, report = postprocess_array(lab, spacing, reference_img.affine, args)
    processed = segmentation_dict.copy()
    for level, name in enumerate(VERTEBRAE, start=1):
        if name in processed or np.any(result == level):
            processed[name] = (result == level).astype(np.uint8)
    if logger is not None and report is not None:
        logger.info(
            "%s warmup vertebrae: removed %.2f ml, fragments changed %d, "
            "inversions %d -> %d, extra pieces %d -> %d (%s)",
            patient_id,
            report["removed_ml"],
            report["fragments_changed"],
            report["inversions_before"],
            report["inversions_after"],
            report["extra_pieces_before"],
            report["extra_pieces_after"],
            report["order"],
        )
    return processed
