"""ShapeKit adapter for the SuPreM vertebrae warm-up post-processing script."""

import json
import logging
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from . import vertebrae_ziyang_engine as engine

VERTEBRA_NAMES = engine.NAMES[1:]


def check_grid(data, affine, shape, reference_affine, path):
    if data.ndim != 3 or data.shape != shape or not np.allclose(
            affine, reference_affine, rtol=0, atol=1e-4):
        raise ValueError(f'Grid mismatch: {path}; no resampling is performed')


def slabs(shape):
    for z in range(0, shape[2], 8):
        yield np.s_[:, :, z:z+8]


def load_binary(path, shape, affine):
    data, _, mask_affine = engine.load_volume(path)
    check_grid(data, mask_affine, shape, affine, path)
    for s in slabs(shape):
        if not np.all((data[s] == 0) | (data[s] == 1)):
            raise ValueError(f'Non-binary mask: {path}')
    return data


def load_vertebrae(source, shape, affine, class_map, subfolder_name, input_labels):
    folder = source / subfolder_name
    paths = [folder / f'{name}.nii.gz' for name in VERTEBRA_NAMES]
    missing = [name for name, path in zip(VERTEBRA_NAMES, paths) if not path.is_file()]
    extras = []
    if len(missing) < len(paths):
        raw = np.zeros(shape, dtype=np.uint8)
        for k, path in enumerate(paths, 1):
            if not path.is_file():
                continue
            data = load_binary(path, shape, affine)
            for s in slabs(shape):
                mask = data[s] != 0
                if np.any(mask & (raw[s] != 0)):
                    raise ValueError(f'Overlapping vertebra masks: {path}')
                raw[s][mask] = k
            del data
        for path in sorted(folder.glob('*.nii.gz')):
            name = path.name[:-7]
            if name not in VERTEBRA_NAMES:
                # Validate unrelated masks before running the engine.
                load_binary(path, shape, affine)
                extras.append((name, path))
        return raw, 'binary_masks', missing, extras, []

    path = source / 'combined_labels.nii.gz'
    if not path.is_file():
        raise FileNotFoundError(f'No vertebra masks or combined labels: {source}')
    data, _, data_affine = engine.load_volume(path)
    check_grid(data, data_affine, shape, affine, path)
    if not np.issubdtype(data.dtype, np.integer) or data.min() < 0 or data.max() > 255:
        raise ValueError('Combined labels must be nonnegative integer uint8-compatible values')
    counts = np.zeros(256, dtype=np.int64)
    for s in slabs(shape):
        counts += np.bincount(data[s].ravel(), minlength=256)
    present = set(np.flatnonzero(counts)) - {0}
    if input_labels == 'warmup':
        if not present <= set(range(1, 25)):
            raise ValueError('Warm-up combined labels must be in 0..24')
        return data.astype(np.uint8, copy=False), 'warmup_combined', [], extras, []

    if not present <= set(class_map):
        raise ValueError('Combined labels contain IDs outside class_map')
    to_internal = {i: VERTEBRA_NAMES.index(n) + 1 for i, n in class_map.items()
                   if n in VERTEBRA_NAMES}
    if present and not present.intersection(to_internal):
        raise ValueError('No ShapeKit vertebra IDs found; use --vertebrae_input_labels warmup for 1..24 labels')
    lut = np.zeros(256, dtype=np.uint8)
    for index, label in to_internal.items():
        lut[index] = label
    raw = np.empty(shape, dtype=np.uint8)
    for s in slabs(shape):
        raw[s] = lut[data[s]]
    other_ids = sorted(present - set(to_internal))
    return raw, 'shapekit_combined', [], extras, other_ids


def disjoint(a, b):
    return a != b and a not in b.parents and b not in a.parents


def process_case(input_path, output_path, ct_path, class_map,
                 subfolder_name='segmentations', input_labels='shapekit'):
    started = time.monotonic()
    source = Path(input_path).resolve()
    output = Path(output_path).resolve()
    if not disjoint(source, output):
        raise ValueError('Input and output directories must be disjoint')
    if ct_path is None or not Path(ct_path).is_file():
        raise FileNotFoundError(f'Matching CT required: {ct_path}')
    if not disjoint(output, Path(ct_path).resolve()):
        raise ValueError('Output must not contain or replace the CT')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite: {output}')
    if Path(subfolder_name).name != subfolder_name or subfolder_name in ('', '.', '..'):
        raise ValueError('subfolder_name must be a single directory name')
    if input_labels not in ('shapekit', 'warmup'):
        raise ValueError('input_labels must be shapekit or warmup')
    if (any(not isinstance(i, int) or isinstance(i, bool) or not 1 <= i <= 255
            for i in class_map) or len(set(class_map.values())) != len(class_map)):
        raise ValueError('class_map requires unique names and IDs in 1..255')
    if any(n not in class_map.values() for n in VERTEBRA_NAMES):
        raise ValueError('class_map must contain all 24 vertebra names')
    if any(Path(n).name != n or n in ('', '.', '..') for n in class_map.values()):
        raise ValueError('class_map names must be simple filenames')

    logger = logging.getLogger(__name__)
    ct, reference, affine = engine.load_volume(Path(ct_path))
    if ct.ndim != 3 or not np.all(np.isfinite(affine)) or abs(np.linalg.det(affine[:3, :3])) < 1e-8:
        raise ValueError('CT must be a 3D volume on a valid physical grid')
    raw, mode, missing, extras, other_ids = load_vertebrae(
        source, ct.shape, affine, class_map, subfolder_name, input_labels)
    logger.info('[ShapeKit-Ziyang] %s: refining %s', source.name, mode)
    final, report = engine.refine(raw, ct, affine)
    changed = 0
    for s in slabs(raw.shape):
        changed += int(np.count_nonzero(raw[s] != final[s]))
    del raw, ct

    output.parent.mkdir(parents=True, exist_ok=True)
    staging_root = output.parent / '.incomplete'
    staging_root.mkdir(exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + '-', dir=staging_root))
    segdir = staging / subfolder_name
    segdir.mkdir()
    combined = np.zeros(final.shape, dtype=np.uint8)
    try:
        for name, path in extras:
            shutil.copy2(path, segdir / path.name)
        # Combined-only ShapeKit input can also include non-vertebra labels.
        if other_ids:
            other_data, _, _ = engine.load_volume(source / 'combined_labels.nii.gz')
            for label_id in other_ids:
                name = class_map[label_id]
                engine.save_volume(segdir / f'{name}.nii.gz', other_data == label_id,
                                   reference, affine)
            del other_data
        for label_id, name in sorted(class_map.items()):
            dest = segdir / f'{name}.nii.gz'
            if name in VERTEBRA_NAMES:
                mask = final == VERTEBRA_NAMES.index(name) + 1
                engine.save_volume(dest, mask, reference, affine)
            elif dest.is_file():
                mask = load_binary(dest, final.shape, affine) != 0
            else:
                continue
            combined[mask] = label_id
            del mask
        engine.save_volume(staging / 'combined_labels.nii.gz', combined, reference, affine)
        name_to_id = {name: i for i, name in class_map.items()}
        report.update(case=source.name, input_mode=mode, missing_input_masks=missing,
                      changed_voxels=changed,
                      label_map={str(k): name_to_id[n] for k, n in enumerate(VERTEBRA_NAMES, 1)},
                      runtime_seconds=round(time.monotonic() - started, 2))
        (staging / 'vertebrae_ziyang_report.json').write_text(
            json.dumps(report, indent=2), encoding='utf-8')
        if output.exists():
            raise FileExistsError(f'Output appeared during processing: {output}')
        staging.rename(output)
    except Exception:
        logger.exception('Incomplete output retained: %s', staging)
        raise
    logger.info('[ShapeKit-Ziyang] %s: %d changed voxels', source.name, changed)
    return report
