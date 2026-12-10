"""ShapeKit adapter for the shapekit_ammar vertebrae engine.

vertebrae_ammar_engine.py is postprocessing_vertebrae.py from the SuPreM
vertebrae warm-up, copied without changes. This file only does input and
output. It checks one case's 24 vertebra masks, runs the engine on them with
the engine's own default parameters and writes the result in ShapeKit's layout.

The CT is optional. Without it, or with a CT on another grid, only rule R1
(voxels below -100 HU are not bone) is skipped.

Two kinds of case are passed through unchanged and logged, so that one odd
scan does not lose its output in a batch. A case with no vertebra voxels, and
a case on which the engine raises an error. Malformed input (masks on
different grids, nonbinary or overlapping masks) is an error, as in the other
vertebrae engines.
"""

import contextlib
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace

import nibabel as nib
import numpy as np

from . import vertebrae_ammar_engine as engine

ENGINE_NAME = 'shapekit_ammar'
REPORT_NAME = 'vertebrae_ammar_report.json'

# Engine label k is NAMES[k - 1], from vertebrae_L5 (1) to vertebrae_C1 (24).
NAMES = tuple(engine.CLASS_NAMES[k] for k in range(1, engine.NUM_LABELS + 1))

# The defaults of the engine's own command line. A test checks that they stay
# equal to the defaults in vertebrae_ammar_engine.py.
DEFAULTS = dict(hu_min=-100.0, dup_frac=0.5, max_lateral_mm=35.0, min_vert_frac=0.25,
                attach_mm=3.0, own_mm=10.0, split_contact=0.5, split_height=1.25,
                no_r9=False, skip_cost=0.3, drop_cost=0.75)

GRID_ATOL = 1e-5


def same_grid(image, reference):
    """True when two images share shape (first three axes) and affine."""
    return (tuple(image.shape[:3]) == tuple(reference.shape[:3])
            and bool(np.allclose(image.affine, reference.affine, rtol=0, atol=GRID_ATOL)))


def read_vertebrae(seg_dir):
    """Read and check the 24 vertebra masks of one case.

    Returns the first mask found as the reference image, the label map in the
    engine's 1 to 24 encoding (None when no mask file exists) and the names of
    the missing masks.
    """
    reference, labels, missing = None, None, []
    for label, name in enumerate(NAMES, 1):
        path = seg_dir / f'{name}.nii.gz'
        if not path.is_file():
            missing.append(name)
            continue
        image = nib.load(str(path))
        data = np.asanyarray(image.dataobj)
        if data.ndim != 3:
            raise ValueError(f'3D mask required: {name}')
        if reference is None:
            reference = image
            # same memory order as the NIfTI data, which keeps the masked writes fast
            labels = np.zeros(data.shape, np.uint8, order='F')
        elif not (data.shape == reference.shape and same_grid(image, reference)):
            raise ValueError(f'Vertebra masks are on different grids: {name}')
        if data.dtype.kind in 'ui':
            binary = data.size == 0 or (data.min() >= 0 and data.max() <= 1)
        else:
            binary = bool(np.all((data == 0) | (data == 1)))
        if not binary:
            raise ValueError(f'Binary mask required: {name}')
        mask = data == 1
        del data
        if np.logical_and(mask, labels).any():
            raise ValueError(f'Overlapping vertebra masks: {name}')
        np.copyto(labels, np.uint8(label), where=mask)
        del mask
    return reference, labels, missing


def save_like(data, reference, path):
    """Save data on the reference grid, the same way the engine saves its masks.

    The header is a copy of the reference header, so qform and sform are kept
    exactly as they were.
    """
    header = reference.header.copy()
    header.set_data_dtype(data.dtype)
    header.set_slope_inter(None, None)
    nib.save(nib.Nifti1Image(data, reference.affine, header), str(path))


def ct_for_engine(ct_path, reference, case, scratch):
    """Return (ct_root for the engine, note on rule R1).

    The engine reads <ct_root>/<case>/ct.nii.gz. An empty ct_root makes it
    skip R1.
    """
    if ct_path is None or not Path(ct_path).is_file():
        return '', f'skipped, no CT at {ct_path}'
    ct_path = Path(ct_path).resolve()
    try:
        ct = nib.load(str(ct_path))
    except Exception as exc:
        return '', f'skipped, CT unreadable ({type(exc).__name__}: {exc})'
    if not (len(ct.shape) == 3 or (len(ct.shape) == 4 and ct.shape[3] == 1)):
        return '', f'skipped, CT shape {tuple(ct.shape)} is not one 3D volume'
    if not same_grid(ct, reference):
        return '', 'skipped, CT grid differs from the masks'
    if ct_path.name == 'ct.nii.gz' and ct_path.parent.name == case:
        return str(ct_path.parent.parent), 'applied'
    link_dir = scratch / 'ct' / case
    link_dir.mkdir(parents=True)
    try:
        os.symlink(ct_path, link_dir / 'ct.nii.gz')
    except OSError as exc:
        return '', f'skipped, could not link the CT ({exc})'
    return str(scratch / 'ct'), 'applied'


def combine(seg_dir, class_map, reference, vertebra_labels=None):
    """Combined label map in ShapeKit IDs. Overlaps go to the higher ID."""
    dtype = np.uint8 if max(class_map) <= 255 else np.uint16
    combined = np.zeros(reference.shape[:3], dtype, order='F')
    for label_id, name in sorted(class_map.items()):
        if vertebra_labels is not None and name in NAMES:
            mask = vertebra_labels == NAMES.index(name) + 1
        else:
            path = seg_dir / f'{name}.nii.gz'
            if not path.is_file():
                continue
            image = nib.load(str(path))
            if not same_grid(image, reference):
                logging.warning('[%s] %s is on another grid, left out of combined_labels',
                                ENGINE_NAME, name)
                continue
            mask = np.asanyarray(image.dataobj) > 0
        np.copyto(combined, dtype(label_id), where=mask)
        del mask
    return combined


def copy_segmentations(source_dir, target_dir, skip=()):
    """Copy every regular file of source_dir byte for byte, except names in skip."""
    target_dir.mkdir(parents=True, exist_ok=True)
    if not source_dir.is_dir():
        return
    for path in sorted(source_dir.iterdir()):
        if path.is_file() and path.name not in skip:
            shutil.copy2(path, target_dir / path.name)


def jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Not JSON serializable: {type(value).__name__}')


def disjoint(a, b):
    return a != b and a not in b.parents and b not in a.parents


def process_case(input_path, output_path, ct_path, class_map, subfolder_name='segmentations',
                 params=None):
    """Run the engine on one case and publish <output_path> when all writes are done."""
    started = time.monotonic()
    source, output = Path(input_path).resolve(), Path(output_path).resolve()
    case = source.name
    if not disjoint(source, output):
        raise ValueError('Input and output must be disjoint')
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    if Path(subfolder_name).name != subfolder_name or subfolder_name in ('', '.', '..'):
        raise ValueError('Invalid segmentation subfolder')
    if ct_path is not None and Path(ct_path).exists() and not disjoint(output, Path(ct_path).resolve()):
        raise ValueError('Output must not contain the CT input')
    if (any(not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 65535 for k in class_map)
            or len(set(class_map.values())) != len(class_map)):
        raise ValueError('class_map needs unique names and positive uint16 IDs')
    ids = {name: label_id for label_id, name in class_map.items()}
    if any(name not in ids for name in NAMES):
        raise ValueError('class_map must include all 24 vertebrae')
    options = dict(DEFAULTS)
    for key, value in (params or {}).items():
        if key not in DEFAULTS:
            raise ValueError(f'Unknown engine parameter: {key}')
        options[key] = value

    seg_dir = source / subfolder_name
    reference, labels, missing = read_vertebrae(seg_dir)

    output.parent.mkdir(parents=True, exist_ok=True)
    staging_root = output.parent / '.incomplete'
    staging_root.mkdir(exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=case + '-', dir=staging_root))
    report = dict(engine=ENGINE_NAME, case=case, status=None, reason=None, rule_R1=None,
                  input=str(seg_dir), ct=None if ct_path is None else str(ct_path),
                  missing_input_masks=missing, parameters=options,
                  label_map={str(k): ids[name] for k, name in enumerate(NAMES, 1)},
                  engine_report=None, engine_messages=[])
    try:
        out_seg = stage / subfolder_name
        engine_labels = None
        if labels is None or not labels.any():
            report.update(status='passed_through', reason='no vertebra voxels', rule_R1='not run')
        else:
            scratch = stage / '.engine'
            (scratch / 'in' / case).mkdir(parents=True)
            save_like(labels, reference, scratch / 'in' / case / 'combined_labels.nii.gz')
            del labels
            ct_root, report['rule_R1'] = ct_for_engine(ct_path, reference, case, scratch)
            opt = SimpleNamespace(pred_root=str(scratch / 'in'), out_root=str(scratch / 'out'),
                                  ct_root=ct_root, **options)
            messages = io.StringIO()
            try:
                with contextlib.redirect_stdout(messages):
                    row = engine.process_case((case, opt))
            except Exception as exc:
                logging.exception('[%s] %s, engine failed, case passed through unchanged',
                                  ENGINE_NAME, case)
                report.update(status='passed_through', reason=f'engine error, {type(exc).__name__}: {exc}')
            else:
                report.update(status='refined', engine_report=row)
                engine_labels = np.asanyarray(
                    nib.load(str(scratch / 'out' / case / 'combined_labels.nii.gz')).dataobj)
            report['engine_messages'] = messages.getvalue().splitlines()
        if engine_labels is None:
            copy_segmentations(seg_dir, out_seg)
            logging.warning('[%s] %s passed through unchanged, %s', ENGINE_NAME, case, report['reason'])
        else:
            copy_segmentations(seg_dir, out_seg, skip={f'{name}.nii.gz' for name in NAMES})
            for name in NAMES:
                shutil.copy2(scratch / 'out' / case / 'segmentations' / f'{name}.nii.gz',
                             out_seg / f'{name}.nii.gz')
            for line in report['engine_messages']:
                logging.info('[%s] %s', ENGINE_NAME, line)
        if reference is not None:
            save_like(combine(out_seg, class_map, reference, engine_labels), reference,
                      stage / 'combined_labels.nii.gz')
        shutil.rmtree(stage / '.engine', ignore_errors=True)
        report.update(runtime_seconds=round(time.monotonic() - started, 1),
                      orientation=None if reference is None else list(nib.aff2axcodes(reference.affine)),
                      engine_sha256=hashlib.sha256(Path(engine.__file__).read_bytes()).hexdigest(),
                      integration_status='complete', dsc=None)
        (stage / REPORT_NAME).write_text(json.dumps(report, indent=2, default=jsonable) + '\n')
        stage.rename(output)
    except Exception:
        logging.exception('Incomplete case retained at %s', stage)
        raise
    return report
