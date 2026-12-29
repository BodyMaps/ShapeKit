"""Entry point of the shapekit_ariful vertebrae engine.

vertebrae_ariful_engine.py is the warm-up script postprocessing_vertebrae.py,
copied without changes. This module feeds it one case and stores what comes
back. It follows the calling convention of the other strict vertebrae engines in
this folder, process_case(input, output, ct, class_map, ...), so that main.py can
call every engine the same way.

The engine runs three steps on the 24 vertebra labels (L5 = 1 ... C1 = 24):
remove loose blobs, renumber vertebral bodies whose level number is wrong (only
when the bodies form a clean chain), and give cut-off pieces of a label to the
vertebra they touch. It needs no CT. When a CT is given, the adapter only checks
that it lies on the grid of the masks and records the result in the report, as
the standalone script refused to run on a mismatched grid.

A case is first written to "<output>.partial" and renamed to "<output>" when
every file is on disk, so a crash never leaves a half-written case under the
final name.
"""

import contextlib
import hashlib
import io
import json
import logging
from pathlib import Path
import shutil
import time

import nibabel as nib
import numpy as np

from . import vertebrae_ariful_engine as engine

ENGINE_NAME = 'shapekit_ariful'
REPORT_NAME = 'vertebrae_ariful_report.json'

# engine label k (1 to 24, L5 first) is the mask file NAMES[k - 1]
NAMES = tuple(f'vertebrae_{name}' for name in engine.NAMES)

GRID_ATOL = 1e-5


def _same_grid(a, b):
    return (tuple(a.shape[:3]) == tuple(b.shape[:3])
            and bool(np.allclose(a.affine, b.affine, rtol=0, atol=GRID_ATOL)))


def _write_like(array, template, path):
    """Write array with the grid and header fields of template."""
    header = template.header.copy()
    header.set_data_dtype(array.dtype)
    header.set_slope_inter(None, None)
    nib.save(nib.Nifti1Image(array, template.affine, header), str(path))


def _read_mask(path):
    image = nib.load(str(path))
    data = np.asarray(image.dataobj)
    if data.ndim != 3:
        raise ValueError(f'{path.name}: expected a 3D volume, got {data.ndim}D')
    if np.count_nonzero((data != 0) & (data != 1)):
        raise ValueError(f'{path.name}: values other than 0 and 1')
    return image, data.astype(bool)


def load_vertebrae(seg_dir):
    """Merge the vertebra masks of one case into the engine's label volume.

    Returns (template image, uint8 volume with labels 1 to 24, names of the
    mask files that do not exist). The template and the volume are None when no
    vertebra mask exists at all.
    """
    template, volume, absent = None, None, []
    for label, name in enumerate(NAMES, start=1):
        path = seg_dir / f'{name}.nii.gz'
        if not path.is_file():
            absent.append(name)
            continue
        image, mask = _read_mask(path)
        if template is None:
            template, volume = image, np.zeros(mask.shape, np.uint8)
        elif not _same_grid(image, template):
            raise ValueError(f'{name}: not on the grid of the other vertebra masks')
        if volume[mask].any():
            raise ValueError(f'{name}: shares voxels with a mask that was read before it')
        volume[mask] = label
    return template, volume, absent


def _ct_check(ct_path, template):
    """Describe the CT for the report. The engine itself never reads it."""
    if ct_path is None or template is None:
        return 'not given'
    path = Path(ct_path)
    if not path.is_file():
        return f'not found at {path}'
    try:
        ct = nib.load(str(path))
    except Exception as exc:  # an unreadable CT must not stop the case
        return f'unreadable ({type(exc).__name__}: {exc})'
    return 'on the mask grid' if _same_grid(ct, template) else 'on a different grid (not used)'


def _combined_map(class_map, template, seg_dir, volume):
    """Label map in ShapeKit IDs. Where masks overlap, the higher ID wins.

    Vertebrae are taken from volume when it is given, every other class from
    its file in seg_dir.
    """
    ids = sorted(class_map)
    combined = np.zeros(template.shape[:3], np.uint8 if ids[-1] < 256 else np.uint16)
    for class_id in ids:
        name = class_map[class_id]
        if volume is not None and name in NAMES:
            present = volume == NAMES.index(name) + 1
        else:
            path = seg_dir / f'{name}.nii.gz'
            if not path.is_file():
                continue
            image = nib.load(str(path))
            if not _same_grid(image, template):
                logging.warning('[%s] %s is not on the vertebra grid and is left out of '
                                'combined_labels', ENGINE_NAME, name)
                continue
            present = np.asarray(image.dataobj) > 0
        combined[present] = class_id
    return combined


def _validate(source, output, class_map, subfolder_name):
    for a, b in ((source, output), (output, source)):
        if a == b or a in b.parents:
            raise ValueError('The output folder must not be the input folder or lie inside it or above it')
    if output.exists() or output.with_name(output.name + '.partial').exists():
        raise FileExistsError(f'{output} (or its .partial folder) already exists')
    if not subfolder_name or Path(subfolder_name).name != subfolder_name or subfolder_name in ('.', '..'):
        raise ValueError(f'Not a plain folder name: {subfolder_name!r}')
    if not class_map:
        raise ValueError('class_map is required')
    names = list(class_map.values())
    if len(set(names)) != len(names) or not all(
            isinstance(i, int) and not isinstance(i, bool) and 0 < i < 65536 for i in class_map):
        raise ValueError('class_map must map distinct names to integer IDs from 1 to 65535')
    for name in NAMES:
        if name not in names:
            raise ValueError(f'class_map has no entry for {name}')


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _copy_files(src, dst, leave_out=()):
    dst.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        for path in sorted(src.iterdir()):
            if path.is_file() and path.name not in leave_out:
                shutil.copy2(path, dst / path.name)


def _refine(volume, template, note):
    """Run the engine on a copy of volume. Returns (new volume or None, report fields)."""
    zooms = tuple(float(z) for z in template.header.get_zooms()[:3])
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            new, log = engine.postprocess(volume.copy(), template.affine, zooms)
    except Exception as exc:
        logging.exception('[%s] %s: engine failed, the case is passed through', ENGINE_NAME, note)
        return None, dict(status='passed_through', reason=f'engine error: {type(exc).__name__}: {exc}')
    new = np.asarray(new, dtype=np.uint8)
    for line in log:
        logging.info('[%s] %s: %s', ENGINE_NAME, note, line)
    return new, dict(status='refined', actions=list(log),
                     parts_before=engine.summary(volume, zooms),
                     parts_after=engine.summary(new, zooms),
                     vertebra_voxels=int(np.count_nonzero(volume)),
                     voxels_changed=int(np.count_nonzero(new != volume)))


def process_case(input_path, output_path, ct_path=None, class_map=None,
                 subfolder_name='segmentations'):
    """Refine the vertebrae of one case and write it to output_path.

    ct_path is optional and never changes the result; see _ct_check.
    """
    start = time.monotonic()
    source, output = Path(input_path).resolve(), Path(output_path).resolve()
    _validate(source, output, class_map, subfolder_name)
    seg_dir = source / subfolder_name
    template, volume, absent = load_vertebrae(seg_dir)

    ids_by_name = {name: class_id for class_id, name in class_map.items()}
    report = dict(engine=ENGINE_NAME, case=source.name, missing_input_masks=absent,
                  ct=_ct_check(ct_path, template),
                  label_map={str(k): ids_by_name[name] for k, name in enumerate(NAMES, 1)})
    refined = None
    if volume is None or not volume.any():
        report.update(status='passed_through', reason='no vertebra voxels')
    else:
        refined, fields = _refine(volume, template, source.name)
        report.update(fields)
    if refined is None:
        logging.warning('[%s] %s passed through unchanged: %s', ENGINE_NAME, source.name, report['reason'])

    partial = output.with_name(output.name + '.partial')
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        seg_out = partial / subfolder_name
        if refined is None:
            _copy_files(seg_dir, seg_out)
        else:
            _copy_files(seg_dir, seg_out, leave_out={f'{n}.nii.gz' for n in NAMES})
            for label, name in enumerate(NAMES, start=1):
                _write_like((refined == label).astype(np.uint8), template, seg_out / f'{name}.nii.gz')
        if template is not None:
            _write_like(_combined_map(class_map, template, seg_out, refined), template,
                        partial / 'combined_labels.nii.gz')
        report.update(runtime_seconds=round(time.monotonic() - start, 1),
                      axcodes=None if template is None else list(nib.aff2axcodes(template.affine)),
                      engine_sha256=hashlib.sha256(Path(engine.__file__).read_bytes()).hexdigest())
        (partial / REPORT_NAME).write_text(json.dumps(report, indent=2, default=_json_default) + '\n')
        partial.rename(output)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return report
