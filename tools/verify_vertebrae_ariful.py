"""Check that ShapeKit's shapekit_ariful output equals the engine's own output.

For each case this script runs utils/vertebrae_ariful_engine.postprocess
directly on the input vertebra masks, then compares the result with the 24
masks and the combined map that ShapeKit wrote, voxel for voxel, together with
the header geometry and the engine hash in the report. It tests the
integration, not the accuracy against ground truth.

    python tools/verify_vertebrae_ariful.py --input IN --actual OUT --case CASE [--case CASE ...]
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from utils import vertebrae_ariful_engine as engine  # noqa: E402
from utils.vertebrae_ariful import NAMES, REPORT_NAME, load_vertebrae  # noqa: E402

ENGINE_FILE = REPO / 'utils' / 'vertebrae_ariful_engine.py'


def check_case(input_root, actual_root, case, subfolder='segmentations'):
    """Return a list of problems found in one case. Empty means the case matches."""
    got = actual_root / case
    report = json.loads((got / REPORT_NAME).read_text())
    if report.get('status') != 'refined':
        return [f'engine did not run: {report.get("status")}, {report.get("reason")}']
    problems = []
    if report.get('engine_sha256') != hashlib.sha256(ENGINE_FILE.read_bytes()).hexdigest():
        problems.append('report was made with a different engine file')

    template, volume, _ = load_vertebrae(input_root / case / subfolder)
    zooms = tuple(float(z) for z in template.header.get_zooms()[:3])
    expected, _ = engine.postprocess(volume.copy(), template.affine, zooms)

    result = np.zeros(volume.shape, np.uint8)
    for label, name in enumerate(NAMES, start=1):
        image = nib.load(str(got / subfolder / f'{name}.nii.gz'))
        if image.shape != template.shape or not np.allclose(image.affine, template.affine, rtol=0, atol=1e-5):
            problems.append(f'{name}: grid differs from the input')
            continue
        result[np.asarray(image.dataobj) > 0] = label
    differ = int(np.count_nonzero(result != expected))
    if differ:
        problems.append(f'{differ} vertebra voxels differ from the engine output')

    ids = {int(k): v for k, v in report['label_map'].items()}
    combined = np.asarray(nib.load(str(got / 'combined_labels.nii.gz')).dataobj)
    for label, class_id in ids.items():
        mismatch = int(np.count_nonzero((combined == class_id) != (expected == label)))
        if mismatch:
            problems.append(f'combined_labels: {NAMES[label - 1]} differs in {mismatch} voxels')
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--input', required=True, type=Path, help='input folder given to main.py')
    parser.add_argument('--actual', required=True, type=Path, help='output folder written by main.py')
    parser.add_argument('--case', action='append', required=True)
    parser.add_argument('--subfolder', default='segmentations')
    args = parser.parse_args()
    failed = False
    for case in args.case:
        problems = check_case(args.input, args.actual, case, args.subfolder)
        print(f'{case}: ' + ('OK' if not problems else '; '.join(problems)))
        failed |= bool(problems)
    raise SystemExit(1 if failed else 0)


if __name__ == '__main__':
    main()
