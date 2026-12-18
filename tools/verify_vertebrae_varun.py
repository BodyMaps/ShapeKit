"""Check that ShapeKit's shapekit_varun output equals the standalone engine's output.

Run utils/vertebrae_varun_engine.py on its own on the same predictions first.
This script then compares, for each case, the combined map and every vertebra
mask voxel for voxel, and the header geometry of each file. It also checks that
the report names the engine file whose SHA256 you expect. It tests the
integration, not the accuracy against ground truth.

    python tools/verify_vertebrae_varun.py --actual OUT --reference STANDALONE --case CASE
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
from utils.vertebrae_varun import NAMES, REPORT_NAME  # noqa: E402

ENGINE_FILE = REPO / 'utils' / 'vertebrae_varun_engine.py'


def geometry_problems(a, b):
    """Names of the header properties in which two images differ."""
    problems = []
    if a.shape != b.shape:
        problems.append('shape')
    if not np.allclose(a.affine, b.affine, rtol=0, atol=1e-5):
        problems.append('affine')
    if not np.allclose(a.header.get_zooms(), b.header.get_zooms(), rtol=0, atol=1e-5):
        problems.append('spacing')
    for kind in ('qform', 'sform'):
        (ma, ca), (mb, cb) = (getattr(i, f'get_{kind}')(coded=True) for i in (a, b))
        if int(ca) != int(cb) or (ma is None) != (mb is None) or (
                ma is not None and not np.allclose(ma, mb, rtol=0, atol=1e-5)):
            problems.append(kind)
    return problems


def check_case(actual_root, reference_root, case, subfolder):
    """Return a list of problems found in one case. Empty means the case matches."""
    problems = []
    got, want = actual_root / case, reference_root / case
    report = json.loads((got / REPORT_NAME).read_text())
    if report.get('status') != 'refined':
        return [f'engine did not run: {report.get("status")}, {report.get("reason")}']
    if report.get('engine_sha256') != hashlib.sha256(ENGINE_FILE.read_bytes()).hexdigest():
        problems.append('report was made with a different engine file')

    combined = nib.load(str(got / 'combined_labels.nii.gz'))
    expected = nib.load(str(want / 'combined_labels.nii.gz'))
    problems += [f'combined_labels {p}' for p in geometry_problems(combined, expected)]
    if combined.shape != expected.shape:
        return problems
    to_engine = np.zeros(65536, np.uint8)
    for label in range(1, len(NAMES) + 1):
        to_engine[report['label_map'][str(label)]] = label
    mapped = to_engine[np.asarray(combined.dataobj)]
    differing = int(np.count_nonzero(mapped != np.asarray(expected.dataobj)))
    if differing:
        problems.append(f'combined_labels: {differing} voxels differ')

    for label, name in enumerate(NAMES, 1):
        ours = got / subfolder / f'{name}.nii.gz'
        theirs = want / 'segmentations' / f'{name}.nii.gz'
        if not ours.is_file():
            problems.append(f'{name}: missing in the ShapeKit output')
            continue
        mine = nib.load(str(ours))
        mine_data = np.asarray(mine.dataobj)
        if not theirs.is_file():
            if mine_data.any():
                problems.append(f'{name}: not written by the standalone engine but not empty here')
            continue
        other = nib.load(str(theirs))
        problems += [f'{name} {p}' for p in geometry_problems(mine, other)]
        if mine.shape == other.shape:
            differing = int(np.count_nonzero(mine_data != np.asarray(other.dataobj)))
            if differing:
                problems.append(f'{name}: {differing} voxels differ')
            if not np.array_equal(mine_data > 0, mapped == label):
                problems.append(f'{name}: mask does not match this case\'s combined_labels')
    return problems


def main():
    parser = argparse.ArgumentParser(description='Compare shapekit_varun with the standalone engine')
    parser.add_argument('--actual', required=True, type=Path, help='ShapeKit output root')
    parser.add_argument('--reference', required=True, type=Path, help='standalone engine output root')
    parser.add_argument('--case', action='append', required=True, help='case folder, repeatable')
    parser.add_argument('--subfolder', default='segmentations', help='segmentation folder in the ShapeKit output')
    parser.add_argument('--report', type=Path, help='write the findings as JSON')
    args = parser.parse_args()
    findings = {}
    for case in args.case:
        findings[case] = check_case(args.actual, args.reference, case, args.subfolder)
        print(f'{case}: {"PASS" if not findings[case] else "FAIL"}')
        for problem in findings[case]:
            print(f'  {problem}')
    if args.report:
        args.report.write_text(json.dumps(findings, indent=2) + '\n')
    sys.exit(1 if any(findings.values()) else 0)


if __name__ == '__main__':
    main()
