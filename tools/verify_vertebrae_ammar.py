"""Compare shapekit_ammar exports with the standalone engine's output, voxel for voxel.

The reference is what utils/vertebrae_ammar_engine.py writes when it is run on its
own on the same predictions (and the same CTs, if any). This checks that ShapeKit
runs the engine unchanged. It is a regression check, not an accuracy check against
ground truth, so the report has dsc set to null.
"""

import argparse
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.vertebrae_ammar import NAMES, REPORT_NAME  # noqa: E402


def geometry(a, b):
    result = {
        'shape': a.shape == b.shape,
        'affine': bool(np.allclose(a.affine, b.affine, rtol=0, atol=1e-5)),
        'spacing': bool(np.allclose(a.header.get_zooms(), b.header.get_zooms(), rtol=0, atol=1e-5)),
    }
    for name in ('qform', 'sform'):
        x, xc = getattr(a, 'get_' + name)(coded=True)
        y, yc = getattr(b, 'get_' + name)(coded=True)
        result[name + '_code'] = int(xc) == int(yc)
        result[name + '_matrix'] = (x is None and y is None) or (
            x is not None and y is not None and bool(np.allclose(x, y, rtol=0, atol=1e-5)))
    return result


def compare_case(actual, reference, case, actual_subfolder='segmentations'):
    aroot, rroot = actual / case, reference / case
    run = json.loads((aroot / REPORT_NAME).read_text(encoding='utf-8'))
    if run.get('integration_status') != 'complete':
        raise ValueError(f'{case}: missing completed integration report')
    if run.get('status') != 'refined':
        raise ValueError(f'{case}: the engine did not run ({run.get("status")}, {run.get("reason")})')
    label_map = run['label_map']
    ai = nib.load(str(aroot / 'combined_labels.nii.gz'))
    ri = nib.load(str(rroot / 'combined_labels.nii.gz'))
    geom = geometry(ai, ri)
    if ai.shape != ri.shape:
        return dict(case=case, passed=False, combined_geometry=geom)
    a = np.asanyarray(ai.dataobj)
    r = np.asanyarray(ri.dataobj)
    if a.dtype.kind not in 'ui' or a.min() < 0 or a.max() > 65535:
        raise ValueError('Actual combined map must contain uint16-range integer IDs')
    # ShapeKit IDs back to the engine's 1 to 24, other organs to background
    lookup = np.zeros(65536, dtype=np.uint8)
    for label in range(1, 25):
        lookup[int(label_map[str(label)])] = label
    normalized = lookup[a]
    changed = int(np.count_nonzero(normalized != r))
    del normalized
    rows = []
    for label, name in enumerate(NAMES, 1):
        am = nib.load(str(aroot / actual_subfolder / (name + '.nii.gz')))
        rm = nib.load(str(rroot / 'segmentations' / (name + '.nii.gz')))
        g = geometry(am, rm)
        ad, rd = np.asanyarray(am.dataobj), np.asanyarray(rm.dataobj)
        same_shape = ad.shape == rd.shape == a.shape
        mismatch = int(np.count_nonzero(ad != rd)) if same_shape else None
        binary = bool(np.all((ad == 0) | (ad == 1)) and np.all((rd == 0) | (rd == 1)))
        consistent = same_shape and bool(np.array_equal(ad > 0, a == int(label_map[str(label)])))
        passed = all(g.values()) and mismatch == 0 and binary and consistent
        rows.append(dict(name=name, passed=passed, geometry=g, changed_voxels=mismatch,
                         binary=binary, actual_combined_consistent=consistent))
        del ad, rd
        print(f'  {case}/{name}: {"PASS" if passed else "FAIL"}'
              + ('' if passed else f' ({mismatch} voxels differ)'), flush=True)
    passed = all(geom.values()) and changed == 0 and all(row['passed'] for row in rows)
    print(f'{case}: {"PASS" if passed else "FAIL"}, {changed} combined-map voxels differ', flush=True)
    return dict(case=case, passed=passed, combined_geometry=geom, changed_combined_voxels=changed,
                rule_R1=run.get('rule_R1'), masks=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual', type=Path, required=True, help='ShapeKit output folder')
    parser.add_argument('--reference', type=Path, required=True,
                        help='output folder of the standalone engine run')
    parser.add_argument('--case', action='append', required=True)
    parser.add_argument('--actual-subfolder', default='segmentations',
                        help='Actual mask subfolder, matching config.yaml subfolder_name')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    report = dict(dsc=None, purpose='Regression equivalence, NOT ground-truth accuracy',
                  actual=str(args.actual.resolve()), reference=str(args.reference.resolve()),
                  actual_subfolder=args.actual_subfolder, cases=[])
    for case in args.case:
        try:
            report['cases'].append(compare_case(args.actual, args.reference, case, args.actual_subfolder))
        except Exception as exc:
            report['cases'].append(dict(case=case, passed=False, error=str(exc)))
            print(f'{case}: ERROR {exc}', flush=True)
    report['passed'] = all(c['passed'] for c in report['cases'])
    if args.report:
        if args.report.exists():
            parser.error('Report already exists; choose a new path')
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('PASS: identical masks and geometry' if report['passed'] else 'FAIL: inspect report')
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
