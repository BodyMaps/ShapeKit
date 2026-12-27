"""Compare ShapeKit-Ziyang output with the original 1..24 warm-up results."""

import argparse
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import vertebrae_ziyang_engine as engine
from utils.vertebrae_ziyang import VERTEBRA_NAMES, check_grid, slabs


def verify_case(reference, output, class_map):
    expected, _, affine = engine.load_volume(reference/'combined_labels.nii.gz')
    actual, _, actual_affine = engine.load_volume(output/'combined_labels.nii.gz')
    check_grid(actual, actual_affine, expected.shape, affine, output)
    name_to_id = {name: i for i, name in class_map.items()}
    lut = np.array([0] + [name_to_id[name] for name in VERTEBRA_NAMES], dtype=np.uint8)
    if not np.issubdtype(expected.dtype, np.integer) or expected.min() < 0 or expected.max() > 24:
        raise ValueError(f'{reference}: expected 1..24 warm-up labels')
    for s in slabs(expected.shape):
        if not np.array_equal(actual[s], lut[expected[s]]):
            raise AssertionError(f'Combined map differs: {output}, {s[2]}')
    del actual
    for k, name in enumerate(VERTEBRA_NAMES, 1):
        path = output/'segmentations'/f'{name}.nii.gz'
        mask, _, mask_affine = engine.load_volume(path)
        check_grid(mask, mask_affine, expected.shape, affine, path)
        for s in slabs(expected.shape):
            if not np.array_equal(mask[s], expected[s] == k):
                raise AssertionError(f'Mask differs: {path}, {s[2]}')
        del mask
    print(f'{output.name}: combined labels and all 24 masks match exactly.', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--config', default=Path(__file__).resolve().parents[1]/'config.yaml', type=Path)
    args = p.parse_args()
    class_map = {int(k): v for k, v in yaml.safe_load(args.config.read_text())['class_map'].items()}
    cases = sorted(x.name for x in args.reference.iterdir()
                   if (x/'combined_labels.nii.gz').is_file())
    output_cases = {x.name for x in args.output.iterdir() if x.is_dir() and not x.name.startswith('.')}
    if not cases or set(cases) != output_cases:
        raise ValueError('Reference and output case sets differ')
    for case in cases:
        verify_case(args.reference/case, args.output/case, class_map)
    print(f'Passed: {len(cases)} cases, {24*len(cases)} binary masks.', flush=True)


if __name__ == '__main__':
    main()
