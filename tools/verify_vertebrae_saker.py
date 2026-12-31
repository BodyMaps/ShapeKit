"""Check that a shapekit_saker run gives the same masks as the standalone engine.

First run the engine on its own (it is a normal command-line script):

    python utils/vertebrae_saker_engine.py --pred_dir PRED --ct_dir CT --out_dir STANDALONE
    python tools/verify_vertebrae_saker.py OUTPUT STANDALONE

Every vertebra mask and the combined map of every case in STANDALONE are compared voxel by
voxel, with shape and affine. This tests the integration, not the accuracy of the masks.
"""
import argparse
import json
import os
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import vertebrae_saker as adapter  # noqa: E402


def check_case(output, standalone, subfolder="segmentations"):
    """All differences found in one case, as a list of sentences."""
    with open(os.path.join(output, adapter.REPORT_NAME), encoding="utf-8") as f:
        report = json.load(f)
    found = []
    if report["engine_sha256"] != adapter.engine_sha256():
        found.append("the run used another version of the engine")

    expected = nib.load(os.path.join(standalone, "combined_labels.nii.gz"))
    combined = nib.load(os.path.join(output, "combined_labels.nii.gz"))
    if not adapter.same_grid(combined, expected):
        return found + ["combined_labels: shape or affine differs"]
    labels, ids = np.asarray(expected.dataobj), np.asarray(combined.dataobj)
    for name, label in adapter.LEVELS.items():
        want = labels == label
        if not np.array_equal(ids == report["label_map"][name], want):
            found.append(f"{name}: combined_labels differs")
        for folder in (os.path.join(output, subfolder), os.path.join(standalone, "segmentations")):
            path = os.path.join(folder, f"{name}.nii.gz")
            if not os.path.isfile(path):
                found.append(f"{path}: missing")
                continue
            img = nib.load(path)
            if not adapter.same_grid(img, expected):
                found.append(f"{path}: shape or affine differs")
            elif not np.array_equal(np.asarray(img.dataobj), want):
                found.append(f"{path}: voxels differ")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", help="output folder of main.py")
    parser.add_argument("standalone", help="output folder of the standalone engine")
    parser.add_argument("--subfolder", default="segmentations", help="subfolder_name in config.yaml")
    args = parser.parse_args()
    cases = sorted(c for c in os.listdir(args.standalone)
                   if os.path.isfile(os.path.join(args.standalone, c, "combined_labels.nii.gz")))
    if not cases:
        parser.error("no <case>/combined_labels.nii.gz in the standalone folder")
    bad = 0
    for case in cases:
        try:
            found = check_case(os.path.join(args.output, case),
                               os.path.join(args.standalone, case), args.subfolder)
        except FileNotFoundError as err:
            found = [f"not found: {err.filename}"]
        bad += bool(found)
        print(f"{case}: {'identical' if not found else 'DIFFERENT'}")
        for line in found:
            print(f"   {line}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
