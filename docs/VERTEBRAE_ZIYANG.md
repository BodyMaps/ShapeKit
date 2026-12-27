# ShapeKit-Ziyang vertebrae refinement

This optional engine integrates the SuPreM vertebrae warm-up script without changing its refinement logic. It uses the aligned CT to clean disconnected fragments, correct adjacent-level label errors, and repair small holes or boundaries. It does not alter the default ShapeKit engine.

## Install

From the repository root:

```bash
pip install -r requirements-vertebrae-ziyang.txt
```

This engine is CPU-only. Start with `--cpu_count 1` for large, high-resolution CTs. The other ShapeKit engines still require their original dependencies.

## Run

Use the original predictions, not the already post-processed masks. With the SuPreM warm-up layout:

```text
RawPredict/
  CASE_ID/
    combined_labels.nii.gz
CT_ROOT/
  CASE_ID/
    ct.nii.gz
```

```bash
python main.py --input_folder RawPredict --output_folder Refined --ct_root CT_ROOT --vertebrae_engine shapekit_ziyang --vertebrae_only --vertebrae_input_labels warmup --cpu_count 1
```

If the CT already exists in each input case directory, `--ct_root` is unnecessary. A case can instead contain `segmentations/vertebrae_*.nii.gz` (named binary masks). These take priority over the combined map. Missing individual vertebra masks are treated as empty, and all 24 output masks are saved. Overlapping vertebra masks are rejected.

For a combined-only ShapeKit map, omit `--vertebrae_input_labels warmup`. ShapeKit uses IDs 26–49, whereas SuPreM warm-up predictions use 1–24. A scheme must be selected correctly; the adapter does not guess. Other known organ labels in the ShapeKit map are preserved. When named masks are provided, unrelated masks are copied unchanged.

The CT must match the segmentation in shape and affine. This engine does not resample, overwrite input files, or silently fall back to another algorithm. Use a new output directory and do not use `--continue_prediction`.

## Output

Each case includes:

- `combined_labels.nii.gz` using the configured ShapeKit class map;
- `segmentations/vertebrae_*.nii.gz`: 24 binary masks, including empty masks;
- `vertebrae_ziyang_report.json`: component corrections, label map, and runtime.

## Check

Run the small synthetic tests:

```bash
python -m unittest discover -s tests -p test_vertebrae_ziyang.py -v
```

To compare the new backend with the original warm-up output (the reference must use 1–24 labels):

```bash
python tools/verify_vertebrae_ziyang.py --reference AbdomenAtlasDemoPredict --output Refined
```

This checks geometry, the remapped combined volume and all 24 binary masks per case. It is a regression check, not a ground-truth accuracy evaluation.

## Limitations

The engine requires aligned CT intensities in HU and depends on the model's initial masks. Thoracolumbar renumbering only runs when a plausible chain of 17 vertebral body cores is found. It cannot reliably recover entirely missing vertebrae, and unusual anatomy or severe segmentation errors can violate its assumptions. The optional NIfTI fallback in the submitted script supports the aligned little-endian NIfTI-1 demo data; nibabel is recommended for general use.
