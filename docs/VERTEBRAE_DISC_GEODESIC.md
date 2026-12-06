# CT disc alignment and directed geodesic propagation

Select `shapekit_disc_geodesic` to refine a set of vertebra masks in calibrated CT space. This CPU engine uses ShapeKit's case pool. The default engine remains `shapekit_songlin`.

## Run

From the repository root, install the runtime imports for this entry point in an isolated environment and run a small batch first.

```bash
python -m pip install numpy scipy nibabel connected-components-3d scikit-image matplotlib PyYAML tqdm threadpoolctl
python main.py --input_folder prediction_root --ct_root ct_root --output_folder refined_root --vertebrae_engine shapekit_disc_geodesic --vertebrae_only --cpu_count 1
```

For configuration-based selection set `vertebrae_engine: shapekit_disc_geodesic`, `target_organs: [vertebrae]` and optionally `ct_root` in config.yaml. Use repeated `--case CASE_ID` or a CSV with an `Inference ID` column to select cases. Use a fresh, disjoint output root. To retry failed cases, select their IDs with `--case`. Existing output cases are protected. The strict entry point rejects `--continue_prediction`.

## Case contract

- Supply one binary NIfTI per available level under `prediction_root/CASE_ID/segmentations/vertebrae_LEVEL.nii.gz`. The configured subfolder name applies. The individual masks are authoritative. A combined prediction alone does not supply vertebra masks.
- CT lookup tries `prediction_root/CASE_ID/ct.nii.gz` first, then `ct_root/CASE_ID/ct.nii.gz`. Supply finite Hounsfield units. The caller is responsible for calibration.
- CT and all masks must share a 3D shape, affine and positive spacing. Supported orientations are RAS and LAS with orthogonal axes. The LAS conversion reverses the first array axis and reverses it back after refinement. There is no interpolation. Input masks must be binary and mutually exclusive.
- Keep all 24 vertebra names in the class map with unique positive integer IDs up to 65535. The engine uses anatomical order L5 through C1 internally. The default combined output maps these to 26 through 49. Compare to other encodings by name.
- Each output case contains 24 binary masks, `combined_labels.nii.gz` and `disc_geodesic.json`. The report includes missing masks, class mapping, worker PID, processing seconds and either refinement details or a skip reason. Plane coordinates use the cropped RAS grid. Each input mask supplies its own qform and sform. The first available vertebra mask supplies geometry for new masks and combined labels, with CT as the empty-case reference.
- Other binary organ files pass through byte-for-byte. Only configured organs enter the combined map. The engine rejects conflicts with other organs, including overlap after a bridge. Multi-organ cleanup runs separately.
- A missing mask becomes an empty output for that level. An existing empty segmentation directory produces empty vertebra masks. A missing directory, absent CT or malformed input fails the case. Workers continue with other cases and the CLI reports failed IDs with a nonzero exit.
- A worker writes under `OUTPUT/.incomplete` before publishing a complete case by directory rename. A hard interruption can leave temporary directories there. Use a filesystem with atomic same-volume renames.

## Method and limits

1. Estimate a thoracolumbar centerline from mask thickness and sample the CT intensity profile. Preserve the input on fewer than three thoracolumbar levels, internal gaps, weak centerline support, insufficient anchors or absent supported valleys.
2. Detect contiguous conflicts at high-density label interfaces. Dynamic programming aligns candidate disc valleys between anchors using intensity, prominence and inter-disc spacing. When a sequence fails, individually supported pairs remain eligible for local correction.
3. Fit oblique disc planes to partition bodies. Propagate labels from core seeds across the foreground using directed six-neighbor shortest paths. Low CT intensity raises edge cost. A posterior upward penalty discourages crossing into adjacent sloping processes. Distances are evaluated one source at a time.
4. Reassign supported remote fragments, remove small low-density specks and bridge short gaps with CT evidence. Restore the original labels if the set of observed levels changes.

Incorrect anchor numbering, transitional anatomy, fusion, deformity and close facet contacts can mislead the method. Review oblique scans and large relabeling regions. Reproduction on two development cases measures implementation agreement. Additional annotated cases are needed to estimate accuracy.

## Batch sizing and tests

This engine defaults to one worker. Increase `--cpu_count` according to available RAM and measured peak usage on representative scans. The worker limits supported numerical thread pools to one thread. Each worker holds full-resolution labels and a CT crop, and creates sparse graphs for conflicted spans. Peak usage depends on foreground size, spacing and crop extent. Allow headroom for CT decoding and concurrent writes.

```bash
python -m unittest discover -s tests -p test_vertebrae_disc_geodesic.py
python -m pytest -q tests
```

The full suite additionally requires pytest. The synthetic tests include known-label recovery, missing anatomy, invalid geometry, organ preservation, failure isolation and publication retry.
