# SpineRefine-QC (shapekit_sanghati)
An optional, geometry-only vertebra engine for ShapeKit. The evaluated standalone
algorithm is retained byte-for-byte in `utils/vertebrae_sanghati_engine.py`
(SHA-256: `f8e3324a50263d4ba5b7138df7f0f6388229405e1a41f3b3558d94f519aa10ef`).
The adapter works from 24 binary vertebral masks; CT is not required.

## Method
The engine identifies vertebral body cores using physical-distance erosion,
assigns thoracolumbar levels in anatomical order by maximizing label agreement,
and uses pedicle connectivity to assign posterior elements. It removes only
small isolated or distant fragments and records uncertain decisions. Cervical
levels receive fragment cleanup only. It does not expand the foreground.

## Run
From the repository root, using a CPU environment with the dependencies in
`requirements-vertebrae-sanghati.txt`:
```bash
python main.py --input_folder /path/to/input --output_folder /path/to/new-output \
  --vertebrae_engine shapekit_sanghati --vertebrae_only --cpu_count 1
```
Each input case contains 24 `segmentations/vertebrae_*.nii.gz` masks on one
native grid. An optional combined map supplies geometry only. The adapter uses
ShapeKit's class map for output IDs, validates input masks, preserves spatial
metadata, writes all 24 masks and a combined map plus a per-case JSON edit report.
Valid empty inputs are emitted unchanged. Invalid inputs and engine failures
raise an error, rather than silently reporting a successful correction. Existing
outputs are not overwritten. Start with one worker until peak RAM is measured.

## Evidence and limitations
The lab reported 94.3% average DSC for the submitted warm-up masks. The method
was developed and tuned on the two demo scans; this is not held-out evaluation.
Cervical naming errors and uncertain detached fragments can remain. The algorithm
does not use CT to distinguish true pathology from segmentation error. Its
clinical accuracy or safety at large scale is not established.

## Integration validation

- Upstream commit: 7f2f32d21dfb470a8a1c38cb0e3a95be7f0a2502
- Adapter tests: 11 passed.
- Full regression suite: 127 tests and 10 subtests passed.
- Binary mask equivalence: 48/48, zero differing voxels.
- Combined label maps: semantically equivalent.
- Native spatial geometry: preserved.
- Total relabelled voxels: 380,254.
- Total removed voxels: 903.
- CPU workers: 1.
- BDMAP_00000006 processing time: 102.26 seconds.
- BDMAP_00000031 processing time: 754.56 seconds.

The integrated engine reproduces the submitted warm-up
masks that received a laboratory-reported average DSC
of 94.3%.

This is an integration and reproducibility assessment
on two demo scans, not independent clinical validation
or a large-scale performance benchmark.
