# Nine-rule vertebrae clean-up (ShapeKit-Ammar)

`shapekit_ammar` runs the clean-up written for step 4 of the SuPreM vertebrae
warm-up (`SuPreM/direct_inference/vertebrae.md`) on ShapeKit's input layout.
It does **not** replace the default `shapekit_songlin` engine.
`utils/vertebrae_ammar_engine.py` is the standalone script
`postprocessing_vertebrae.py`, copied without changes
(SHA256 `322da8a1c9912e38058b778302e814d6cc10541418ad76b0e45b9011112b1a09`).
`utils/vertebrae_ammar.py` only reads and writes files.

## What it fixes

The engine works on the 24 vertebra labels, L5 (1) to C1 (24), with no
training. Each rule fixes one kind of mistake, so every change in a case
report can be traced to a reason. The rule numbers are historical. R8, R9 and
R7 run after R6, in that order.

| Rule | Mistake | What the rule does |
| --- | --- | --- |
| R1 | Mask on air or fat | Removes mask voxels below -100 HU. Needs the CT, skipped without it |
| R2 | Loose pieces, a label used twice | Splits every label into connected pieces. The biggest is a vertebra, and so is a second piece at least half its size at another level. The rest are fragments |
| R3 | Pieces off the spine | Deletes a vertebra-sized piece more than 35 mm from the spine line. A small piece with a unique label in the right place is kept, since it can be a collapsed vertebra or one cut by the scan edge |
| R4 | Fragments | A fragment level with its own vertebra and within 10 mm goes back to it. Any other fragment joins the vertebra it touches most (within 3 mm). A fragment that touches nothing keeps its label if a vertebra with that label is within 10 mm, and is deleted otherwise |
| R5 | One bone with two labels | Merges two neighbouring pieces with a large flat contact that together are no taller than one vertebra, only when one of the two labels is also used elsewhere |
| R6 | Labels out of order | Dynamic programming over the vertebrae from head to feet keeps as many of the model's labels as possible while the labels drop level by level |
| R8 | Size jumps | Undoes an R4 move when it made neighbouring vertebra sizes less even |
| R9 | A stretch shifted by one level | Discs show up as dips in the mask area of a band at the front of the spine. Where at least five bodies in a row look normal they must carry consecutive labels, and the bodies that disagree with the best consecutive labelling are relabelled, with the processes behind them. Undone if sizes get less even or more than half of the vertebra voxels would change |
| R7 | Holes | Fills holes fully enclosed in a vertebra. The spinal canal is open at both ends and is never filled |

R9 does nothing on a fused or very oblique spine, or with fewer than five
clean bodies in a row.

## Results and their limits

On the two AbdomenAtlas demo scans, the cleaned masks scored 93.0% mean DSC
over the 24 vertebrae on the lab's ground truth (computed by Prof. Zongwei
Zhou for the warm-up). Every level below 90% lies between T6 and L1, and T7 is
the weakest at 81.6%. Run through ShapeKit with the CTs, the engine reproduces
those scored masks voxel for voxel.

This is two scans, not a validation on a new dataset. Without the DSC of the
raw model output on the same scans, it also does not show how much the engine
adds. On `BDMAP_00000031` the engine changed every level from L2 to T5, so the
DSC there scores the engine and the model together.

The table shows what the engine changed on the demo scans, run without the CTs.

| Case | Grid | Vertebra voxels changed | Main changes |
| --- | --- | --- | --- |
| `BDMAP_00000006` | 512 × 512 × 391, 2.5 mm slices | 720 (0.16%) | 21 loose pieces down to 4, 2 hole voxels |
| `BDMAP_00000031` | 512 × 512 × 1394, 0.7 mm slices | 344,487 (23.7%) | R9 relabelled L1, T12, T11 and T9 and cleaned mixed labels on L2, T10 and T8, 98 loose pieces down to 43 |

## Installation

Install into a separate Python environment (tested with Python 3.13).

```console
python -m pip install -r requirements-vertebrae-ammar.txt
python -m pip install pytest
python -m pytest tests/test_vertebrae_ammar.py -q
```

No GPU, Torch or MONAI is needed. Run commands from the repository root,
because `main.py` loads `config.yaml` there.

## Input and command

Use the **original predictions**, not refined outputs, in this layout.

```text
predictions/CASE/segmentations/vertebrae_L5.nii.gz
predictions/CASE/segmentations/vertebrae_L4.nii.gz
... (through C1)
predictions/CASE/ct.nii.gz          optional, or ct_root/CASE/ct.nii.gz
```

Masks must be binary, nonoverlapping 3D NIfTI files on one grid. A missing
mask is treated as empty and listed in the case report. The CT is optional and
only used by R1. It must be in HU and on the same grid as the masks. No
resampling or reorientation is done. Axis-aligned scans are supported in any
orientation (tested on RAS, LAS and LPS), and R9 skips oblique scans.

```console
python main.py --vertebrae_engine shapekit_ammar --vertebrae_only --input_folder /data/predictions --ct_root /data/ct_root --output_folder /data/new_ammar_results --cpu_count 1 --log_folder /data/ammar_logs
```

`--ct_root` can be left out. Repeat `--case CASE` to run selected cases only.

## Odd cases

| Case | What happens |
| --- | --- |
| No vertebra voxels | Passed through unchanged, status `passed_through` |
| The engine raises an error | Passed through unchanged, status `passed_through`, error in the report and the log |
| No CT, or a CT on another grid | Only R1 is skipped, noted in `rule_R1` |
| A partial spine | Runs. R9 needs five clean bodies in a row and leaves shorter stretches alone |
| A vertebra cut by the scan edge | Keeps its level |
| Masks on different grids, nonbinary or overlapping masks, an existing output folder | An error, as in `shapekit_hao` and `shapekit_ct_refinement`. The batch goes on with the other cases and exits nonzero |

Passing a case through keeps the model's own masks in the output, so a batch
never loses a case. This lists those cases.

```console
grep -l '"status": "passed_through"' /data/new_ammar_results/*/vertebrae_ammar_report.json
```

## Outputs

- All 24 binary vertebra masks, including empty ones.
- Other files in the segmentation folder, copied byte for byte.
- `combined_labels.nii.gz` in ShapeKit's `class_map` IDs (normally L5 = 26 to
  C1 = 49), **not** the engine's 1 to 24. Overlaps go to the higher ID.
- `vertebrae_ammar_report.json` with the status, what R1 did, the engine's own
  counts for every rule and the bodies R9 relabelled, the parameters, missing
  input masks, the label map, runtime and the engine's SHA256.
- Grid, qform and sform come from the first vertebra mask of the case.
- Output folders must be new and outside the input. A case is written to a
  staging folder and renamed when all writes are done. A failed write stays
  under `.incomplete`. Do not use `--continue_prediction`.

## Time and memory

Measured on a 2-core cloud machine with one worker, without the CTs.

| Case | Voxels | Engine on its own | Through ShapeKit | Peak RAM |
| --- | --- | --- | --- | --- |
| `BDMAP_00000006` | 102 M | 27 s | 41 s | 1.3 GB |
| `BDMAP_00000031` | 365 M | 144 s | 163 s | 4.1 GB |

With the CTs, the same runs through ShapeKit took 55 s and 197 s, with a peak
of 1.3 GB and 4.3 GB. ShapeKit adds the time to read and check the 24 masks and
to write the outputs, but no memory. The peak comes from the engine working on
the full grid, so a whole-spine scan at 0.7 mm needs about 4 to 5 GB per worker. For
such scans, set `--cpu_count` to the free RAM divided by 5 GB. Cropping each
case to the spine before the engine runs would cut the peak. It is left out
here because it needs its own regression check.

## Regression check before changing the engine or the adapter

Run the engine on its own, run ShapeKit on the same predictions, then compare
all 24 masks and the combined map voxel for voxel, with geometry, qform and
sform.

```console
python utils/vertebrae_ammar_engine.py --pred_root /data/predictions --out_root /data/standalone_results --report /data/standalone_report.csv
python main.py --vertebrae_engine shapekit_ammar --vertebrae_only --input_folder /data/predictions --output_folder /data/new_ammar_results --cpu_count 1
python tools/verify_vertebrae_ammar.py --actual /data/new_ammar_results --reference /data/standalone_results --case CASE --report /data/ammar_equivalence.json
```

Give both runs the same CTs (`--ct_root` for both, or for neither). Repeat
`--case` for more cases. The checker exits nonzero on any difference and
reports `dsc: null`, because it compares with the standalone output and not
with ground truth.

### Local regression record (December 2026)

- The 31 tests in `tests/test_vertebrae_ammar.py` pass, and so do the other
  58 tests in `tests/`, in the environment of `requirements-vertebrae-ammar.txt`
  (Python 3.13).
- Without the CTs (2026-12-08), both demo cases ran through `main.py` with
  this engine and one worker. For each case, all 24 masks matched the standalone engine's output voxel
  for voxel, with zero combined-map differences after label conversion and the
  same shape, affine, spacing, qform and sform.
- With the CTs (2026-12-09), both cases ran again through `main.py` and
  through the standalone engine, so R1 was on. R1 removed 1 voxel on
  `BDMAP_00000006` and 323 on `BDMAP_00000031`. ShapeKit's output matched the
  standalone output voxel for voxel, and it also matched the masks scored for
  the warm-up (made on Colab with the CTs) on all 24 masks and the combined
  map, with the same geometry, qform and sform. Without the CTs, the output
  differs from those scored masks on 345 of 1,911,224 vertebra voxels.

These checks show that ShapeKit runs the engine unchanged on these two cases.
They do not recompute the DSC, and they do not show that the engine
generalizes to other scanners, models or diseases.
