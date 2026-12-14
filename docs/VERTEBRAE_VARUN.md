# ShapeKit-Varun: vertebrae renumbering by body count

`shapekit_varun` is an optional vertebrae engine. It wraps the post-processing
script that was written for step 4 of the SuPreM vertebrae warm-up
(`SuPreM/direct_inference/vertebrae.md`) so that it can run inside ShapeKit.
The default engine, `shapekit_songlin`, is not changed.

| File | Role |
| --- | --- |
| `utils/vertebrae_varun_engine.py` | The warm-up script `postprocessing_vertebrae.py`, byte for byte (SHA256 `dddab1e13bc645fc7c68a362c930c450285dd11ffd0e480939859f3ed45629a4`). A test checks the hash, and every report records it |
| `utils/vertebrae_varun.py` | Reads the 24 vertebra masks of a case, calls the engine in memory, writes the case in ShapeKit's layout |
| `tools/verify_vertebrae_varun.py` | Compares a ShapeKit run with the standalone script's output |
| `tests/test_vertebrae_varun.py` | Synthetic-spine tests of the engine behaviour, the output contract, rejected input, the checker and `main.py` |

The entry point has the same calling convention as the other strict vertebrae
engines (`process_case(input, output, ct, class_map, subfolder_name=...)`), so
`main.py` treats it like them. It shares no code with them.

## The problem it targets

The vertebrae model gives each vertebra its own number, and on a long scan it
can be off by one level over a stretch of the spine. The labels then repeat or
skip a number there, and every level in the stretch scores close to zero even
though the bones were found. Cleaning loose fragments does not help with that,
because the fragments are not the problem.

## What the engine does

The engine works on the 24 vertebra labels, L5 (1) to C1 (24). It needs no
training and no CT. These steps run in this order.

1. **Count the vertebral bodies and renumber a shifted stretch.** The discs
   show up as dips in the mask area of a band along the front of the spine, so
   the bodies between them can be counted. The engine needs as many bodies as
   there are labels between the lowest and the highest label present. A label
   counts as consistent when its front-band voxels lie mostly (at least 65%,
   and more than in any other body) in the body of its own number. If every
   label is consistent, nothing changes. Otherwise only the labels within one
   level of the inconsistent ones are dealt out again. A label that sits in one
   body moves to that body's number. A label spread over several bodies is cut
   at the discs, and voxels outside every body go to the nearest candidate
   body. If the bodies cannot be counted, this step is skipped.
2. **Clean up loose pieces.** Each label is cut into connected pieces. The
   largest piece is the vertebra. Another piece that touches a neighbouring
   label and is smaller than half of that label's largest piece joins the
   neighbour, and any other piece is deleted.
3. **Split a label that covers two vertebrae.** A label taller than 1.7 times
   the median height of the other labels is cut at the thinnest slice in the
   middle of its height, and one half moves to the neighbouring number if
   exactly one of the two neighbours is unused. Otherwise the case is only
   logged as needing a human check.
4. **Clean up loose pieces again**, now that labels have moved.
5. **Fill holes.** A background hole fully enclosed by one label, up to
   2000 mm³, takes that label. The spinal canal runs through the vertebra and
   is not enclosed.

The engine can also re-deal labels by height when the order is wrong
(`fix_order`). It is off by default, was not used for the results below, and
`main.py` does not expose it. Call `process_case(..., fix_order=True)` to use it.

## Running it

Install into a separate environment (tested with Python 3.13). No GPU, Torch
or MONAI is needed.

```console
python -m pip install -r requirements-vertebrae-varun.txt pytest
python -m pytest tests/test_vertebrae_varun.py -q
```

Give it the **original model predictions**:

```text
predictions/CASE/segmentations/vertebrae_L5.nii.gz
...                                       (through vertebrae_C1.nii.gz)
```

The masks must be binary, 3D, on one grid and must not overlap. A missing mask
counts as empty and is listed in the report. A `combined_labels.nii.gz` in the
input is not read. No resampling is done. Any axis-aligned orientation works
because the engine reorients internally and returns the masks on the input
grid (the tests flip every axis, and the demo scans are LAS).

```console
python main.py --vertebrae_engine shapekit_varun --vertebrae_only --input_folder /data/predictions --output_folder /data/results --cpu_count 1 --log_folder /data/logs
```

Use a new output folder, and do not combine it with `--continue_prediction`.
Repeat `--case CASE` to select cases.

## What you get

For each case, a new folder `results/CASE` with:

- `segmentations/`: the 24 refined vertebra masks (empty ones included), plus
  every other file of the input segmentation folder, copied byte for byte.
- `combined_labels.nii.gz` in ShapeKit's `class_map` IDs (L5 = 26 to C1 = 49),
  not the engine's 1 to 24. Where masks overlap the higher ID wins.
- `vertebrae_varun_report.json`: status, the component and order counts before
  and after, every action the engine took, the number of voxels that changed,
  the missing input masks, the label map, the runtime and the engine's SHA256.

Grid, qform and sform are copied from the first vertebra mask. A case is
written to `results/CASE.partial` and renamed when all files are on disk, and
that folder is removed if anything fails, so a crash leaves no half-written
case.

| Situation | Result |
| --- | --- |
| No vertebra voxels, or the engine raises an error | The case is **passed through**: the input segmentation files are copied unchanged, the report says `passed_through` with the reason, and no refined vertebra masks are written. A batch never loses a case |
| Bodies cannot be counted | The renumbering is skipped (logged when 10 or more labels lie between the lowest and highest present), the other steps run |
| Masks on different grids, values other than 0 and 1, overlapping masks; an output folder or `.partial` folder that already exists; a `class_map` without all 24 vertebrae | An error. The batch continues with the other cases and exits with a nonzero code |

To list the passed-through cases:

```console
grep -l '"status": "passed_through"' /data/results/*/vertebrae_varun_report.json
```

## Accuracy, and what is not known

On the two AbdomenAtlas demo scans (`BDMAP_00000006`, `BDMAP_00000031`) the
refined masks were scored by Prof. Zhou's lab for the warm-up at **93.2% mean
DSC** over the 24 levels. An earlier version of the script, without step 1,
scored 75.2% on the same scans.

| Level | Without step 1 | With step 1 |
| --- | --- | --- |
| L2 | 92.6% | 90.7% |
| L1 | 19.8% | 85.3% |
| T12 | 6.0% | 89.7% |
| T11 | 0.2% | 92.5% |
| T10 | 36.5% | 89.8% |
| T9 | 1.1% | 86.8% |
| T8 | 45.9% | 87.3% |
| T7 | 73.8% | 86.1% |
| the other 16 levels | 88.8% to 99.0% | same |

Seven levels are still under 90%: L1, T12, T10, T9, T8, T7 and T6. L2 got
slightly worse.

What the numbers do not show:

- It is two scans. Step 1 was written after the per-level scores of these same
  scans were known, so 93.2% is not a held-out result.
- Step 1 ran only on `BDMAP_00000031`. On `BDMAP_00000006` the bodies could not
  be counted and it was skipped.
- The DSC of the raw model output was not computed, so the contribution of the
  clean-up steps alone is not known.
- On `BDMAP_00000031` the final masks still hold 26 connected pieces for 24
  labels: T11 and T10 each keep a second, much smaller piece (about 170
  voxels), and the engine logs both labels as too tall with an ambiguous split
  target.

What the engine changed on the demo scans (from the reports of the run
described below):

| Case | Grid | Vertebra voxels changed | Connected pieces |
| --- | --- | --- | --- |
| `BDMAP_00000006` | 512 × 512 × 391, 2.5 mm slices | 944 (0.2%) | 45 → 24 |
| `BDMAP_00000031` | 512 × 512 × 1394, 0.7 mm slices | 375,178 (25.8%) | 122 → 26 |

## Time and memory

Measured on a 2-core cloud machine, one worker, one case per run.

| Case | Voxels | Time | Peak RAM |
| --- | --- | --- | --- |
| `BDMAP_00000006` | 102 M | 58 s | 0.6 GB |
| `BDMAP_00000031` | 365 M | 468 s | 1.9 GB |

Memory grows with the number of voxels, because the label volume and a few
copies of it are held. Set `--cpu_count` to the free RAM divided by the peak of
your largest scan.

## Checking the integration

The standalone script reads `<case>/combined_labels.nii.gz` in the engine's 1 to
24 encoding, which SuPreM's inference writes next to the masks. Run it and
ShapeKit on the same predictions, then compare:

```console
python utils/vertebrae_varun_engine.py --input /data/predictions --output /data/standalone
python main.py --vertebrae_engine shapekit_varun --vertebrae_only --input_folder /data/predictions --output_folder /data/results --cpu_count 1
python tools/verify_vertebrae_varun.py --actual /data/results --reference /data/standalone --case CASE_1 --case CASE_2
```

The checker compares the combined map and the 24 masks voxel for voxel,
compares the header geometry (shape, affine, spacing, qform, sform) and checks
the engine hash recorded in the report. It exits nonzero on any difference. It
does not compare with ground truth.

**Record, December 2026.** The tests pass in a fresh environment built from
`requirements-vertebrae-varun.txt`, and so do the rest of the tests in `tests/`.
Both demo scans were run through `main.py` and through the standalone script,
and the checker reported no difference for either. The masks also matched, voxel
for voxel, the masks that were scored for the warm-up. This shows that ShapeKit
runs the script unchanged on these two cases. It does not show that the script
works on other scanners, models or diseases.
