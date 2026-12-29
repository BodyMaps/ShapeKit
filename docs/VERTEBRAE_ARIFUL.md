# ShapeKit-Ariful: safety-gated vertebrae renumbering and clean-up

`shapekit_ariful` is an optional vertebrae engine. It wraps the post-processing
script that was written for the SuPreM vertebrae warm-up so that it can run
inside ShapeKit at scale. The default engine, `shapekit_songlin`, is not
changed.

| File | Role |
| --- | --- |
| `utils/vertebrae_ariful_engine.py` | The warm-up script `postprocessing_vertebrae.py`, byte for byte (SHA256 `0653413c3ed9ed2ee295521a5bf8a68e4f3f233ed033c84673dac881b4cb1484`). A test checks the hash, and every report records it |
| `utils/vertebrae_ariful.py` | Reads the 24 vertebra masks of a case, calls the engine in memory, writes the case in ShapeKit's layout |
| `tools/verify_vertebrae_ariful.py` | Runs the engine directly on the same input and compares it with what ShapeKit wrote |
| `tests/test_vertebrae_ariful.py` | Synthetic-spine tests of the engine behaviour, the output contract, rejected input and `main.py` |

The entry point has the same calling convention as the other strict vertebrae
engines (`process_case(input, output, ct, class_map, subfolder_name=...)`), so
`main.py` treats it like them. It shares no code with them.

## The problems it targets

1. **Loose blobs.** Small pieces of a vertebra label far from the spine, for
   example a "C1" speck in the pelvis.
2. **Wrong level numbers.** The model sometimes skips or repeats a number over
   a few levels and then catches up, or mixes two numbers inside one body.
   Every level in that stretch then scores close to zero even though the bone
   was found.
3. **Cut-off pieces.** Part of a label that is not connected to the rest of
   that vertebra, usually a piece of the neighbour that got the wrong number.

## What the engine does

All sizes are in millimetres, so the steps work on any voxel spacing. The
engine works on the 24 vertebra labels, L5 (1) to C1 (24), inside the bounding
box of the spine. It needs no training and no CT.

1. **`remove_islands`.** A connected piece of the spine mask that touches no
   other vertebra label and is smaller than 1000 mm³ is deleted. The smallest
   vertebra, C1, is about 10 cm³, so such a piece cannot be a whole vertebra.
2. **`relabel_levels`.** The union mask is eroded with a 4.5 mm ball so that
   neighbouring vertebrae come apart at the discs and joints. The pieces at
   the front of the spine are the vertebral bodies (posterior elements lie
   more than 20 mm behind them); pieces at the same height form one level.
   Going up the spine, each body must be the next vertebra, so the engine tries
   every start label and keeps the sequence that agrees most with the model's
   own votes. Only bodies that disagree with that sequence, or that carry two
   labels, are rewritten, and the rest of each affected vertebra (lamina,
   spinous process) follows its body by geodesic growth through the mask.
   **Safety gate:** the step does nothing unless there are at least 5 bodies,
   the spacing between bodies is regular (0.5 to 1.6 times the local median),
   no body looks like two bodies merged, and the chosen sequence agrees with
   the model on at least 75% of the bodies. A skip is always logged with the
   reason.
3. **`merge_fragments`.** For each label the largest connected part is the
   vertebra. Any other part goes to the neighbouring label it touches most; a
   small part that touches nothing (under 1000 mm³) is deleted, and a large
   isolated part is kept and logged, because it can be real bone (for example
   a C1 arch split in two).

## Running it

Install into a separate environment (tested with Python 3.13). No GPU, Torch
or MONAI is needed.

```console
python -m pip install -r requirements-vertebrae-ariful.txt pytest
python -m pytest tests/test_vertebrae_ariful.py -q
```

Give it the model predictions:

```text
predictions/CASE/segmentations/vertebrae_L5.nii.gz
...                                       (through vertebrae_C1.nii.gz)
```

The masks must be binary, 3D, on one grid and must not overlap. A missing mask
counts as empty and is listed in the report. A `combined_labels.nii.gz` in the
input is not read. No resampling is done. The engine uses the affine (RAS
world: +y anterior, +z superior), so any axis-aligned orientation works; a test
flips the x axis, and the demo scans are LAS.

```console
python main.py --vertebrae_engine shapekit_ariful --vertebrae_only --input_folder /data/predictions --output_folder /data/results --cpu_count 1 --log_folder /data/logs
```

Use a new output folder, and do not combine it with `--continue_prediction`.
Repeat `--case CASE` to select cases. A CT is not needed; if one is found
(`<case>/ct.nii.gz` or under `ct_root`), the report only records whether it is
on the mask grid. It never changes the result.

## What you get

For each case, a new folder `results/CASE` with:

- `segmentations/`: the 24 refined vertebra masks (empty ones included), plus
  every other file of the input segmentation folder, copied byte for byte.
- `combined_labels.nii.gz` in ShapeKit's `class_map` IDs (L5 = 26 to C1 = 49),
  not the engine's 1 to 24. Where masks overlap the higher ID wins.
- `vertebrae_ariful_report.json`: status, every action the engine logged, the
  connected parts per label before and after, the number of vertebra voxels
  that changed, the missing input masks, the CT check, the label map, the
  runtime and the engine's SHA256.

Grid, qform and sform are copied from the first vertebra mask. A case is
written to `results/CASE.partial` and renamed when all files are on disk, and
that folder is removed if anything fails, so a crash leaves no half-written
case.

| Situation | Result |
| --- | --- |
| No vertebra voxels, or the engine raises an error | The case is **passed through**: the input segmentation files are copied unchanged, the report says `passed_through` with the reason. A batch never loses a case |
| Bodies do not form a clean chain | Renumbering is skipped and the reason is logged; the other steps run |
| Masks on different grids, values other than 0 and 1, overlapping masks; an output or `.partial` folder that already exists; a `class_map` without all 24 vertebrae | An error. The batch continues with the other cases and exits with a nonzero code |

## Accuracy, and what is not known

On the two AbdomenAtlas demo scans (`BDMAP_00000006`, `BDMAP_00000031`) the
refined masks were scored by Prof. Zhou's lab for the warm-up at **92.7% mean
DSC** over the 24 levels. Seven levels are under 90%: L2 (89.0%), L1
(79.6%), T12 (84.9%), T10 (88.4%), T9 (87.3%), T7 (86.7%) and T6 (88.7%).

What the numbers do not show:

- It is two scans, and the thresholds were chosen while working on them, so
  92.7% is not a held-out result.
- The DSC of the raw model output was not computed, so the gain of the
  post-processing alone is not known.
- Renumbering was skipped on `BDMAP_00000006` (irregular body spacing; the
  slices are 2.5 mm thick, and the 4.5 mm erosion is meant for slices under
  about 1.5 mm).
- When renumbering is skipped, a whole vertebra that carries a wrong number
  and is not connected to the vertebra of that number is a "cut-off piece" for
  step 3 and joins the neighbour it touches most. The tests cover the safe
  case (a whole vertebra connected to its namesake stays as it is).

## Time and memory

Measured on a 2-core cloud machine, one worker, one case per run, on the demo
scans (input: the warm-up output, see below).

| Case | Grid | Time | Peak RAM |
| --- | --- | --- | --- |
| `BDMAP_00000006` | 512 × 512 × 391, 2.5 mm slices | 48 s | 0.55 GB |
| `BDMAP_00000031` | 512 × 512 × 1394, 0.7 mm slices | 296 s | 1.6 GB |

Most of the time goes to the erosion and the connected-component passes on the
full-resolution spine box. Set `--cpu_count` to the free RAM divided by the
peak of your largest scan.

## Checking the integration

```console
python main.py --vertebrae_engine shapekit_ariful --vertebrae_only --input_folder /data/predictions --output_folder /data/results --cpu_count 1
python tools/verify_vertebrae_ariful.py --input /data/predictions --actual /data/results --case CASE_1 --case CASE_2
```

The checker runs the engine directly on the same input masks, compares the 24
masks and the combined map voxel for voxel and checks the grid and the engine
hash recorded in the report. It exits nonzero on any difference. It does not
compare with ground truth.

**Record, December 2026.** All tests in `tests/` pass in an environment built
from `requirements-vertebrae-ariful.txt`. The raw SuPreM predictions of the demo
scans were not available for this run, so both demo scans were run through
`main.py` using the warm-up output (the masks that were scored) as input. The
checker reported no difference from the engine for either case, and the engine
changed 0 voxels on both: it is stable on its own output, and ShapeKit
reproduces the scored masks exactly. This shows that ShapeKit runs the script
unchanged on these two cases. It does not show that the script works on other
scanners, models or diseases.
