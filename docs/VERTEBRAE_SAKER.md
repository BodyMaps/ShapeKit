# ShapeKit-Saker: joint vertebra numbering

`shapekit_saker` is an opt-in vertebrae engine. It finds the vertebral bodies and the discs on
the CT, chooses the one consecutive numbering that fits the whole visible spine best, and gives
every bone a single name. There is no training and no case-specific value. The default engine
does not change.

- `utils/vertebrae_saker_engine.py`: the standalone script of the SuPreM vertebrae warm-up,
  unchanged (SHA256 `62cd80f0a730146ec90f157eb2033a3f31a09d6c50d02a5cc9e2b3b3b368726b`).
- `utils/vertebrae_saker.py`: the adapter that reads and writes ShapeKit's layout.

An AI coding assistant was used to develop and test this code.

## The rules

1. **Remove blobs.** The largest piece is the spine. A piece above 1 ml stays if it is within 60 mm
   of what is already kept. A smaller one stays only if it is within 10 mm of the spine, is at
   least 50 mm³ and has a mean of at least 150 HU.
2. **Find bodies and discs.** A curve is traced through the vertebral bodies. Along it, a disc is a
   dark band on the CT and a gap in the mask.
3. **Renumber.** Dynamic programming cuts the curve into bodies and names them together. Names
   must be consecutive. A few wrong names are outvoted by the rest of the visible spine.
4. **One bone, one name.** From each body a shortest-path search spreads through bone. Dark voxels
   and narrow gaps (joints) are expensive, so a name usually stops at the joint.
5. **Clean up.** Leftover fragments join the bone they touch, surface voxels under 50 HU are trimmed
   and enclosed holes are filled.

All distances are in mm. If 60 mm of spine or less is visible, only rules 1 and 5 are used.

## Install and run

Python 3.12, CPU only. `requirements-vertebrae-saker.txt` lists only what `main.py` needs for this
engine; Torch and MONAI are not required.

```bash
pip install -r requirements-vertebrae-saker.txt

python main.py --vertebrae_engine shapekit_saker --vertebrae_only \
    --input_folder PREDICTIONS --ct_root CTS --output_folder NEW_FOLDER \
    --cpu_count 1 --log_folder logs/saker
```

Input is `PREDICTIONS/<case>/segmentations/vertebrae_*.nii.gz`. The CT is
`PREDICTIONS/<case>/ct.nii.gz` or, with `--ct_root`, `CTS/<case>/ct.nii.gz`. The CT is required and
must be in HU on the same grid as the masks. Give the engine the raw predictions, not masks that
another engine has already changed.

## Output

- `segmentations/`: all 24 vertebra masks (empty ones too). Other organs are copied unchanged.
- `combined_labels.nii.gz`: uses the IDs of `class_map` in `config.yaml`.
- `vertebrae_saker_report.json`: status, review flags, what each rule changed, and the volume and
  number of pieces of each vertebra before and after.

| `status` | Meaning |
|---|---|
| `refined` | all five rules were used |
| `cleaned_not_renumbered` | too little spine in view: only rules 1 and 5, names not checked |
| `no_vertebrae` | all vertebra masks were empty, nothing to do |

`review` lists reasons to look at a case: names not checked, neither L5 nor C2 in view, more than
2% of the labelled volume removed, or a level that is no longer present. **An empty list does not
prove that the numbering is right**; see the limits below.

## Large batches

- A case is written to a hidden temporary folder and renamed when it is complete, so a normal case
  folder is never half-finished. Existing output is never overwritten.
- Masks and CT are checked before the slow part. A missing CT, a different grid, a non-binary mask
  or overlapping vertebrae fail that case with a clear error. The other cases still run, the failed
  ones are listed at the end, and the exit code is 1.
- `--continue_prediction` is not available for this group of engines. To resume, pass the
  unfinished cases with `--csv` (one column named `Inference ID`) or `--case`.
- Time and memory per case, measured on a Windows laptop with one worker:

  | Scan | Size | Time | Peak memory (resident / committed) |
  |---|---|---|---|
  | `BDMAP_00000006` | 512 x 512 x 391 | 2.5 min | 1.0 / 1.7 GB |
  | `BDMAP_00000031` | 512 x 512 x 1394 | 8 min | 3.4 / 4.4 GB |

  Each worker holds one case. Plan about 5 GB per worker for a scan as long as the second one, and
  set `--cpu_count` so that all workers fit in memory together.

## Accuracy

The lab scored the output for the two warm-up scans (`BDMAP_00000006`, `BDMAP_00000031`): the
average DSC over the 24 vertebrae was **94.2%**, from 88.8% (T7) to 98.7% (L5).

Please read this as a small result. It is two scans, the rules were developed on the same two scans
(without seeing their ground truth), and the score of the raw prediction was not reported, so the
gain in DSC is not known. What changed on these scans:

| | `BDMAP_00000006` | `BDMAP_00000031` |
|---|---|---|
| Volume renamed (ml) | 0.4 | 218 |
| Separate pieces, all levels (24 is ideal) | 45 to 24 | 122 to 24 |
| Contact between different names (cm²) | 202 to 199 | 355 to 105 |

## Known limits

The percentages are the share of voxels with the same name as in the result for the full scan.

- **A shift of the whole spine by one level cannot be detected.** The order still looks right.
- **Partial scans in which most visible names are wrong get worse.** The numbering follows the
  majority, so the correct names are lost too. `BDMAP_00000031` cut to 455-590 mm fell from 33% to
  2%, and cut to 400-600 mm from 42% to 4%.
- **Very short scans.** Between 60 and about 75 mm of visible spine, correct names can be damaged:
  two such cuts of `BDMAP_00000006` fell from 100% to 48% and 57%.
- **Cut vertebrae.** A bone whose body is outside the scan usually gets its neighbour's name.
- **Long gaps in the mask.** If about four vertebrae in a row are missing, the smaller part of the
  spine is removed (201 of 588 ml in one test). The report flags the lost volume.
- **Unusual anatomy.** At most 12 thoracic and 5 lumbar vertebrae are assumed.
- **Missing bone is not added.** The rules rename and remove; they do not grow the mask.

## How to check it

```bash
pip install pytest
python -m pytest tests/test_vertebrae_saker.py -q

# same masks as the standalone script? PRED_COMBINED needs <case>/combined_labels.nii.gz with
# labels 1 = L5 ... 24 = C1, as written by the SuPreM vertebrae model
python utils/vertebrae_saker_engine.py --pred_dir PRED_COMBINED --ct_dir CTS --out_dir STANDALONE
python tools/verify_vertebrae_saker.py NEW_FOLDER STANDALONE
```

Both warm-up scans were run through `main.py` with one worker. All 24 masks and the combined map
are identical, voxel by voxel, to the masks that the lab scored. The engine has not been run on a
large batch or on Linux yet.
