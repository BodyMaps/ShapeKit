# Warm-up vertebrae engine (`shapekit_warmup`)

This engine is the SuPreM vertebrae warm-up repair, wired into ShapeKit so
the same code can run on a folder of cases.

It works from the masks only. It does not need a CT. The steps are:

1. Drop components that sit far from the spine.
2. Smooth label boundaries with a small majority-vote window.
3. Give each fragment to the vertebra it touches.
4. Regrow a split vertebral body between clean body-core anchors.
5. Swap a vertebra only when it is out of superior-inferior order with its neighbor.

Voxels outside the original prediction stay empty. SuPreM labels `1 = L5`
through `24 = C1` are the internal representation. On disk, ShapeKit still
writes `segmentations/vertebrae_*.nii.gz` and, when enabled, `combined_labels.nii.gz`
with the usual ids `26 = L5` through `49 = C1`.

## Run

```bash
python main.py \
  --vertebrae_engine shapekit_warmup \
  --vertebrae_only \
  --input_folder /path/to/predictions \
  --output_folder /path/to/refined \
  --cpu_count 8 \
  --log_folder ./logs/warmup
```

Each case folder should contain `segmentations/vertebrae_L5.nii.gz` through
`vertebrae_C1.nii.gz`. If `segmentations/liver.nii.gz` is missing, the engine
uses the first vertebra mask it finds as the affine reference, so a
vertebrae-only SuPreM folder can be processed without the other organs.

`--cpu_count` is the number of cases in parallel. Start with `1` on a laptop
and raise it on a server.

To make this the default for a deployment, set `vertebrae_engine: shapekit_warmup`
in `config.yaml`. The repository default stays `shapekit_songlin`.
