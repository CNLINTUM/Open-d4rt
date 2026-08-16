# Local head-only OpenD4RT adaptation

This recipe is designed for a single 16 GB laptop GPU. It initializes the
released 32-frame OpenD4RT checkpoint, freezes the encoder, query embedder, and
decoder, and updates only the multi-task prediction heads. It is therefore a
**parameter-efficient head-only adaptation**, not full-model fine-tuning and
not training from scratch.

## 1. Prepare a small PointOdyssey subset

Follow `docs/dataset/pointodyssey.md`. The default expected root is:

```text
data/pointodyssey/v2/
  train/r4_new_f/{rgbs,depths,anno.npz}
  test/scene_d78_0318_3rd/{rgbs,depths,anno.npz}
```

The loader discovers available sequences, so a small number of correctly
structured train/test sequences is sufficient for this local experiment.
WorldTrack mini should remain the evaluation set; do not describe it as the
training data.

## 2. Inspect the exact command without training

```bash
DRY_RUN=1 \
POINTODYSSEY_ROOT=data/pointodyssey/v2 \
TOTAL_STEPS=200 \
QUERIES_PER_CLIP=64 \
bash scripts/finetune_pointodyssey_heads_1gpu.sh
```

## 3. Run the local adaptation

```bash
CUDA_VISIBLE_DEVICES=0 \
POINTODYSSEY_ROOT=data/pointodyssey/v2 \
TOTAL_STEPS=200 \
QUERIES_PER_CLIP=64 \
bash scripts/finetune_pointodyssey_heads_1gpu.sh
```

The local experiment used `QUERIES_PER_CLIP=64`. For a longer experiment,
raise `TOTAL_STEPS` only after the 25-step validation works.

The log prints the fine-tuning mode, total parameters, trainable parameters,
trainable percentage, and exact tensor names. Checkpoints and metrics are saved
under `output/local_pointodyssey_heads/` by default.

## 4. Evidence to retain for the presentation

- the command and git commit;
- `run_metadata.json` and `metrics.jsonl`;
- the best/last local checkpoint;
- train/validation loss curves;
- the released-checkpoint WorldTrack result and the adapted-checkpoint result,
  evaluated with exactly the same command and sequence;
- a locally generated 2D/3D visualization for each checkpoint.

Recommended wording:

> I performed a parameter-efficient head-only adaptation of the released
> 32-frame OpenD4RT model on a small PointOdyssey subset. The pretrained backbone was
> frozen and only the multi-task geometric prediction heads were optimized. I
> then compared the released and locally adapted checkpoints on the same held-out
> WorldTrack sequence. This is a local adaptation experiment, not a reproduction
> of the paper's full eight-GPU training recipe.

## 5. Controlled WorldTrack sanity check

Both checkpoints were evaluated on `Apartment_release_clean_seq131_0` with
32 frames, 565 queries (267 dynamic), and `QUERY_CHUNK_SIZE=1024`.

| Checkpoint | APD global | EPE global | APD global dynamic | EPE global dynamic |
| --- | ---: | ---: | ---: | ---: |
| Released 32-frame | 0.7596 | 0.4595 | 0.9813 | 0.0454 |
| Local head-only, step 200 | 0.7611 | 0.4800 | 0.9828 | 0.0516 |

The adapted heads slightly improved the threshold-based APD values but
increased both mean endpoint errors. This mixed result verifies the local
training-to-evaluation pipeline; it does not establish a cross-domain quality
improvement. Likely limitations are the single-scene training set, the
PointOdyssey-to-WorldTrack domain shift, and updating only the prediction heads.
