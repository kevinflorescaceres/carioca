# Card recognition models

One row per model in `models/` (gitignored, backed up to R2 with `tools/backup_to_r2.sh`).
Add a row whenever a model is trained, with its numbers on the held-out set.

## How to measure

The only fair test set is `data/eval/holdout/`: confirmed production photos that no training set
contains. Rebuild it after every training round (it drops whatever the new round trained on), then
evaluate through the production code path:

```bash
.venv/bin/python tools/build_holdout_set.py --train-dir data/roboflow_corrected \
  --train-dir data/roboflow_corrected_v4 --train-dir data/roboflow_corrected_v5   # + the new round's dir
.venv/bin/python tools/eval_holdout.py --model models/card_rank_yolo_vN.onnx
```

`hand_exact` counts a hand as right when the predicted ranks match the confirmed ones in any
order (what scoring needs). `data/eval/real_cards/` (24 photos) is **inside every training set
from v3 on**: its numbers measure memory, not generalization, so don't compare models with it.

## Models

Held-out set of 2026-12-02: 10 photos, 38 cards. Production post-processing (confidence 0.50,
NMS 0.45, no `MIN_DX` filter). Latency: model + post-processing on a warm session, local CPU.

| Model | Exported | Architecture | Training data | Hands exact | Card precision | Card recall | p50 ms |
|---|---|---|---|---|---|---|---|
| `card_rank_yolo_v1` | 2026-06-05 | YOLOv8n, 640 | synthetic (`data/yolo`) | 0/10 | 0.50 | 0.08 | 42 |
| `card_rank_yolo_v2` | 2026-06-05 | YOLOv8n, 640 | `data/yolo_v2` | 0/10 | 0.63 | 0.20 | 50 |
| `card_rank_yolo_v3` | 2026-06-05 | YOLOv8n, 640 | synthetic + 71 real (`roboflow_corrected`), 120 epochs | 0/10 | 0.64 | 0.36 | 48 |
| `card_rank_yolo_v4` | 2026-06-11 | YOLOv8n, 640 | synthetic + 152 real (`roboflow_corrected_v4`) | 2/10 | 0.86 | 0.63 | 51 |
| `card_rank_yolo_v5` | 2026-06-13 | YOLOv8s, 640 | synthetic + 253 real (`roboflow_corrected_v5`), 300 epochs | **6/10** | 0.98 | 0.82 | 89 |

`v5` is the production model (`CARD_MODEL_PATH` in the `Dockerfile`). Its misses are cards it
doesn't detect (recall), not wrong ranks (precision): more real photos of fanned, overlapping
hands should help more than a bigger model.

Ten photos is a small set (each hand is 10 points of `hands exact`). Confirmed production
photos grow it: keep them out of training, or rebuild the set after training on them.
