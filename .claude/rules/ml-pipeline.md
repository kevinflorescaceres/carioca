---
paths:
  - "tools/**"
  - "lib/*.py"
  - "requirements-*.txt"
  - "docs/card-recognition-roadmap.md"
---

## ML pipeline

Roadmap, phase status and log: `docs/card-recognition-roadmap.md`. Model registry and how to measure: `docs/models.md`
(add a row per new model). Models are versioned by filename in `models/` (gitignored; back up `data/` and `models/`
with `tools/backup_to_r2.sh`). Production uses `card_rank_yolo_v5.onnx`.

**Measure only on the held-out set** (`tools/build_holdout_set.py`, then `tools/eval_holdout.py`). The old
`data/eval/real_cards` set is inside every training set from v3 on, so it measures memory. Never train on
`data/eval/holdout/`; rebuild it after each training round.

### YOLO (current approach)

```bash
# 1. Synthetic training images
.venv/bin/python tools/generate_synthetic_cards.py --samples 5000 \
  --out-dir data/yolo/synthetic/images --manifest data/yolo/manifest.all.jsonl
# 2. Manifest to YOLO layout (images/, labels/, data.yaml)
.venv/bin/python tools/convert_manifest_to_yolo.py --manifest data/yolo/manifest.all.jsonl --out-dir data/yolo
# 3. Train YOLOv8s with real (Roboflow-corrected) + synthetic and export ONNX; these args produced v5
.venv/bin/python tools/retrain_with_real.py --real-dir data/roboflow_corrected_v5 --synth-dir data/yolo \
  --out-dir data/yolo_v5 --epochs 300
# 4. Rebuild the held-out set and evaluate through the production code path
.venv/bin/python tools/build_holdout_set.py --train-dir data/roboflow_corrected --train-dir data/roboflow_corrected_v4 \
  --train-dir data/roboflow_corrected_v5
.venv/bin/python tools/eval_holdout.py --model models/card_rank_yolo_v6.onnx
```

`tools/upload_to_roboflow.py` reads `ROBOFLOW_API_KEY`.

### Legacy / diagnostic (OCR and CNN classifier)

```bash
python3 tools/export_labeled_samples.py --db db/development.sqlite3 --out data/dataset/manifest.from_db.jsonl
python3 tools/eval_ocr_baseline.py --manifest data/dataset/manifest.from_db.jsonl
python3 tools/train_rank_classifier.py --train-manifest data/dataset/splits/train.jsonl \
  --val-manifest data/dataset/splits/val.jsonl --out-onnx models/rank_classifier_v1.onnx
```

Training loop: confirmed inputs → `card_training_samples` → JSONL export → synthetic augmentation → PyTorch →
ONNX → retraining.
