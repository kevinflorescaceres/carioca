---
paths:
  - "tools/**"
  - "lib/*.py"
  - "requirements-*.txt"
  - "docs/card-recognition-roadmap.md"
---

## ML pipeline

Roadmap, phase status and log: `docs/card-recognition-roadmap.md` (keep its log table up to date when a model or
evaluation changes). Models are versioned by filename in `models/` (gitignored, local only); the latest YOLO is
`card_rank_yolo_v5.onnx`, produced by `tools/retrain_with_real.py`. v3 scored 62.5% exact match on the 24-image
real test set; measure any new model against that same set before switching.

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
# 4. Evaluate against the real test set
.venv/bin/python tools/eval_yolo_card_detector.py --model models/card_rank_yolo_v5.onnx \
  --manifest data/eval/real_cards/manifest.jsonl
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
