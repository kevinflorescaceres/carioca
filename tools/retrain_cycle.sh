#!/usr/bin/env bash
set -euo pipefail

SAMPLES="${SAMPLES:-800}"
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
DB_PATH="${DB_PATH:-db/development.sqlite3}"
MODEL_OUT="${MODEL_OUT:-models/rank_classifier_v1.onnx}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "[ERROR] PYTHON_BIN no ejecutable: $PYTHON_BIN"
  exit 1
fi

echo "[1/7] Exportando muestras reales desde DB..."
"$PYTHON_BIN" tools/export_labeled_samples.py --db "$DB_PATH" --out data/dataset/manifest.from_db.jsonl

echo "[2/7] Generando dataset sintético ($SAMPLES)..."
"$PYTHON_BIN" tools/generate_synthetic_cards.py --samples "$SAMPLES"

echo "[3/7] Mezclando manifiestos (sintético + real)..."
"$PYTHON_BIN" tools/merge_manifests.py \
  --synthetic data/synthetic/manifest.synthetic.jsonl \
  --real data/dataset/manifest.from_db.jsonl \
  --out data/dataset/manifest.mixed.jsonl

echo "[4/7] Haciendo split anti-sesgo..."
"$PYTHON_BIN" tools/split_manifest_grouped.py --in data/dataset/manifest.mixed.jsonl

echo "[5/7] Entrenando clasificador rank y exportando ONNX..."
"$PYTHON_BIN" tools/train_rank_classifier.py \
  --train-manifest data/dataset/splits/train.jsonl \
  --val-manifest data/dataset/splits/val.jsonl \
  --out-onnx "$MODEL_OUT"

echo "[6/7] Benchmark fallback actual (opencv+tesseract)..."
"$PYTHON_BIN" tools/eval_ocr_baseline.py --manifest data/dataset/manifest.from_db.jsonl --python-bin "$PYTHON_BIN"

echo "[7/7] Listo. Para levantar app con modelo:"
echo "CARD_RECOG_STRATEGY=model CARD_MODEL_PATH=$MODEL_OUT PYTHON_BIN=$PYTHON_BIN bundle exec rackup -p 4567"
