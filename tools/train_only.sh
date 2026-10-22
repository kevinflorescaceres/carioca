#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
MODEL_OUT="${MODEL_OUT:-models/rank_classifier_v1.onnx}"

"$PYTHON_BIN" tools/train_rank_classifier.py \
  --train-manifest data/dataset/splits/train.jsonl \
  --val-manifest data/dataset/splits/val.jsonl \
  --out-onnx "$MODEL_OUT"

echo "Modelo exportado en: $MODEL_OUT"
