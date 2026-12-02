#!/usr/bin/env python3
"""
FastAPI vision sidecar for card recognition.

Loads the YOLO ONNX model once at startup; serves inference over HTTP.
Eliminates ~200ms per-request Python subprocess spawn cost.

Dev:
  CARD_MODEL_PATH=models/card_rank_yolo_v5.onnx \\
    .venv/bin/python -m uvicorn lib.card_vision_server:app --host 127.0.0.1 --port 5001

Prod (2 workers):
  .venv/bin/python -m uvicorn lib.card_vision_server:app \\
    --host 0.0.0.0 --port 5001 --workers 2
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, UploadFile
from card_recognizer_yolo import detect_bytes, load_model, model_version

MODEL_PATH = os.environ.get("CARD_MODEL_PATH", "")
MODEL_VERSION = model_version(MODEL_PATH)

app = FastAPI()
_sess = None


@app.on_event("startup")
def _startup():
    global _sess
    if MODEL_PATH and os.path.exists(MODEL_PATH):
        _sess = load_model(MODEL_PATH)


@app.get("/health")
def health():
    return {"ok": True, "model_loaded": _sess is not None, "model_version": MODEL_VERSION}


# A plain `def` on purpose: FastAPI runs it in its thread pool. As `async def`, the CPU-bound
# inference blocked the event loop, and /health with it, for the whole request.
@app.post("/detect")
def detect(photo: UploadFile):
    start = time.perf_counter()

    if _sess is None:
        return {
            "ok": False, "cards": [], "cards_detected": [],
            "overall_confidence": 0.0, "frame_confidence": 0.0,
            "card_confidences": [], "per_card_conf": [],
            "stage_used": "yolo", "model_version": MODEL_VERSION,
            "stable_frames": 1, "latency_ms": 0,
            "n_cards_expected": None, "n_cards_pred": 0,
            "error": "Model not loaded — check CARD_MODEL_PATH",
            "raw_text_summary": "",
        }

    data = photo.file.read()

    try:
        results, err = detect_bytes(data, _sess)
        ms = int((time.perf_counter() - start) * 1000)

        if err or not results:
            return {
                "ok": True, "cards": [], "cards_detected": [],
                "overall_confidence": 0.0, "frame_confidence": 0.0,
                "card_confidences": [], "per_card_conf": [],
                "stage_used": "yolo", "model_version": MODEL_VERSION,
                "stable_frames": 1, "latency_ms": ms,
                "n_cards_expected": None, "n_cards_pred": 0,
                "error": err or "no_cards_detected", "raw_text_summary": "",
            }

        cards = [r["rank"] for r in results]
        confs = [round(r["conf"], 3) for r in results]
        overall = round(sum(confs) / len(confs), 3)

        return {
            "ok": True,
            "cards": cards,
            "cards_detected": [
                {
                    "bbox": r["bbox"], "rank": r["rank"],
                    "rank_conf": round(r["conf"], 3), "card_conf": round(r["conf"], 3),
                }
                for r in results
            ],
            "overall_confidence": overall,
            "frame_confidence": overall,
            "card_confidences": confs,
            "per_card_conf": confs,
            "stage_used": "yolo",
            "model_version": MODEL_VERSION,
            "stable_frames": 1,
            "latency_ms": ms,
            "n_cards_expected": None,
            "n_cards_pred": len(cards),
            "error": None,
            "raw_text_summary": " | ".join(f"{r['rank']}@{r['conf']:.2f}" for r in results),
        }
    except Exception as e:
        return {"ok": False, "cards": [], "overall_confidence": 0.0, "error": str(e)}
