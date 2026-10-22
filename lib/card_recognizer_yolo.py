#!/usr/bin/env python3
"""
YOLOv8 end-to-end card rank detection.
Replaces the OpenCV contour + Tesseract OCR pipeline entirely.
Activated via CARD_RECOG_STRATEGY=yolo CARD_MODEL_PATH=models/card_rank_yolo_v1.onnx
"""
import json
import os
import sys
import time

RANKS = ["10", "2", "3", "4", "5", "6", "7", "8", "9", "A", "J", "JOKER", "K", "Q"]

CONF_THRESHOLD = 0.50   # minimum detection confidence to keep a box
IOU_THRESHOLD  = 0.45   # NMS IOU threshold
MIN_DX         = 0.05   # minimum x-separation (as fraction of image width) to keep two detections


def fail(msg, start=None):
    print(json.dumps({
        "error": msg, "cards": [], "cards_detected": [],
        "overall_confidence": 0.0, "frame_confidence": 0.0,
        "card_confidences": [], "per_card_conf": [],
        "stage_used": "yolo", "model_version": "yolo-v1",
        "stable_frames": 1,
        "latency_ms": int((time.perf_counter() - start) * 1000) if start else 0,
        "n_cards_expected": None, "n_cards_pred": 0,
    }))
    sys.exit(0)


def letterbox(img, target=640):
    """Resize keeping aspect ratio, pad to square."""
    import cv2
    import numpy as np
    h, w = img.shape[:2]
    scale = target / max(h, w)
    nh, nw = int(h * scale), int(w * scale)
    img_r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target, target, 3), 114, dtype=np.uint8)
    pad_top  = (target - nh) // 2
    pad_left = (target - nw) // 2
    canvas[pad_top:pad_top + nh, pad_left:pad_left + nw] = img_r
    return canvas, scale, pad_left, pad_top


def xywh_to_xyxy(cx, cy, w, h):
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def nms(boxes, scores, iou_thr):
    """Simple greedy NMS. boxes: [[x1,y1,x2,y2], ...], scores: [float, ...]"""
    if not boxes:
        return []
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    kept = []
    while order:
        i = order.pop(0)
        kept.append(i)
        x1, y1, x2, y2 = boxes[i]
        order = [
            j for j in order
            if _iou(boxes[i], boxes[j]) < iou_thr
        ]
    return kept


def _iou(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_model(model_path):
    """Load and return an ONNX InferenceSession. Call once; pass the session to detect_with_session."""
    import onnxruntime as ort
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ort.InferenceSession(model_path, providers=providers)


def detect_with_session(image_path, sess, imgsz=640):
    """Run YOLO inference with a pre-loaded ONNX session."""
    import cv2
    import numpy as np

    img = cv2.imread(image_path)
    if img is None:
        return None, "image_read_error"

    img_h, img_w = img.shape[:2]
    canvas, scale, pad_left, pad_top = letterbox(img, imgsz)

    inp = canvas[:, :, ::-1].astype("float32") / 255.0
    inp = inp.transpose(2, 0, 1)[None]

    in_name = sess.get_inputs()[0].name
    raw = sess.run(None, {in_name: inp})[0]

    # YOLOv8 output: (batch, 4+nc, anchors) — transpose to (anchors, 4+nc)
    pred = raw[0].T  # (8400, 17)

    boxes_img, scores_all, class_ids = [], [], []
    nc = len(RANKS)

    for row in pred:
        cx, cy, w, h = row[:4]
        class_scores = row[4:4 + nc]
        best_cls = int(class_scores.argmax())
        best_conf = float(class_scores[best_cls])
        if best_conf < CONF_THRESHOLD:
            continue

        # Convert from letterboxed coords back to original image coords
        x1_lb = (cx - w / 2)
        y1_lb = (cy - h / 2)
        x2_lb = (cx + w / 2)
        y2_lb = (cy + h / 2)

        x1 = (x1_lb - pad_left) / scale
        y1 = (y1_lb - pad_top)  / scale
        x2 = (x2_lb - pad_left) / scale
        y2 = (y2_lb - pad_top)  / scale

        # Clamp to image bounds
        x1 = max(0, min(x1, img_w)); x2 = max(0, min(x2, img_w))
        y1 = max(0, min(y1, img_h)); y2 = max(0, min(y2, img_h))
        if x2 <= x1 or y2 <= y1:
            continue

        boxes_img.append([x1, y1, x2, y2])
        scores_all.append(best_conf)
        class_ids.append(best_cls)

    if not boxes_img:
        return None, "no_detections"

    kept = nms(boxes_img, scores_all, IOU_THRESHOLD)

    # Sort left-to-right
    kept_sorted = sorted(kept, key=lambda i: boxes_img[i][0])

    # Deduplicate by x-center proximity (same card, two overlapping detections)
    min_dx_px = img_w * MIN_DX
    deduped = []
    for i in kept_sorted:
        cx = (boxes_img[i][0] + boxes_img[i][2]) / 2
        if any(abs(cx - (boxes_img[j][0] + boxes_img[j][2]) / 2) < min_dx_px for j in deduped):
            continue
        deduped.append(i)

    results = []
    for i in deduped:
        x1, y1, x2, y2 = boxes_img[i]
        results.append({
            "rank": RANKS[class_ids[i]],
            "conf": scores_all[i],
            "bbox": [round(x1), round(y1), round(x2), round(y2)],
        })

    return results, None


def detect_yolo(image_path, model_path, imgsz=640):
    """Subprocess entry point: load model then run inference. Use detect_with_session for hot-path."""
    try:
        sess = load_model(model_path)
    except Exception as e:
        return None, f"onnx_load_error:{e}"
    return detect_with_session(image_path, sess, imgsz)


def main():
    start_ts = time.perf_counter()

    if len(sys.argv) < 2:
        fail("Uso: card_recognizer_yolo.py <image_path>", start_ts)

    image_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("CARD_MODEL_PATH", "")

    if not model_path or not os.path.exists(model_path):
        fail("YOLO model not found — set CARD_MODEL_PATH", start_ts)

    results, err = detect_yolo(image_path, model_path)

    if err or not results:
        fail(err or "no_cards_detected", start_ts)

    cards = [r["rank"] for r in results]
    confs = [round(r["conf"], 3) for r in results]
    overall = sum(confs) / len(confs)

    print(json.dumps({
        "cards": cards,
        "cards_detected": [
            {"bbox": r["bbox"], "rank": r["rank"], "rank_conf": round(r["conf"], 3), "card_conf": round(r["conf"], 3)}
            for r in results
        ],
        "overall_confidence": round(overall, 3),
        "frame_confidence": round(overall, 3),
        "card_confidences": confs,
        "per_card_conf": confs,
        "stage_used": "yolo",
        "model_version": "yolo-v1",
        "stable_frames": 1,
        "latency_ms": int((time.perf_counter() - start_ts) * 1000),
        "n_cards_expected": None,
        "n_cards_pred": len(cards),
        "error": None,
        "raw_text_summary": " | ".join(f"{r['rank']}@{r['conf']:.2f}" for r in results),
    }))


if __name__ == "__main__":
    main()
