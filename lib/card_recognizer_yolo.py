#!/usr/bin/env python3
"""
YOLOv8 end-to-end card rank detection.
Replaces the OpenCV contour + Tesseract OCR pipeline entirely.
Activated via CARD_RECOG_STRATEGY=yolo CARD_MODEL_PATH=models/card_rank_yolo_v5.onnx
"""
import json
import os
import sys
import time

RANKS = ["10", "2", "3", "4", "5", "6", "7", "8", "9", "A", "J", "JOKER", "K", "Q"]

CONF_THRESHOLD = 0.50   # minimum detection confidence to keep a box
IOU_THRESHOLD  = 0.45   # NMS IOU threshold
# There used to be a MIN_DX filter that dropped detections closer than 5% of the image width.
# It removed real cards in fanned hands: on the held-out set (tools/eval_holdout.py) dropping it
# took v5 from 2/10 to 6/10 exact hands with the same precision. NMS already merges duplicates.


def model_version(model_path):
    """Version reported to the app and stored with each training sample, e.g. card_rank_yolo_v5."""
    return os.path.splitext(os.path.basename(model_path or ""))[0] or "yolo-unknown"


def fail(msg, start=None):
    print(json.dumps({
        "error": msg, "cards": [], "cards_detected": [],
        "overall_confidence": 0.0, "frame_confidence": 0.0,
        "card_confidences": [], "per_card_conf": [],
        "stage_used": "yolo", "model_version": model_version(os.environ.get("CARD_MODEL_PATH", "")),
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
    """Load and return an ONNX InferenceSession. Call once; pass the session to detect_with_session.

    CARD_ONNX_THREADS caps the threads of each session. Each sidecar worker holds its own session,
    and by default ONNX Runtime takes every core, so two workers would fight over the CPU.
    """
    import onnxruntime as ort
    opts = ort.SessionOptions()
    threads = int(os.environ.get("CARD_ONNX_THREADS", "0") or 0)
    if threads > 0:
        opts.intra_op_num_threads = threads
    available = ort.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
    return ort.InferenceSession(model_path, sess_options=opts, providers=providers)


def detect_with_session(image_path, sess, imgsz=640):
    """Run YOLO inference on an image file with a pre-loaded ONNX session."""
    import cv2
    img = cv2.imread(image_path)
    if img is None:
        return None, "image_read_error"
    return detect_image(img, sess, imgsz)


def detect_bytes(data, sess, imgsz=640):
    """Same as detect_with_session, for an encoded image already in memory (the sidecar's upload)."""
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None, "image_read_error"
    return detect_image(img, sess, imgsz)


def detect_image(img, sess, imgsz=640):
    """Run YOLO inference on a BGR image (numpy array)."""
    import numpy as np

    img_h, img_w = img.shape[:2]
    canvas, scale, pad_left, pad_top = letterbox(img, imgsz)

    inp = canvas[:, :, ::-1].astype("float32") / 255.0
    inp = inp.transpose(2, 0, 1)[None]

    in_name = sess.get_inputs()[0].name
    raw = sess.run(None, {in_name: inp})[0]

    # YOLOv8 output: (batch, 4+nc, anchors) -> (anchors, 4+nc). Vectorized: a Python loop over
    # the 8400 anchors cost about as much as the rest of the post-processing.
    pred = raw[0].T
    nc = len(RANKS)
    class_scores = pred[:, 4:4 + nc]
    class_ids = class_scores.argmax(axis=1)
    confs = class_scores[np.arange(len(pred)), class_ids]
    keep = confs >= CONF_THRESHOLD
    if not keep.any():
        return None, "no_detections"

    cx, cy, w, h = (pred[keep, k] for k in range(4))
    # From letterboxed coords back to original image coords, clamped to the image
    x1 = np.clip((cx - w / 2 - pad_left) / scale, 0, img_w)
    y1 = np.clip((cy - h / 2 - pad_top) / scale, 0, img_h)
    x2 = np.clip((cx + w / 2 - pad_left) / scale, 0, img_w)
    y2 = np.clip((cy + h / 2 - pad_top) / scale, 0, img_h)
    valid = (x2 > x1) & (y2 > y1)
    if not valid.any():
        return None, "no_detections"

    boxes_img = np.stack([x1, y1, x2, y2], axis=1)[valid].tolist()
    scores_all = confs[keep][valid].astype(float).tolist()
    class_ids = class_ids[keep][valid].tolist()

    kept = nms(boxes_img, scores_all, IOU_THRESHOLD)

    # Sort left-to-right
    kept_sorted = sorted(kept, key=lambda i: boxes_img[i][0])

    results = []
    for i in kept_sorted:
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
        "model_version": model_version(model_path),
        "stable_frames": 1,
        "latency_ms": int((time.perf_counter() - start_ts) * 1000),
        "n_cards_expected": None,
        "n_cards_pred": len(cards),
        "error": None,
        "raw_text_summary": " | ".join(f"{r['rank']}@{r['conf']:.2f}" for r in results),
    }))


if __name__ == "__main__":
    main()
