#!/usr/bin/env python3
import json
import math
import os
import sys
import time

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]


def output(payload):
    print(json.dumps(payload))


def softmax(logits):
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def order_quad(pts):
    import numpy as np
    pts = pts.reshape(4, 2).astype("float32")
    s = pts.sum(axis=1)
    diff = pts[:, 0] - pts[:, 1]
    tl = pts[s.argmin()]
    br = pts[s.argmax()]
    tr = pts[diff.argmax()]
    bl = pts[diff.argmin()]
    return [tl, tr, br, bl]


def detect_card_polys(image):
    import cv2
    import numpy as np
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    polys = []

    def add_poly(poly):
        x, y, cw, ch = cv2.boundingRect(poly)
        area = cv2.contourArea(poly)
        if area < (h * w) * 0.012 or area > (h * w) * 0.7:
            return
        ratio = cw / float(max(ch, 1))
        if ratio < 0.42 or ratio > 1.9:
            return
        if ratio > 0.95:
            mid = x + cw // 2
            left_box = np.array([[[x, y]], [[mid, y]], [[mid, y + ch]], [[x, y + ch]]], dtype="int32")
            right_box = np.array([[[mid, y]], [[x + cw, y]], [[x + cw, y + ch]], [[mid, y + ch]]], dtype="int32")
            polys.append(left_box)
            polys.append(right_box)
        else:
            polys.append(poly)

    edges = cv2.Canny(blur, 45, 150)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.035 * peri, True)
        if len(approx) == 4:
            add_poly(approx)

    if not polys:
        _, mask = cv2.threshold(blur, 145, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)), iterations=2)
        contours2, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours2:
            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect).astype("int32").reshape(-1, 1, 2)
            add_poly(box)

    if polys:
        dedup = []
        for poly in sorted(polys, key=lambda a: cv2.boundingRect(a)[0]):
            x, y, cw, ch = cv2.boundingRect(poly)
            cx = x + cw / 2.0
            if any(abs(cx - (cv2.boundingRect(p)[0] + cv2.boundingRect(p)[2] / 2.0)) < 40 for p in dedup):
                continue
            dedup.append(poly)
        polys = dedup

    return sorted(polys, key=lambda a: cv2.boundingRect(a)[0])


def crop_index_rois(image, polys):
    import cv2
    import numpy as np

    rois = []
    for poly in polys:
        tl, tr, br, bl = order_quad(poly)
        dst_w, dst_h = 280, 400
        src = np.array([tl, tr, br, bl], dtype="float32")
        dst = np.array([[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]], dtype="float32")
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(image, M, (dst_w, dst_h))

        # multi-crop candidates in top-left index area
        boxes = [
            (0.00, 0.00, 0.24, 0.20),
            (0.00, 0.00, 0.28, 0.24),
            (0.03, 0.02, 0.30, 0.24),
        ]
        card_rois = []
        for y0p, x0p, hp, wp in boxes:
            y0 = int(dst_h * y0p)
            x0 = int(dst_w * x0p)
            y1 = min(dst_h, y0 + int(dst_h * hp))
            x1 = min(dst_w, x0 + int(dst_w * wp))
            if y1 > y0 and x1 > x0:
                card_rois.append(warped[y0:y1, x0:x1])
        rois.append(card_rois)

    return rois


def preprocess_roi(roi, input_h, input_w):
    import cv2
    import numpy as np

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
    gray = cv2.resize(gray, (input_w, input_h), interpolation=cv2.INTER_CUBIC)
    gray = gray.astype("float32") / 255.0
    # NCHW, single-channel
    arr = gray[None, None, :, :]
    return arr


def infer_rank(session, roi):
    import numpy as np
    input_meta = session.get_inputs()[0]
    in_name = input_meta.name
    shape = input_meta.shape
    # shape like [1,1,H,W] or [None,1,H,W]
    in_h = int(shape[2]) if isinstance(shape[2], int) else 64
    in_w = int(shape[3]) if isinstance(shape[3], int) else 64

    x = preprocess_roi(roi, in_h, in_w)
    out = session.run(None, {in_name: x})
    logits = out[0]
    logits = logits.reshape(-1).tolist()

    if len(logits) < len(RANKS):
        return None, 0.0

    probs = softmax(logits[:len(RANKS)])
    idx = max(range(len(probs)), key=lambda i: probs[i])
    return RANKS[idx], float(probs[idx])


def main():
    start = time.perf_counter()

    if len(sys.argv) < 2:
        output({
            "cards": [], "cards_detected": [], "overall_confidence": 0.0, "frame_confidence": 0.0,
            "card_confidences": [], "per_card_conf": [], "stage_used": "model", "model_version": "model-v1",
            "stable_frames": 1, "latency_ms": 0, "n_cards_expected": None, "n_cards_pred": 0,
            "error": "missing image path", "raw_text_summary": ""
        })
        return

    image_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else ""

    try:
        import cv2
        import onnxruntime as ort
    except Exception as e:
        output({
            "cards": [], "cards_detected": [], "overall_confidence": 0.0, "frame_confidence": 0.0,
            "card_confidences": [], "per_card_conf": [], "stage_used": "model", "model_version": "model-v1",
            "stable_frames": 1, "latency_ms": int((time.perf_counter() - start) * 1000),
            "n_cards_expected": None, "n_cards_pred": 0,
            "error": f"model_deps_missing:{e}", "raw_text_summary": ""
        })
        return

    if not model_path or not os.path.exists(model_path):
        output({
            "cards": [], "cards_detected": [], "overall_confidence": 0.0, "frame_confidence": 0.0,
            "card_confidences": [], "per_card_conf": [], "stage_used": "model", "model_version": "model-v1",
            "stable_frames": 1, "latency_ms": int((time.perf_counter() - start) * 1000),
            "n_cards_expected": None, "n_cards_pred": 0,
            "error": "model_not_ready", "raw_text_summary": "Set CARD_MODEL_PATH to rank classifier ONNX"
        })
        return

    image = cv2.imread(image_path)
    if image is None:
        output({
            "cards": [], "cards_detected": [], "overall_confidence": 0.0, "frame_confidence": 0.0,
            "card_confidences": [], "per_card_conf": [], "stage_used": "model", "model_version": "model-v1",
            "stable_frames": 1, "latency_ms": int((time.perf_counter() - start) * 1000),
            "n_cards_expected": None, "n_cards_pred": 0,
            "error": "image_read_error", "raw_text_summary": image_path
        })
        return

    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    polys = detect_card_polys(image)
    if not polys:
        output({
            "cards": [], "cards_detected": [], "overall_confidence": 0.0, "frame_confidence": 0.0,
            "card_confidences": [], "per_card_conf": [], "stage_used": "model", "model_version": "model-v1",
            "stable_frames": 1, "latency_ms": int((time.perf_counter() - start) * 1000),
            "n_cards_expected": None, "n_cards_pred": 0,
            "error": "model_no_contours", "raw_text_summary": ""
        })
        return

    cards = []
    confs = []
    cards_detected = []
    raw = []

    rois_per_card = crop_index_rois(image, polys)
    for i, candidates in enumerate(rois_per_card):
        best_rank, best_conf = None, -1.0
        for roi in candidates:
            rank, conf = infer_rank(session, roi)
            if rank is not None and conf > best_conf:
                best_rank, best_conf = rank, conf

        if best_rank is not None:
            cards.append(best_rank)
            confs.append(round(float(best_conf), 3))
            cards_detected.append({"bbox": None, "rank": best_rank, "rank_conf": round(float(best_conf), 3), "card_conf": round(float(best_conf), 3)})
            raw.append(f"card#{i+1}:{best_rank}@{best_conf:.3f}")
        else:
            raw.append(f"card#{i+1}:nil")

    if not cards:
        output({
            "cards": [], "cards_detected": [], "overall_confidence": 0.0, "frame_confidence": 0.0,
            "card_confidences": [], "per_card_conf": [], "stage_used": "model", "model_version": "model-v1",
            "stable_frames": 1, "latency_ms": int((time.perf_counter() - start) * 1000),
            "n_cards_expected": len(polys), "n_cards_pred": 0,
            "error": "model_no_rank", "raw_text_summary": " | ".join(raw)[:400]
        })
        return

    overall = sum(confs) / len(confs)
    output({
        "cards": cards,
        "cards_detected": cards_detected,
        "overall_confidence": round(overall, 3),
        "frame_confidence": round(overall, 3),
        "card_confidences": confs,
        "per_card_conf": confs,
        "stage_used": "model",
        "model_version": "model-v1",
        "stable_frames": 1,
        "latency_ms": int((time.perf_counter() - start) * 1000),
        "n_cards_expected": len(polys),
        "n_cards_pred": len(cards),
        "error": None,
        "raw_text_summary": " | ".join(raw)[:400]
    })


if __name__ == '__main__':
    main()
