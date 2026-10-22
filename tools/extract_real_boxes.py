#!/usr/bin/env python3
"""
Extract card-index bounding boxes from real game photos and write a
YOLO-format dataset ready for Roboflow upload.

Usage (OpenCV contours — legacy):
  .venv/bin/python tools/extract_real_boxes.py \
    --db db/development.sqlite3 \
    --img-root app/public \
    --out-dir data/roboflow_v5

Usage (model-assisted — accurate box positions):
  .venv/bin/python tools/extract_real_boxes.py \
    --db db/development.sqlite3 \
    --img-root app/public \
    --out-dir data/roboflow_v5 \
    --model models/card_rank_yolo_v4.onnx \
    --prev-corrected data/roboflow_corrected/labels/train

  [M] = model bbox used   [C] = OpenCV fallback   [R] = reused from prev
"""
import argparse
import json
import os
import shutil
import sqlite3
import sys

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "JOKER"]

# Roboflow alphabetical order — matches the trained model and Roboflow export
MODEL_RANKS = ["10", "2", "3", "4", "5", "6", "7", "8", "9", "A", "J", "JOKER", "K", "Q"]


def detect_card_bboxes(image_path):
    """
    Return list of full-card bounding rects [x, y, w, h] sorted left-to-right.
    Uses the same two-strategy contour approach as card_recognizer_opencv.py.
    """
    import cv2
    import numpy as np

    img = cv2.imread(image_path)
    if img is None:
        return [], img, "image_read_error"

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    card_bboxes = []

    def add_candidate(poly):
        x, y, cw, ch = cv2.boundingRect(poly)
        area = cv2.contourArea(poly)
        if area < (h * w) * 0.015 or area > (h * w) * 0.7:
            return
        ratio = cw / float(max(ch, 1))
        if ratio < 0.42 or ratio > 1.9:
            return
        if ratio > 0.9:
            mid = x + cw // 2
            card_bboxes.append([x, y, mid - x, ch])
            card_bboxes.append([mid, y, x + cw - mid, ch])
        else:
            card_bboxes.append([x, y, cw, ch])

    # Strategy 1: edge-based
    edges = cv2.Canny(blur, 45, 150)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
    for c in cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.035 * peri, True)
        if len(approx) == 4:
            add_candidate(approx)

    # Strategy 2: bright mask
    if not card_bboxes:
        otsu_thr, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, mask = cv2.threshold(blur, max(145, int(otsu_thr)), 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)), iterations=2)
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect).astype("int32").reshape(-1, 1, 2)
            add_candidate(box)

    # Dedup by x-center proximity
    dedup = []
    for bb in sorted(card_bboxes, key=lambda b: b[0]):
        cx = bb[0] + bb[2] / 2.0
        if any(abs(cx - (p[0] + p[2] / 2.0)) < 40 for p in dedup):
            continue
        dedup.append(bb)

    return dedup, img, None


def card_to_index_bbox(x, y, cw, ch, img_w, img_h):
    """
    Convert a full-card bbox to the top-left index corner region (normalized xywh).
    The rank index occupies roughly the top-left 20% x 27% of the card face.
    """
    ix1 = max(0, x + int(0.03 * cw))
    iy1 = max(0, y + int(0.02 * ch))
    ix2 = min(img_w, x + int(0.22 * cw))
    iy2 = min(img_h, y + int(0.27 * ch))

    xc = (ix1 + ix2) / 2.0 / img_w
    yc = (iy1 + iy2) / 2.0 / img_h
    bw = (ix2 - ix1) / img_w
    bh = (iy2 - iy1) / img_h
    return xc, yc, bw, bh, [ix1, iy1, ix2, iy2]


def detect_with_model(image_path, model_path, conf_threshold=0.30):
    """
    Run YOLO model on image. Returns (detections, error).
    detections: list of {"rank", "cls_id", "conf", "bbox": [x1,y1,x2,y2], "cx"} sorted L-R.
    Lower conf_threshold than production to maximise candidate recall.
    """
    import cv2
    import numpy as np
    import onnxruntime as ort

    img = cv2.imread(image_path)
    if img is None:
        return [], "image_read_error"

    img_h, img_w = img.shape[:2]
    target = 640
    scale = target / max(img_h, img_w)
    nh, nw = int(img_h * scale), int(img_w * scale)
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((target, target, 3), 114, dtype=np.uint8)
    pad_top  = (target - nh) // 2
    pad_left = (target - nw) // 2
    canvas[pad_top:pad_top + nh, pad_left:pad_left + nw] = resized

    inp = canvas[:, :, ::-1].astype("float32") / 255.0
    inp = inp.transpose(2, 0, 1)[None]

    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    raw = sess.run(None, {sess.get_inputs()[0].name: inp})[0]
    pred = raw[0].T  # (8400, 4+nc)

    nc = len(MODEL_RANKS)
    candidates = []
    for row in pred:
        cx, cy, w, h = row[:4]
        scores = row[4:4 + nc]
        best_cls = int(scores.argmax())
        best_conf = float(scores[best_cls])
        if best_conf < conf_threshold:
            continue
        x1 = max(0, min((cx - w / 2 - pad_left) / scale, img_w))
        y1 = max(0, min((cy - h / 2 - pad_top)  / scale, img_h))
        x2 = max(0, min((cx + w / 2 - pad_left) / scale, img_w))
        y2 = max(0, min((cy + h / 2 - pad_top)  / scale, img_h))
        if x2 <= x1 or y2 <= y1:
            continue
        candidates.append({
            "rank": MODEL_RANKS[best_cls],
            "cls_id": best_cls,
            "conf": best_conf,
            "bbox": [x1, y1, x2, y2],
            "cx": (x1 + x2) / 2,
        })

    if not candidates:
        return [], "no_detections"

    # Greedy NMS by x-center proximity (same card, two overlapping boxes)
    candidates.sort(key=lambda d: -d["conf"])
    kept = []
    min_dx = img_w * 0.05
    for det in candidates:
        if any(abs(det["cx"] - k["cx"]) < min_dx for k in kept):
            continue
        kept.append(det)

    kept.sort(key=lambda d: d["cx"])
    return kept, None


def load_prev_corrected(labels_dir):
    """
    Build a dict {sample_id_str -> label_file_path} from a previous
    Roboflow-corrected labels dir where files are named like
    sample_0042_jpg.rf.<hash>.txt
    """
    mapping = {}
    if not labels_dir or not os.path.isdir(labels_dir):
        return mapping
    for fname in os.listdir(labels_dir):
        if fname.endswith(".txt") and fname.startswith("sample_"):
            # extract the numeric id from "sample_0042_jpg.rf.xxx.txt"
            parts = fname.split("_")
            if len(parts) >= 2 and parts[1].isdigit():
                mapping[parts[1]] = os.path.join(labels_dir, fname)
    return mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="db/development.sqlite3")
    ap.add_argument("--img-root", default="app/public")
    ap.add_argument("--out-dir", default="data/roboflow")
    ap.add_argument("--prev-corrected", default=None,
                    help="labels/ dir from a previous Roboflow export — already-corrected "
                         "files are reused as-is instead of re-running detection")
    ap.add_argument("--model", default=None,
                    help="Path to YOLO ONNX model — uses model detections as pre-annotations "
                         "instead of OpenCV contours (much more accurate box positions)")
    args = ap.parse_args()

    active_ranks = MODEL_RANKS if args.model else RANKS

    img_out = os.path.join(args.out_dir, "images", "train")
    lbl_out = os.path.join(args.out_dir, "labels", "train")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    # data.yaml — use MODEL_RANKS order when model is driving detection
    yaml_path = os.path.join(args.out_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write("train: images/train\n")
        f.write("val: images/train\n")
        f.write(f"nc: {len(active_ranks)}\n")
        f.write(f"names: {json.dumps(active_ranks)}\n")

    prev_labels = load_prev_corrected(args.prev_corrected)
    if prev_labels:
        print(f"  Reusing {len(prev_labels)} previously-corrected labels from {args.prev_corrected}")

    conn = sqlite3.connect(args.db)
    rows = conn.execute(
        "SELECT id, image_path, confirmed_cards_json FROM card_training_samples"
    ).fetchall()
    conn.close()

    stats = {"total": 0, "ok": 0, "mismatch": 0, "no_contours": 0, "skipped": 0, "reused": 0}
    manifest = []

    for sample_id, image_path, confirmed_json in rows:
        confirmed = json.loads(confirmed_json) if confirmed_json else []
        if not confirmed:
            stats["skipped"] += 1
            continue

        abs_path = os.path.join(args.img_root, image_path.lstrip("/"))
        if not os.path.exists(abs_path):
            print(f"  [skip] not found: {abs_path}", file=sys.stderr)
            stats["skipped"] += 1
            continue

        stats["total"] += 1
        stem = f"sample_{sample_id:04d}"
        dst_img = os.path.join(img_out, stem + ".jpg")
        dst_lbl = os.path.join(lbl_out, stem + ".txt")

        # Reuse previously-corrected label if available
        id_str = f"{sample_id:04d}"
        if id_str in prev_labels:
            shutil.copy2(abs_path, dst_img)
            shutil.copy2(prev_labels[id_str], dst_lbl)
            stats["reused"] += 1
            print(f"  [R] {os.path.basename(abs_path):30s} {confirmed} → reused corrected label")
            manifest.append({
                "sample_id": sample_id,
                "src": abs_path,
                "dst": dst_img,
                "confirmed_cards": confirmed,
                "note": "reused",
            })
            continue

        shutil.copy2(abs_path, dst_img)
        import cv2 as _cv2
        _tmp = _cv2.imread(abs_path)
        img_h, img_w = (_tmp.shape[:2] if _tmp is not None else (1, 1))

        # ── Detection ───────────────────────────────────────────────────────
        used_model = False
        if args.model:
            detections, model_err = detect_with_model(abs_path, args.model)
            if detections:
                used_model = True
                n_det, n_con = len(detections), len(confirmed)
                note = "ok" if n_det == n_con else f"mismatch(det={n_det},conf={n_con})"
                if n_det != n_con:
                    stats["mismatch"] += 1
                else:
                    stats["ok"] += 1

                lines = []
                for i, det in enumerate(detections[:n_con]):
                    rank = confirmed[i]
                    if rank not in active_ranks:
                        continue
                    cls_id = active_ranks.index(rank)
                    x1, y1, x2, y2 = det["bbox"]
                    xc = ((x1 + x2) / 2) / img_w
                    yc = ((y1 + y2) / 2) / img_h
                    bw = (x2 - x1) / img_w
                    bh = (y2 - y1) / img_h
                    lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                with open(dst_lbl, "w") as f:
                    f.write("\n".join(lines))
            # fall through to OpenCV if model found nothing

        if not used_model:
            bboxes, img, err = detect_card_bboxes(abs_path)
            if not bboxes:
                stats["no_contours"] += 1
                open(dst_lbl, "w").close()
                note = "no_contours"
            else:
                n_det, n_con = len(bboxes), len(confirmed)
                note = "ok" if n_det == n_con else f"mismatch(det={n_det},conf={n_con})"
                if n_det != n_con:
                    stats["mismatch"] += 1
                else:
                    stats["ok"] += 1

                lines = []
                for i, (x, y, cw, ch) in enumerate(bboxes[:n_con]):
                    rank = confirmed[i]
                    if rank not in active_ranks:
                        continue
                    cls_id = active_ranks.index(rank)
                    xc, yc, bw, bh, _ = card_to_index_bbox(x, y, cw, ch, img_w, img_h)
                    lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                with open(dst_lbl, "w") as f:
                    f.write("\n".join(lines))

        src_tag = "M" if used_model else "C"
        icon = "✓" if note == "ok" else "!"
        print(f"  [{icon}{src_tag}] {os.path.basename(abs_path):30s} {confirmed} → note={note}")

        manifest.append({
            "sample_id": sample_id,
            "src": abs_path,
            "dst": dst_img,
            "confirmed_cards": confirmed,
            "note": note,
        })

    # Save manifest summary
    manifest_path = os.path.join(args.out_dir, "manifest.jsonl")
    with open(manifest_path, "w") as f:
        for r in manifest:
            f.write(json.dumps(r) + "\n")

    det_src = f"model ({args.model})" if args.model else "OpenCV contours"
    print(f"""
Summary:
  processed   : {stats['total']}
  reused      : {stats['reused']}  (prev corrected — no annotation needed)
  ok          : {stats['ok']}   (detection count matched confirmed)
  mismatch    : {stats['mismatch']}  (need Roboflow correction)
  no_detections: {stats['no_contours']}  (need full manual annotation)
  skipped     : {stats['skipped']}
  detection src: {det_src}

Dataset written to: {args.out_dir}/
  images/train/  — {stats['total']} photos
  labels/train/  — YOLO annotations (.txt per image)
  data.yaml
  manifest.jsonl

Next: run tools/upload_to_roboflow.py
""")


if __name__ == "__main__":
    main()
