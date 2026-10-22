#!/usr/bin/env python3
import json
import os
import subprocess
import sys
import tempfile
import time


def fail(msg):
    print(json.dumps({
        "error": msg,
        "cards": [],
        "cards_detected": [],
        "overall_confidence": 0.0,
        "frame_confidence": 0.0,
        "card_confidences": [],
        "per_card_conf": [],
        "stage_used": "error",
        "model_version": "opencv+tesseract-v3",
        "stable_frames": 1,
        "latency_ms": 0,
        "n_cards_expected": None,
        "n_cards_pred": 0,
    }))
    sys.exit(0)


def normalize_rank(text):
    t = ''.join(ch for ch in text.upper() if ch.isalnum())
    if t in {"1O", "IO", "O1", "OI"}:
        t = "10"
    if t in {"I", "L"}:
        t = "J"
    if t == "S":
        t = "5"
    if t in {"10", "A", "J", "Q", "K"}:
        return t
    if len(t) == 1 and t in "23456789":
        return t
    return None


def tesseract_rank(img_path, psm="10"):
    cmd = [
        "tesseract", img_path, "stdout", "--psm", psm, "-l", "eng", "tsv",
        "-c", "tessedit_char_whitelist=0123456789AJQKILO",
        "-c", "user_defined_dpi=300",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return None, 0.0, p.stderr[:200]

    best_rank, best_conf = None, -1.0
    for line in p.stdout.splitlines()[1:]:
        cols = line.split('\t')
        if len(cols) < 12 or cols[0] != '5':
            continue
        text = cols[11].strip()
        if not text:
            continue
        rank = normalize_rank(text)
        if not rank:
            continue
        try:
            conf = float(cols[10])
        except Exception:
            conf = 0.0
        if conf > best_conf:
            best_rank, best_conf = rank, conf

    if best_rank is None:
        return None, 0.0, p.stdout[:200]
    return best_rank, best_conf, p.stdout[:200]


def deskew_roi(img):
    import cv2
    import numpy as np
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    rows, cols = np.where(thresh > 0)
    if len(rows) < 20:
        return img
    coords = np.column_stack([cols, rows]).astype("float32")
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    if abs(angle) < 1.0:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def best_rank_from_roi(roi, quick=False):
    import cv2
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi.copy()
    g = deskew_roi(g)
    if quick:
        # Fallback context: one PSM, one variant — minimize Tesseract calls
        variants = {"gray": g}
        psms = ["8"]
    else:
        variants = {
            "gray": g,
            "thresh": cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
        }
        psms = ["8", "10"]  # PSM 8 = word (reads "10" correctly); PSM 10 = single char
    best_rank, best_conf, best_dbg = None, -1.0, ""

    for variant_name, variant_img in variants.items():
        scaled = cv2.resize(variant_img, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            tmp = f.name
        cv2.imwrite(tmp, scaled)
        for psm in psms:
            rank, conf, dbg = tesseract_rank(tmp, psm=psm)
            if rank is not None and conf > best_conf:
                best_rank, best_conf, best_dbg = rank, conf, f"{variant_name}/psm{psm}:{dbg}"
        os.unlink(tmp)

    return best_rank, best_conf, best_dbg


def extract_index_roi(card_like_region):
    h, w = card_like_region.shape[:2]
    return card_like_region[0:max(20, int(h * 0.23)), 0:max(20, int(w * 0.20))]


def pick_spatially_separated(candidates, max_cards=2, min_dx=80):
    selected = []
    for cand in sorted(candidates, key=lambda c: c["conf"], reverse=True):
        if all(abs(cand["x"] - s["x"]) >= min_dx for s in selected):
            selected.append(cand)
        if len(selected) >= max_cards:
            break
    return sorted(selected, key=lambda c: c["x"])


def estimate_card_count(image):
    import cv2
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)), iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    count = 0
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch
        if area < (h * w) * 0.01:
            continue
        ratio = cw / float(max(ch, 1))
        if ratio < 0.4:
            continue
        if ratio > 1.0:
            # merged blob of adjacent cards
            approx_cards = max(1, min(4, int(round(ratio / 0.65))))
            count += approx_cards
        else:
            count += 1
    return max(1, min(6, count))


def candidate_index_rois(card_like_region):
    h, w = card_like_region.shape[:2]
    rois = []
    boxes = [
        (0.00, 0.00, 0.23, 0.20),
        (0.00, 0.00, 0.28, 0.24),
        (0.02, 0.00, 0.30, 0.24),
        (0.00, 0.02, 0.30, 0.24),
        (0.03, 0.03, 0.32, 0.26),
    ]
    for y0p, x0p, hp, wp in boxes:
        y0 = int(h * y0p)
        x0 = int(w * x0p)
        y1 = min(h, y0 + max(20, int(h * hp)))
        x1 = min(w, x0 + max(20, int(w * wp)))
        if y1 > y0 and x1 > x0:
            rois.append(card_like_region[y0:y1, x0:x1])
    return rois


def run_grid_fallback(image, max_cards=4):
    import cv2
    h, w = image.shape[:2]
    expected_cards = max(1, min(max_cards, estimate_card_count(image)))
    scan_h = int(h * 0.62)
    win_w = max(95, int(w * 0.22))
    win_h = max(125, int(h * 0.31))
    # banded search: lower latency and fewer false positives than dense grid
    band_w = max(70, int(w / float(expected_cards)))
    candidates = []
    debug_rows = []

    y_candidates = [0, int(h * 0.03), int(h * 0.07)]
    for band_idx in range(expected_cards):
        x_base = int(band_idx * band_w)
        x_candidates = [x_base, x_base + int(band_w * 0.12), x_base + int(band_w * 0.24)]
        best_in_band = None
        for y0 in y_candidates:
            for x0 in x_candidates:
                if x0 + win_w > w or y0 + win_h > scan_h:
                    continue
                win = image[y0:y0 + win_h, x0:x0 + win_w]
                best_rank, best_conf = None, -1.0
                for roi in candidate_index_rois(win):
                    rank, conf, _dbg = best_rank_from_roi(roi)
                    if rank is not None and conf > best_conf:
                        best_rank, best_conf = rank, conf
                if best_rank is None:
                    continue
                cur = {"rank": best_rank, "conf": best_conf, "x": x0 + (win_w // 2)}
                if best_in_band is None or cur["conf"] > best_in_band["conf"]:
                    best_in_band = cur
        if best_in_band and best_in_band["conf"] >= 30.0:
            candidates.append(best_in_band)

    if not candidates:
        return None

    chosen = pick_spatially_separated(candidates, max_cards=expected_cards, min_dx=max(45, int(w * 0.07)))
    cards = [c["rank"] for c in chosen]
    confidences = [round(max(0.0, min(c["conf"] / 100.0, 1.0)), 3) for c in chosen]
    for i, c in enumerate(chosen, start=1):
        debug_rows.append(f"grid#{i} x={c['x']} conf={c['conf']:.1f} rank={c['rank']}")
    overall = sum(confidences) / len(confidences)
    return {
        "cards": cards,
        "cards_detected": [
            {"bbox": None, "rank": c["rank"], "rank_conf": round(max(0.0, min(c["conf"] / 100.0, 1.0)), 3), "card_conf": round(max(0.0, min(c["conf"] / 100.0, 1.0)), 3)}
            for c in chosen
        ],
        "card_confidences": confidences,
        "per_card_conf": confidences,
        "overall_confidence": round(overall, 3),
        "frame_confidence": round(overall, 3),
        "raw_text_summary": f"expected={expected_cards} | " + " | ".join(debug_rows)[:500],
        "error": "Usado fallback por rejilla",
        "stage_used": "grid",
        "model_version": "opencv+tesseract-v3",
        "stable_frames": 1,
        "latency_ms": 0,
        "n_cards_expected": expected_cards,
        "n_cards_pred": len(cards),
    }


def run_region_proposal_fallback(image, max_cards=4):
    import cv2
    import numpy as np

    h, w = image.shape[:2]
    expected_cards = max(1, min(max_cards, estimate_card_count(image)))

    # Card indices appear in the top portion of the fan; cap at 40% to reduce noise
    scan_h = int(h * 0.40)
    roi_img = image[:scan_h]

    gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Adaptive threshold handles variable lighting better than global Otsu
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 15, 4)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    char_boxes = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        # Tighter size filter: card rank glyphs are at least 12px tall on mobile photos
        if bh < 12 or bh > 70 or bw < 5 or bw > 65 or bw * bh < 120:
            continue
        char_boxes.append((x, y, bw, bh))

    if not char_boxes:
        return None

    # Group nearby blobs into per-card index regions
    char_boxes.sort(key=lambda b: b[0])
    merge_dx = max(35, int(w * 0.05))
    merge_dy = max(25, int(scan_h * 0.08))

    groups = []
    for x, y, bw, bh in char_boxes:
        cx, cy = x + bw / 2.0, y + bh / 2.0
        merged = False
        for group in groups:
            if abs(cx - group["cx"]) < merge_dx and abs(cy - group["cy"]) < merge_dy:
                group["boxes"].append((x, y, bw, bh))
                group["x0"] = min(group["x0"], x)
                group["y0"] = min(group["y0"], y)
                group["x1"] = max(group["x1"], x + bw)
                group["y1"] = max(group["y1"], y + bh)
                group["cx"] = (group["x0"] + group["x1"]) / 2.0
                group["cy"] = (group["y0"] + group["y1"]) / 2.0
                merged = True
                break
        if not merged:
            groups.append({
                "boxes": [(x, y, bw, bh)],
                "x0": x, "y0": y, "x1": x + bw, "y1": y + bh,
                "cx": cx, "cy": cy,
            })

    # Cap groups to limit Tesseract calls; prefer larger regions (more likely to be card indices)
    if len(groups) > 25:
        groups.sort(key=lambda g: (g["x1"] - g["x0"]) * (g["y1"] - g["y0"]), reverse=True)
        groups = groups[:25]

    pad = 10
    candidates = []
    for group in groups:
        x0 = max(0, group["x0"] - pad)
        y0 = max(0, group["y0"] - pad)
        x1 = min(w, group["x1"] + pad)
        y1 = min(scan_h, group["y1"] + pad)
        win = roi_img[y0:y1, x0:x1]
        if win.size == 0 or win.shape[0] < 6 or win.shape[1] < 5:
            continue
        rank, conf, _ = best_rank_from_roi(win, quick=True)
        if rank is not None and conf > 15.0:
            candidates.append({"rank": rank, "conf": conf, "x": group["cx"]})

    if not candidates:
        return None

    min_dx = max(45, int(w * 0.07))
    chosen = pick_spatially_separated(candidates, max_cards=expected_cards, min_dx=min_dx)
    if not chosen:
        return None

    cards = [c["rank"] for c in chosen]
    confidences = [round(max(0.0, min(c["conf"] / 100.0, 1.0)), 3) for c in chosen]
    overall = sum(confidences) / len(confidences)
    return {
        "cards": cards,
        "cards_detected": [
            {"bbox": None, "rank": c["rank"],
             "rank_conf": round(max(0.0, min(c["conf"] / 100.0, 1.0)), 3),
             "card_conf": round(max(0.0, min(c["conf"] / 100.0, 1.0)), 3)}
            for c in chosen
        ],
        "card_confidences": confidences,
        "per_card_conf": confidences,
        "overall_confidence": round(overall, 3),
        "frame_confidence": round(overall, 3),
        "raw_text_summary": f"region_proposal: {len(groups)} regions → {len(candidates)} hits → {len(cards)} selected",
        "error": "Fallback por propuesta de regiones",
        "stage_used": "region_proposal",
        "model_version": "opencv+tesseract-v3",
        "stable_frames": 1,
        "latency_ms": 0,
        "n_cards_expected": expected_cards,
        "n_cards_pred": len(cards),
    }


def order_quad(pts):
    pts = pts.reshape(4, 2).astype("float32")
    s = pts.sum(axis=1)
    diff = pts[:, 0] - pts[:, 1]
    tl = pts[s.argmin()]
    br = pts[s.argmax()]
    tr = pts[diff.argmax()]
    bl = pts[diff.argmin()]
    return [tl, tr, br, bl]


def detect_cards(image_path, debug=False):
    start_ts = time.perf_counter()
    try:
        import cv2
        import numpy as np
    except Exception:
        fail("OpenCV (cv2) no está instalado en el servidor")

    image = cv2.imread(image_path)
    if image is None:
        fail("No se pudo leer la imagen")

    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    card_polys = []

    def add_candidate(poly):
        x, y, cw, ch = cv2.boundingRect(poly)
        area = cv2.contourArea(poly)
        min_area = (h * w) * 0.015
        max_area = (h * w) * 0.7
        if area < min_area or area > max_area:
            return
        ratio = cw / float(max(ch, 1))
        if ratio < 0.42 or ratio > 1.9:
            return
        # If two adjacent cards merge into a wide blob, split it in two boxes.
        if ratio > 0.9:
            mid = x + cw // 2
            left_box = np.array([[[x, y]], [[mid, y]], [[mid, y + ch]], [[x, y + ch]]], dtype="int32")
            right_box = np.array([[[mid, y]], [[x + cw, y]], [[x + cw, y + ch]], [[mid, y + ch]]], dtype="int32")
            card_polys.append(left_box)
            card_polys.append(right_box)
            return
        card_polys.append(poly)

    # Strategy 1: edge-based contour detection
    edges = cv2.Canny(blur, 45, 150)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.035 * peri, True)
        if len(approx) == 4:
            add_candidate(approx)

    # Strategy 2: bright-card mask on dark background
    if len(card_polys) < 1:
        otsu_thr, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = max(145, int(otsu_thr))
        _, mask = cv2.threshold(blur, thr, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)), iterations=2)
        contours2, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours2:
            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect).astype("int32").reshape(-1, 1, 2)
            add_candidate(box)

    # De-duplicate by x center
    if card_polys:
        dedup = []
        for poly in sorted(card_polys, key=lambda a: cv2.boundingRect(a)[0]):
            x, y, cw, ch = cv2.boundingRect(poly)
            cx = x + cw / 2.0
            if any(abs(cx - (cv2.boundingRect(p)[0] + cv2.boundingRect(p)[2] / 2.0)) < 40 for p in dedup):
                continue
            dedup.append(poly)
        card_polys = dedup

    if not card_polys:
        result = run_region_proposal_fallback(image, max_cards=4)
        if result:
            result["error"] = "Contorno no detectado; usado fallback por propuesta de regiones"
            result["latency_ms"] = int((time.perf_counter() - start_ts) * 1000)
            print(json.dumps(result))
            return
        fail("No se detectaron cartas por contorno")

    card_polys = sorted(card_polys, key=lambda a: cv2.boundingRect(a)[0])

    cards = []
    confidences = []
    debug_rows = []

    for idx, poly in enumerate(card_polys):
      tl, tr, br, bl = order_quad(poly)
      dst_w, dst_h = 280, 400
      src = np.array([tl, tr, br, bl], dtype="float32")
      dst = np.array([[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]], dtype="float32")
      M = cv2.getPerspectiveTransform(src, dst)
      warped = cv2.warpPerspective(image, M, (dst_w, dst_h))

      best_rank, best_conf, best_dbg = None, -1.0, ""
      for roi in candidate_index_rois(warped):
          rank, conf, dbg = best_rank_from_roi(roi)
          if rank is not None and conf > best_conf:
              best_rank, best_conf, best_dbg = rank, conf, dbg

      if best_rank is not None:
          cards.append(best_rank)
          confidences.append(round(max(0.0, min(best_conf / 100.0, 1.0)), 3))
          debug_rows.append(f"card#{idx+1} conf={best_conf:.1f} rank={best_rank}")
      else:
          debug_rows.append(f"card#{idx+1} rank=nil")

    if not cards:
      result = run_region_proposal_fallback(image, max_cards=4)
      if result:
          result["error"] = "Contornos detectados pero OCR falló; usado fallback por propuesta de regiones"
          result["latency_ms"] = int((time.perf_counter() - start_ts) * 1000)
          print(json.dumps(result))
          return
      fail("No se pudo leer el rango de las cartas")

    overall = sum(confidences) / len(confidences)
    out = {
      "cards": cards,
      "cards_detected": [
          {"bbox": None, "rank": cards[i], "rank_conf": confidences[i], "card_conf": confidences[i]}
          for i in range(len(cards))
      ],
      "card_confidences": confidences,
      "per_card_conf": confidences,
      "overall_confidence": round(overall, 3),
      "frame_confidence": round(overall, 3),
      "raw_text_summary": " | ".join(debug_rows)[:500],
      "error": None,
      "stage_used": "contour",
      "model_version": "opencv+tesseract-v3",
      "stable_frames": 1,
      "latency_ms": int((time.perf_counter() - start_ts) * 1000),
      "n_cards_expected": estimate_card_count(image),
      "n_cards_pred": len(cards),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        fail("Uso: card_recognizer_opencv.py <image_path>")
    detect_cards(sys.argv[1])
