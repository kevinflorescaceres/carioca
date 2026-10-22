#!/usr/bin/env python3
import argparse
import json
import os
import re
import statistics
import time
from pathlib import Path


RANKS = {"A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"}
SUITS = {
    "S": "S", "SPADE": "S", "SPADES": "S", "PIQUE": "S", "PIQUES": "S",
    "H": "H", "HEART": "H", "HEARTS": "H", "CORAZON": "H", "CORAZONES": "H",
    "D": "D", "DIAMOND": "D", "DIAMONDS": "D", "DIAMANTE": "D", "DIAMANTES": "D",
    "C": "C", "CLUB": "C", "CLUBS": "C", "TREBOL": "C", "TREBOLES": "C",
}


def load_rows(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def collect_images(source):
    p = Path(source)
    if p.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        return sorted(str(item) for item in p.rglob("*") if item.suffix.lower() in exts)
    return [str(p)]


def normalize_label(label):
    raw = str(label or "").upper()
    tokens = [t for t in re.split(r"[^A-Z0-9]+", raw) if t]
    compact = "".join(tokens)

    rank = None
    suit = None
    for candidate in ("10", "A", "K", "Q", "J", "9", "8", "7", "6", "5", "4", "3", "2"):
        if candidate in tokens or compact.startswith(candidate) or compact.endswith(candidate):
            rank = candidate
            break

    for token in tokens:
        if token in SUITS:
            suit = SUITS[token]
            break
    if suit is None and len(compact) >= 2 and compact[-1] in {"S", "H", "D", "C"}:
        suit = compact[-1]

    return {
        "raw": str(label),
        "rank": rank,
        "suit": suit,
        "card": f"{rank}{suit}" if rank and suit else rank,
    }


def compare_rank_sequence(expected, predicted):
    exp = [str(x).upper() for x in expected]
    pred = [p["rank"] for p in predicted if p.get("rank")]
    paired = []
    if len(pred) >= 2:
        for i in range(0, len(pred), 2):
            pair = pred[i:i + 2]
            if len(pair) == 1:
                paired.append(pair[0])
            elif pair[0] == pair[1]:
                paired.append(pair[0])
            else:
                paired.append(pair[0])
    hits = sum(1 for a, b in zip(exp, pred) if a == b)
    paired_hits = sum(1 for a, b in zip(exp, paired) if a == b)
    return {
        "expected_count": len(exp),
        "predicted_count": len(pred),
        "rank_sequence_exact": exp == pred,
        "rank_prefix_hits": hits,
        "corner_pair_predicted_count": len(paired),
        "corner_pair_rank_sequence_exact": exp == paired,
        "corner_pair_rank_prefix_hits": paired_hits,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to a YOLO .pt/.onnx model or model id accepted by Ultralytics.")
    ap.add_argument("--source", help="Image or directory. Ignored when --manifest is provided unless rows lack image.")
    ap.add_argument("--manifest", help="Optional JSONL manifest with image and expected_cards.")
    ap.add_argument("--out-jsonl", default="data/eval/yolo_card_predictions.jsonl")
    ap.add_argument("--summary", default="data/eval/yolo_card_summary.json")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    yolo_config_dir = Path("data/eval/.ultralytics").resolve()
    yolo_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_config_dir))

    try:
        from ultralytics import YOLO
    except Exception as exc:
        print(json.dumps({
            "ok": False,
            "error": "ultralytics_missing",
            "detail": str(exc),
            "hint": ".venv/bin/python -m pip install -r requirements-yolo.txt",
        }))
        raise SystemExit(1)

    rows = load_rows(args.manifest) if args.manifest else []
    if not rows:
        if not args.source:
            print(json.dumps({"ok": False, "error": "Provide --manifest or --source"}))
            raise SystemExit(1)
        rows = [{"image": image} for image in collect_images(args.source)]

    model = YOLO(args.model)
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    latencies = []
    exact_hits = 0
    corner_pair_exact_hits = 0
    comparable = 0
    processed = 0

    with out_jsonl.open("w", encoding="utf-8") as out:
        for row in rows:
            image = row.get("image") or row.get("source")
            if not image or not Path(image).exists():
                continue

            started = time.perf_counter()
            results = model.predict(image, conf=args.conf, imgsz=args.imgsz, verbose=False)
            elapsed_ms = (time.perf_counter() - started) * 1000
            latencies.append(elapsed_ms)

            detections = []
            result = results[0]
            names = result.names or {}
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    cls_idx = int(box.cls.item())
                    label = names.get(cls_idx, str(cls_idx))
                    normalized = normalize_label(label)
                    xyxy = [round(float(v), 2) for v in box.xyxy[0].tolist()]
                    detections.append({
                        **normalized,
                        "confidence": round(float(box.conf.item()), 4),
                        "bbox": xyxy,
                    })

            detections.sort(key=lambda item: (item["bbox"][0], item["bbox"][1]))
            expected = row.get("expected_cards") or []
            comparison = compare_rank_sequence(expected, detections) if expected else None
            if comparison:
                comparable += 1
                if comparison["rank_sequence_exact"]:
                    exact_hits += 1
                if comparison["corner_pair_rank_sequence_exact"]:
                    corner_pair_exact_hits += 1

            out_row = {
                "image": image,
                "expected_cards": expected,
                "detections": detections,
                "latency_ms": round(elapsed_ms, 2),
                "comparison": comparison,
            }
            out.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            processed += 1

    summary = {
        "ok": True,
        "model": args.model,
        "processed": processed,
        "comparable": comparable,
        "rank_sequence_accuracy": round(exact_hits / comparable, 4) if comparable else None,
        "corner_pair_rank_sequence_accuracy": round(corner_pair_exact_hits / comparable, 4) if comparable else None,
        "latency_ms_p50": round(statistics.median(latencies), 2) if latencies else None,
        "latency_ms_p95": round(statistics.quantiles(latencies, n=20)[18], 2) if len(latencies) >= 20 else None,
        "out_jsonl": str(out_jsonl),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**summary, "summary": str(summary_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
