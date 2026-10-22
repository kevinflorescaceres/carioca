#!/usr/bin/env python3
import argparse
import json
import math
import subprocess
from pathlib import Path


def parse_cards(csv_text):
    if not csv_text:
        return []
    return [x.strip().upper() for x in csv_text.split(',') if x.strip()]


def percentile(values, q):
    if not values:
        return 0
    v = sorted(values)
    if len(v) == 1:
        return v[0]
    pos = (len(v) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return v[lo]
    frac = pos - lo
    return v[lo] + (v[hi] - v[lo]) * frac


def run_detector(python_bin, recognizer_script, image_path):
    cmd = [python_bin, str(recognizer_script), str(image_path)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return {"cards": [], "error": p.stderr[:200], "latency_ms": 0, "stage_used": "error"}
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"cards": [], "error": "invalid_json", "latency_ms": 0, "stage_used": "error"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="JSONL with fields: image, cards")
    ap.add_argument("--python-bin", default="python3")
    ap.add_argument("--recognizer", default="lib/card_recognizer_opencv.py")
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.manifest).read_text().splitlines() if line.strip()]
    recognizer = Path(args.recognizer)

    image_exact = 0
    total_card_gt = 0
    total_card_hit = 0
    total_card_pred = 0
    ghost_cards = 0
    latencies = []
    stage_counts = {}

    for row in rows:
      gt = parse_cards(row.get("cards", ""))
      pred_data = run_detector(args.python_bin, recognizer, Path(row["image"]))
      pred = [str(c).upper() for c in pred_data.get("cards", [])]

      if pred == gt:
          image_exact += 1

      total_card_gt += len(gt)
      total_card_pred += len(pred)
      total_card_hit += sum(1 for i in range(min(len(gt), len(pred))) if gt[i] == pred[i])
      if len(pred) > len(gt):
          ghost_cards += (len(pred) - len(gt))

      latencies.append(int(pred_data.get("latency_ms", 0) or 0))
      stage = pred_data.get("stage_used", "unknown")
      stage_counts[stage] = stage_counts.get(stage, 0) + 1

    n = max(1, len(rows))
    image_acc = image_exact / n
    card_acc = total_card_hit / max(1, total_card_gt)
    fpr_ghost = ghost_cards / max(1, total_card_pred)
    p50 = percentile(latencies, 0.50)
    p95 = percentile(latencies, 0.95)

    report = {
      "samples": len(rows),
      "image_exact_acc": round(image_acc, 4),
      "card_acc": round(card_acc, 4),
      "ghost_fpr": round(fpr_ghost, 4),
      "latency_ms_p50": int(round(p50)),
      "latency_ms_p95": int(round(p95)),
      "stage_counts": stage_counts,
      "notes": [
          "image_exact_acc: porcentaje de fotos con TODAS las cartas correctas.",
          "card_acc: acierto por carta en orden izquierda->derecha.",
          "ghost_fpr: fracción de cartas extra inventadas por el detector.",
          "latency_ms_p50/p95: mediana y cola alta de latencia (menor es mejor)."
      ]
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
