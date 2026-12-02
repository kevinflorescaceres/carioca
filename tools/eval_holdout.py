#!/usr/bin/env python3
"""
Evaluate an ONNX model on a manifest through the production code path (lib/card_recognizer_yolo.py,
same thresholds as the sidecar), so the numbers match what players get.

Card order doesn't matter for scoring, so a hand counts as correct when the predicted ranks
match the confirmed ones as a multiset. Also reports per-card precision/recall and the
latency of a warm session (the first call, which pays session warm-up, is excluded).

Usage:
  .venv/bin/python tools/eval_holdout.py --model models/card_rank_yolo_v5.onnx \
    --manifest data/eval/holdout/manifest.jsonl
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib"))
from card_recognizer_yolo import detect_with_session, load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", default="data/eval/holdout/manifest.jsonl")
    ap.add_argument("--out", help="Optional JSONL with one prediction per image")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.manifest) if line.strip()]
    sess = load_model(args.model)
    detect_with_session(rows[0]["image"], sess)  # warm-up

    exact = tp = fp = fn = 0
    latencies, out = [], []
    for row in rows:
        start = time.perf_counter()
        results, err = detect_with_session(row["image"], sess)
        latencies.append((time.perf_counter() - start) * 1000)
        pred = Counter(r["rank"] for r in (results or []))
        exp = Counter(row["expected_cards"])
        hit = sum((pred & exp).values())
        tp += hit
        fp += sum(pred.values()) - hit
        fn += sum(exp.values()) - hit
        exact += pred == exp
        out.append({"image": row["image"], "expected": row["expected_cards"],
                    "predicted": [r["rank"] for r in (results or [])], "error": err})

    latencies.sort()
    pct = lambda p: round(latencies[min(len(latencies) - 1, int(p * len(latencies)))], 1)
    summary = {
        "model": args.model, "manifest": args.manifest, "images": len(rows),
        "hand_exact": round(exact / len(rows), 3),
        "card_precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
        "card_recall": round(tp / (tp + fn), 3) if tp + fn else 0.0,
        "latency_ms_p50": pct(0.5), "latency_ms_p95": pct(0.95),
    }
    if args.out:
        with open(args.out, "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
