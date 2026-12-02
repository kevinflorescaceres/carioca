#!/usr/bin/env python3
"""
Build a held-out test set from confirmed production photos that no training set contains.

The old test set (data/eval/real_cards) is inside every training set (v3, v4 and v5 were all
trained on it), so it measures memory, not generalization. This script takes the confirmed
samples from `card_training_samples`, drops every photo that visually matches an image in the
training directories (Roboflow re-encodes and resizes, so bytes can't be compared), drops
near-duplicates within the set, and writes data/eval/holdout/{images/,manifest.jsonl}.

Re-run it after each training round, passing that round's training directories.

Usage:
  .venv/bin/python tools/build_holdout_set.py \
    --train-dir data/roboflow_corrected --train-dir data/roboflow_corrected_v4 \
    --train-dir data/roboflow_corrected_v5
"""
import argparse
import glob
import json
import os
import shutil
import sqlite3

import cv2
import numpy as np

SIZE = 32
MATCH = 0.93  # cosine similarity of 32x32 grayscale thumbnails that counts as the same photo


def signature(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    v = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v -= v.mean()
    n = np.linalg.norm(v)
    return v / n if n else None


def rotations(sig):
    square = sig.reshape(SIZE, SIZE)
    return [np.rot90(square, k).ravel() for k in range(4)]


def best_match(sig, matrix):
    if matrix is None or len(matrix) == 0:
        return 0.0
    return max(float((matrix @ r).max()) for r in rotations(sig))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="db/development.sqlite3")
    ap.add_argument("--uploads", default="app/public")
    ap.add_argument("--train-dir", action="append", required=True)
    ap.add_argument("--out-dir", default="data/eval/holdout")
    args = ap.parse_args()

    train = []
    for d in args.train_dir:
        for p in glob.glob(os.path.join(d, "**", "*"), recursive=True):
            if p.lower().endswith((".jpg", ".jpeg", ".png")):
                s = signature(p)
                if s is not None:
                    train.append(s)
    train_m = np.stack(train) if train else None

    db = sqlite3.connect(args.db)
    rows = db.execute(
        "SELECT id, game_id, round_id, image_path, confirmed_cards_json FROM card_training_samples "
        "WHERE image_path IS NOT NULL AND confirmed_cards_json NOT IN ('', '[]') ORDER BY id"
    ).fetchall()

    shutil.rmtree(args.out_dir, ignore_errors=True)
    os.makedirs(os.path.join(args.out_dir, "images"))
    kept, kept_sigs = [], []
    skipped = {"missing": 0, "in_training": 0, "duplicate": 0}
    for sample_id, game_id, round_id, image_path, cards_json in rows:
        src = os.path.join(args.uploads, image_path.lstrip("/"))
        sig = signature(src) if os.path.exists(src) else None
        if sig is None:
            skipped["missing"] += 1
            continue
        if best_match(sig, train_m) > MATCH:
            skipped["in_training"] += 1
            continue
        if kept_sigs and best_match(sig, np.stack(kept_sigs)) > MATCH:
            skipped["duplicate"] += 1
            continue
        cards = [str(c).upper() for c in json.loads(cards_json)]
        name = f"hold_{len(kept) + 1:04d}{os.path.splitext(src)[1].lower()}"
        dst = os.path.join(args.out_dir, "images", name)
        shutil.copy2(src, dst)
        kept_sigs.append(sig)
        kept.append({
            "image": dst, "expected_cards": cards, "source_image": src,
            "meta": {"sample_id": sample_id, "game_id": game_id, "round_id": round_id},
        })

    with open(os.path.join(args.out_dir, "manifest.jsonl"), "w") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")
    print(json.dumps({"samples": len(rows), "kept": len(kept), "skipped": skipped,
                      "train_images": len(train)}))


if __name__ == "__main__":
    main()
