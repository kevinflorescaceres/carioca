#!/usr/bin/env python3
"""
Convert a synthetic manifest (JSONL with bbox_index labels) to a YOLO dataset.

Output structure:
  <out-dir>/
    images/train/   ← symlinks or copies of source images
    images/val/
    labels/train/   ← .txt files with YOLO annotations
    labels/val/
    data.yaml       ← dataset config for ultralytics
"""
import argparse
import json
import random
import shutil
from pathlib import Path

try:
    from PIL import Image as _PILImage
    def _img_size(path):
        with _PILImage.open(path) as im:
            return im.size  # (w, h)
except ImportError:
    def _img_size(path):
        return (IMG_W, IMG_H)

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "JOKER"]
RANK_TO_IDX = {r: i for i, r in enumerate(RANKS)}

IMG_W, IMG_H = 640, 853  # default synthetic image size (640×853 JPEG)


def bbox_to_yolo(bbox, img_w=IMG_W, img_h=IMG_H):
    x1, y1, x2, y2 = bbox
    xc = (x1 + x2) / 2.0 / img_w
    yc = (y1 + y2) / 2.0 / img_h
    w  = (x2 - x1) / img_w
    h  = (y2 - y1) / img_h
    return xc, yc, w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/yolo/manifest.all.jsonl")
    ap.add_argument("--out-dir",  default="data/yolo")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows, skipped = [], 0
    for l in Path(args.manifest).read_text().splitlines():
        l = l.strip()
        if not l:
            continue
        try:
            rows.append(json.loads(l))
        except json.JSONDecodeError:
            skipped += 1
    if skipped:
        print(f"[warn] skipped {skipped} malformed manifest lines", file=__import__('sys').stderr)
    random.seed(args.seed)
    random.shuffle(rows)

    # Group by session_id to avoid leakage between splits
    groups = {}
    for row in rows:
        sid = row.get("session_id", "default")
        groups.setdefault(sid, []).append(row)

    session_ids = list(groups.keys())
    random.shuffle(session_ids)
    n_val = max(1, int(len(session_ids) * args.val_ratio))
    val_sessions = set(session_ids[:n_val])

    out = Path(args.out_dir)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {"train": 0, "val": 0, "skipped": 0}

    for sid, sid_rows in groups.items():
        split = "val" if sid in val_sessions else "train"
        for row in sid_rows:
            src_img = Path(row["image"])
            if not src_img.exists():
                stats["skipped"] += 1
                continue

            labels = row.get("labels", [])
            actual_w, actual_h = _img_size(src_img)
            yolo_lines = []
            for lab in labels:
                rank = str(lab.get("rank", "")).upper()
                if rank not in RANK_TO_IDX:
                    continue
                bbox = lab.get("bbox_index")
                if not bbox or len(bbox) != 4:
                    continue
                xc, yc, w, h = bbox_to_yolo(bbox, img_w=actual_w, img_h=actual_h)
                # Skip degenerate boxes
                if w <= 0 or h <= 0 or xc <= 0 or yc <= 0:
                    continue
                yolo_lines.append(f"{RANK_TO_IDX[rank]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

            if not yolo_lines:
                stats["skipped"] += 1
                continue

            dst_img = out / "images" / split / src_img.name
            shutil.copy2(src_img, dst_img)

            lbl_file = out / "labels" / split / (src_img.stem + ".txt")
            lbl_file.write_text("\n".join(yolo_lines) + "\n")
            stats[split] += 1

    # Write data.yaml
    yaml_path = out / "data.yaml"
    yaml_path.write_text(f"""\
path: {out.resolve()}
train: images/train
val:   images/val

nc: {len(RANKS)}
names: {RANKS}
""")

    print(json.dumps({
        "ok": True,
        "train": stats["train"],
        "val": stats["val"],
        "skipped": stats["skipped"],
        "data_yaml": str(yaml_path),
    }, indent=2))


if __name__ == "__main__":
    main()
