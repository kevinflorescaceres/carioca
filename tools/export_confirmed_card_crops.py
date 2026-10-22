#!/usr/bin/env python3
import argparse
import json
import re
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.card_model_infer import crop_index_rois, detect_card_polys


def parse_cards(csv_text):
    return [x.strip().upper() for x in (csv_text or "").split(",") if x.strip()]


def safe_name(value):
    return re.sub(r"[^A-Z0-9_-]+", "_", value.upper())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/dataset/manifest.confirmed.jsonl")
    ap.add_argument("--out-dir", default="data/dataset/crops/confirmed")
    ap.add_argument("--out-manifest", default="data/dataset/manifest.confirmed_crops.jsonl")
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    rows = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = Path(args.out_manifest)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    mismatch = 0

    with out_manifest.open("w", encoding="utf-8") as f:
        for row in rows:
            image_path = Path(row["image"])
            cards = parse_cards(row.get("cards"))
            if not image_path.exists() or not cards:
                skipped += 1
                continue

            image = cv2.imread(str(image_path))
            if image is None:
                skipped += 1
                continue

            polys = detect_card_polys(image)
            if len(polys) != len(cards):
                mismatch += 1
                continue

            rois_per_card = crop_index_rois(image, polys)
            sample_id = row.get("meta", {}).get("sample_id", written + 1)

            for index, (rank, candidates) in enumerate(zip(cards, rois_per_card), start=1):
                if not candidates:
                    skipped += 1
                    continue

                # Use the widest index crop candidate; it gives the classifier more context.
                crop = max(candidates, key=lambda roi: roi.shape[0] * roi.shape[1])
                crop_path = out_dir / f"s{sample_id}_c{index}_{safe_name(rank)}.png"
                cv2.imwrite(str(crop_path), crop)
                h, w = crop.shape[:2]
                out_row = {
                    "image": str(crop_path),
                    "cards": rank,
                    "labels": [
                        {
                            "rank": rank,
                            "bbox_index": [0, 0, w, h],
                            "source": "confirmed_crop"
                        }
                    ],
                    "session_id": row.get("session_id", "unknown"),
                    "game_slug": row.get("game_slug"),
                    "device_id": row.get("device_id", "unknown"),
                    "meta": {
                        **row.get("meta", {}),
                        "source_image": row["image"],
                        "card_index": index,
                        "crop_kind": "index_roi"
                    }
                }
                f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                written += 1

    print(json.dumps({
        "ok": True,
        "written": written,
        "skipped": skipped,
        "contour_count_mismatch": mismatch,
        "out_manifest": str(out_manifest),
        "out_dir": str(out_dir)
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
