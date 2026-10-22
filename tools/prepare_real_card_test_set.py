#!/usr/bin/env python3
import argparse
import json
import random
import shutil
from pathlib import Path


def load_rows(path):
    source = Path(path)
    if not source.exists():
        return []
    return [json.loads(line) for line in source.read_text().splitlines() if line.strip()]


def parse_cards(value):
    return [part.strip().upper() for part in str(value or "").split(",") if part.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/dataset/manifest.confirmed.jsonl")
    ap.add_argument("--out-dir", default="data/eval/real_cards")
    ap.add_argument("--out-manifest", default="data/eval/real_cards/manifest.jsonl")
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = []
    for row in load_rows(args.manifest):
        image = Path(row.get("image", ""))
        cards = parse_cards(row.get("cards"))
        if image.exists() and cards:
            rows.append({**row, "image": str(image), "expected_cards": cards})

    random.seed(args.seed)
    random.shuffle(rows)
    selected = rows[: args.limit] if args.limit > 0 else rows

    out_dir = Path(args.out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = Path(args.out_manifest)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with out_manifest.open("w", encoding="utf-8") as mf:
        for idx, row in enumerate(selected, start=1):
            src = Path(row["image"])
            suffix = src.suffix.lower() or ".jpg"
            dst = images_dir / f"real_{idx:04d}{suffix}"
            shutil.copy2(src, dst)

            out_row = {
                "image": str(dst),
                "expected_cards": row["expected_cards"],
                "expected_rank_sequence": ",".join(row["expected_cards"]),
                "source_image": str(src),
                "session_id": row.get("session_id"),
                "device_id": row.get("device_id"),
                "game_slug": row.get("game_slug"),
                "meta": row.get("meta", {}),
            }
            mf.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            written += 1

    print(json.dumps({
        "ok": True,
        "available": len(rows),
        "written": written,
        "out_manifest": str(out_manifest),
        "images_dir": str(images_dir),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
