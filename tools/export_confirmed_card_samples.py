#!/usr/bin/env python3
import argparse
import json
import sqlite3
from pathlib import Path


def parse_json_list(value):
    try:
        data = json.loads(value or "[]")
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def normalize_image_path(path):
    image = (path or "").strip()
    if image.startswith("/"):
        image = image[1:]
    if image and not image.startswith("app/public/"):
        image = f"app/public/{image}"
    return image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="db/development.sqlite3")
    ap.add_argument("--out", default="data/dataset/manifest.confirmed.jsonl")
    args = ap.parse_args()

    db = sqlite3.connect(args.db)
    db.row_factory = sqlite3.Row

    query = """
      SELECT cts.id,
             cts.game_id,
             cts.round_id,
             cts.round_score_id,
             cts.round_number,
             cts.round_type,
             cts.player_position,
             cts.image_path,
             cts.confirmed_cards_json,
             cts.predicted_cards_json,
             cts.entry_mode,
             cts.recognition_source,
             cts.recognition_stage,
             cts.model_version,
             cts.overall_confidence,
             g.public_slug
      FROM card_training_samples cts
      -- LEFT JOIN: samples outlive deleted guest games; samples without a photo have nothing to export
      LEFT JOIN games g ON g.id = cts.game_id
      WHERE cts.image_path IS NOT NULL
      ORDER BY cts.id ASC
    """

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for row in db.execute(query):
            confirmed = parse_json_list(row["confirmed_cards_json"])
            predicted = parse_json_list(row["predicted_cards_json"])
            image = normalize_image_path(row["image_path"])
            if not image or not confirmed:
                continue

            sample = {
                "image": image,
                "cards": ",".join(str(card).upper() for card in confirmed),
                "predicted_cards": ",".join(str(card).upper() for card in predicted),
                "session_id": f"game_{row['game_id']}",
                "game_slug": row["public_slug"],
                "device_id": "unknown",
                "meta": {
                    "sample_id": row["id"],
                    "round_id": row["round_id"],
                    "round_score_id": row["round_score_id"],
                    "round_number": row["round_number"],
                    "round_type": row["round_type"],
                    "player_position": row["player_position"],
                    "entry_mode": row["entry_mode"],
                    "recognition_source": row["recognition_source"],
                    "recognition_stage": row["recognition_stage"],
                    "model_version": row["model_version"],
                    "overall_confidence": row["overall_confidence"]
                }
            }
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
            written += 1

    print(json.dumps({"ok": True, "written": written, "out": str(out_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
