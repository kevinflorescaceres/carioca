#!/usr/bin/env python3
import argparse
import json
import sqlite3
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default='db/development.sqlite3')
    ap.add_argument('--out', default='data/dataset/manifest.from_db.jsonl')
    ap.add_argument('--min-round-id', type=int, default=0)
    args = ap.parse_args()

    db = sqlite3.connect(args.db)
    db.row_factory = sqlite3.Row

    q = """
      SELECT rs.id,
             rs.round_id,
             rs.player_position,
             rs.hand_photo_path,
             rs.detected_cards_json,
             rs.entry_mode,
             r.game_id,
             r.round_number,
             r.round_type
      FROM round_scores rs
      JOIN rounds r ON r.id = rs.round_id
      WHERE rs.round_id >= ?
        AND rs.hand_photo_path IS NOT NULL
        AND rs.hand_photo_path != ''
        AND rs.detected_cards_json IS NOT NULL
        AND rs.entry_mode IN ('photo', 'manual_cards')
      ORDER BY rs.id ASC
    """

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with out_path.open('w', encoding='utf-8') as f:
        for row in db.execute(q, (args.min_round_id,)):
            cards = []
            try:
                cards = json.loads(row['detected_cards_json'] or '[]')
            except json.JSONDecodeError:
                cards = []

            if not cards:
                continue

            image = row['hand_photo_path']
            if image.startswith('/'):
                image = image[1:]
            sample = {
                'image': f"app/public/{image}" if not image.startswith('app/public/') else image,
                'cards': ','.join(cards),
                'session_id': f"game_{row['game_id']}",
                'device_id': 'unknown',
                'meta': {
                    'round_id': row['round_id'],
                    'round_number': row['round_number'],
                    'round_type': row['round_type'],
                    'player_position': row['player_position'],
                    'entry_mode': row['entry_mode']
                }
            }
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
            count += 1

    print(json.dumps({'ok': True, 'written': count, 'out': str(out_path)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
