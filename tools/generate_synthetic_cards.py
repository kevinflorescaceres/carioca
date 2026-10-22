#!/usr/bin/env python3
import argparse
import json
import math
import random
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
except Exception:
    print(json.dumps({"ok": False, "error": "Pillow missing. Install with: pip install pillow"}))
    raise SystemExit(1)

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "JOKER"]


def rand_bg(w, h):
    img = Image.new("RGBA", (w, h), (random.randint(20, 90), random.randint(30, 110), random.randint(20, 90), 255))
    dr = ImageDraw.Draw(img)
    for _ in range(20):
        x1, y1 = random.randint(0, w), random.randint(0, h)
        x2, y2 = x1 + random.randint(40, 240), y1 + random.randint(20, 140)
        c = tuple(random.randint(30, 150) for _ in range(3))
        dr.ellipse([x1, y1, x2, y2], fill=(*c, 255))
    return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 1.2)))


SUITS = ["♠", "♥", "♦", "♣"]


def draw_joker_card(w=220, h=320):
    """Joker card: 'JOKER' printed vertically in index corner (no suit), purple color."""
    c = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    dr = ImageDraw.Draw(c)
    dr.rounded_rectangle([2, 2, w - 2, h - 2], radius=16, outline=(25, 25, 25), width=3)
    # Colorful diagonal stripe to make Joker visually distinct from face cards
    dr.polygon([(0, 0), (w // 2, 0), (0, h // 2)], fill=(220, 190, 40, 180))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    # Draw each letter of "JOKER" stacked vertically in the index corner
    color = (120, 20, 160)  # purple — distinctive vs black (spades/clubs) and red (hearts/diamonds)
    for letter_i, letter in enumerate("JOKER"):
        dr.text((10, 8 + letter_i * 20), letter, fill=color, font=font)
    return c


def draw_card(rank, suit=None, w=220, h=320):
    if rank == "JOKER":
        return draw_joker_card(w, h)
    if suit is None:
        suit = random.choice(SUITS)
    c = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    dr = ImageDraw.Draw(c)
    dr.rounded_rectangle([2, 2, w - 2, h - 2], radius=16, outline=(25, 25, 25), width=3)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 56)
        small = ImageFont.truetype("DejaVuSans-Bold.ttf", 30)
    except Exception:
        font = ImageFont.load_default()
        small = ImageFont.load_default()

    color = (190, 35, 35) if suit in {"♥", "♦"} else (20, 20, 20)
    dr.text((16, 10), rank, fill=color, font=font)
    dr.text((16, 68), suit, fill=color, font=small)
    return c


def rotate_with_bbox(card, angle):
    return card.rotate(angle, expand=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/synthetic/images")
    ap.add_argument("--manifest", default="data/synthetic/manifest.synthetic.jsonl")
    ap.add_argument("--samples", type=int, default=600)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = Path(args.manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)

    print(f"Generating {args.samples} synthetic images → {out_dir}", flush=True)
    with manifest.open("w", encoding="utf-8") as mf:
        for i in range(args.samples):
            if i % 500 == 0:
                print(f"  {i}/{args.samples}...", flush=True)
            w, h = 640, 853  # smaller = faster save; YOLO letterboxes to 640 anyway
            bg = rand_bg(w, h)
            n = random.randint(2, 12)  # up to 12 cards per hand
            cards = [random.choice(RANKS) for _ in range(n)]

            labels = []
            two_rows = random.random() < 0.30 and n >= 4

            if two_rows:
                # Split cards roughly evenly between two rows
                split = random.randint(n // 2 - 1, n // 2 + 1)
                split = max(2, min(split, n - 2))
                rows = [cards[:split], cards[split:]]
                row_y_bases = [
                    random.randint(280, 420),
                    random.randint(530, 680),
                ]
                for row_cards, y_base in zip(rows, row_y_bases):
                    x = random.randint(20, 80)
                    for rank in row_cards:
                        suit = SUITS[i % 4]
                        card = draw_card(rank, suit=suit)
                        angle = random.uniform(-12, 12)
                        card = rotate_with_bbox(card, angle)
                        cw, ch = card.size
                        y = y_base + random.randint(-20, 20)
                        if x + cw + 10 > w:
                            break
                        bg.alpha_composite(card, (x, y))
                        labels.append({"rank": rank, "bbox_card": [x, y, x + cw, y + ch], "bbox_index": [x, y, x + int(cw * 0.26), y + int(ch * 0.26)]})
                        x += int(cw * random.uniform(0.45, 0.75))
            else:
                x = random.randint(30, 120)
                y_base = random.randint(420, 760)
                for idx, rank in enumerate(cards):
                    # Cycle suits so every 4 consecutive cards of the same rank cover ♠♥♦♣
                    suit = SUITS[i % 4]
                    card = draw_card(rank, suit=suit)
                    angle = random.uniform(-18, 18)
                    card = rotate_with_bbox(card, angle)
                    cw, ch = card.size
                    y = y_base + random.randint(-30, 30)
                    if x + cw + 20 > w:
                        break
                    bg.alpha_composite(card, (x, y))
                    labels.append({"rank": rank, "bbox_card": [x, y, x + cw, y + ch], "bbox_index": [x, y, x + int(cw * 0.26), y + int(ch * 0.26)]})
                    x += int(cw * random.uniform(0.5, 0.8))

            if random.random() < 0.4:
                bg = bg.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.4, 1.8)))

            img_name = f"syn_{i:05d}.jpg"
            img_path = out_dir / img_name
            bg.convert("RGB").save(img_path, format="JPEG", quality=88)

            row = {
                "image": str(img_path),
                "cards": ",".join([l["rank"] for l in labels]),
                "session_id": f"synthetic_batch_{i // 50}",
                "device_id": "synthetic",
                "layout": "two_rows" if two_rows else "single_row",
                "labels": labels
            }
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")
            mf.flush()

    print(json.dumps({"ok": True, "samples": args.samples, "manifest": str(manifest)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
