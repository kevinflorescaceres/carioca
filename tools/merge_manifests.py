#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def load_lines(path):
    p = Path(path)
    if not p.exists():
        return []
    return [l for l in p.read_text().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--synthetic', default='data/synthetic/manifest.synthetic.jsonl')
    ap.add_argument('--real', default='data/dataset/manifest.from_db.jsonl')
    ap.add_argument('--out', default='data/dataset/manifest.mixed.jsonl')
    args = ap.parse_args()

    syn = load_lines(args.synthetic)
    real = load_lines(args.real)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w', encoding='utf-8') as f:
        for line in syn + real:
            f.write(line + '\n')

    print(json.dumps({'ok': True, 'synthetic': len(syn), 'real': len(real), 'out': str(out_path), 'total': len(syn) + len(real)}))


if __name__ == '__main__':
    main()
