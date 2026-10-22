#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input_manifest", required=True)
    ap.add_argument("--out-dir", default="data/dataset/splits")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.input_manifest).read_text().splitlines() if l.strip()]
    groups = {}
    for r in rows:
        key = f"{r.get('session_id','na')}::{r.get('device_id','na')}"
        groups.setdefault(key, []).append(r)

    keys = list(groups.keys())
    random.Random(args.seed).shuffle(keys)

    n = len(keys)
    if n == 0:
        n_train = n_val = 0
    elif n == 1:
        n_train, n_val = 1, 0
    elif n == 2:
        n_train, n_val = 1, 0
    else:
        n_train = max(1, int(n * 0.7))
        n_val = max(1, int(n * 0.15))
        if n_train + n_val >= n:
            n_val = max(1, n - n_train - 1)
    train_keys = set(keys[:n_train])
    val_keys = set(keys[n_train:n_train + n_val])
    test_keys = set(keys[n_train + n_val:])

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "train": (out / "train.jsonl").open("w", encoding="utf-8"),
        "val": (out / "val.jsonl").open("w", encoding="utf-8"),
        "test": (out / "test.jsonl").open("w", encoding="utf-8"),
    }

    for key, items in groups.items():
        split = "train" if key in train_keys else ("val" if key in val_keys else "test")
        for it in items:
            files[split].write(json.dumps(it, ensure_ascii=False) + "\n")

    for f in files.values():
        f.close()

    print(json.dumps({"ok": True, "groups": n, "train": len(train_keys), "val": len(val_keys), "test": len(test_keys)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
