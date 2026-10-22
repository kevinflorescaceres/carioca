#!/usr/bin/env python3
"""
Merge Roboflow-corrected real photos with synthetic data, then retrain YOLOv8s.
Outputs models/card_rank_yolo_v5.onnx.

Usage:
  .venv/bin/python tools/retrain_with_real.py \
    --real-dir data/roboflow_corrected_v5 \
    --synth-dir data/yolo \
    --out-dir data/yolo_v5 \
    --epochs 300
"""
import argparse
import os
import random
import shutil

# Roboflow alphabetical order (JOKER sorts between J and K)
RANKS = ["10", "2", "3", "4", "5", "6", "7", "8", "9", "A", "J", "JOKER", "K", "Q"]

# Remap synthetic class IDs (old order) → new Roboflow order
OLD_RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "JOKER"]
REMAP = {old_id: RANKS.index(OLD_RANKS[old_id]) for old_id in range(len(OLD_RANKS))}


def remap_label_file(src, dst):
    lines = []
    with open(src) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            old_cls = int(parts[0])
            new_cls = REMAP[old_cls]
            lines.append(f"{new_cls} " + " ".join(parts[1:]))
    with open(dst, "w") as f:
        f.write("\n".join(lines))


def copy_real(real_dir, img_out_train, img_out_val, lbl_out_train, lbl_out_val, val_fraction=0.15):
    img_src = os.path.join(real_dir, "train", "images")
    lbl_src = os.path.join(real_dir, "train", "labels")

    images = sorted([
        f for f in os.listdir(img_src)
        if f.lower().endswith((".jpg", ".jpeg", ".png")) and "Zone" not in f
    ])
    random.seed(42)
    random.shuffle(images)
    n_val = max(1, int(len(images) * val_fraction))
    val_set = set(images[:n_val])

    print(f"  Real photos: {len(images)} total → {len(images)-n_val} train, {n_val} val")

    for fname in images:
        stem = os.path.splitext(fname)[0]
        lbl_fname = stem + ".txt"
        lbl_path = os.path.join(lbl_src, lbl_fname)

        is_val = fname in val_set
        img_dst_dir = img_out_val if is_val else img_out_train
        lbl_dst_dir = lbl_out_val if is_val else lbl_out_train

        shutil.copy2(os.path.join(img_src, fname), os.path.join(img_dst_dir, fname))

        if os.path.exists(lbl_path):
            # Real labels already use Roboflow's class order — copy as-is
            shutil.copy2(lbl_path, os.path.join(lbl_dst_dir, lbl_fname))
        else:
            open(os.path.join(lbl_dst_dir, lbl_fname), "w").close()


def copy_synthetic(synth_dir, img_out_train, lbl_out_train):
    img_src = os.path.join(synth_dir, "images", "train")
    lbl_src = os.path.join(synth_dir, "labels", "train")

    if not os.path.exists(img_src):
        print("  [warn] synthetic images not found, skipping")
        return 0

    images = sorted([
        f for f in os.listdir(img_src)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    print(f"  Synthetic images: {len(images)} → remapping class IDs to Roboflow order")

    copied = 0
    for fname in images:
        stem = os.path.splitext(fname)[0]
        lbl_fname = stem + ".txt"
        lbl_path = os.path.join(lbl_src, lbl_fname)

        dst_img = os.path.join(img_out_train, "synth_" + fname)
        dst_lbl = os.path.join(lbl_out_train, "synth_" + lbl_fname)

        shutil.copy2(os.path.join(img_src, fname), dst_img)

        if os.path.exists(lbl_path) and os.path.getsize(lbl_path) > 0:
            remap_label_file(lbl_path, dst_lbl)
        else:
            open(dst_lbl, "w").close()
        copied += 1

    return copied


def write_data_yaml(out_dir):
    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"train: {os.path.abspath(os.path.join(out_dir, 'images', 'train'))}\n")
        f.write(f"val: {os.path.abspath(os.path.join(out_dir, 'images', 'val'))}\n")
        f.write(f"nc: {len(RANKS)}\n")
        f.write(f"names: {RANKS}\n")
    return yaml_path


def train(yaml_path, out_dir, epochs, patience):
    from ultralytics import YOLO
    model = YOLO("yolov8s.pt")
    model.train(
        data=yaml_path,
        epochs=epochs,
        patience=patience,
        batch=16,
        imgsz=640,
        device="0",
        project=os.path.join(out_dir, "runs"),
        name="card_rank_v5",
        # Augmentation — degrees=90 handles fan-held cards at all angles
        degrees=90,
        perspective=0.001,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.5,
        scale=0.6,
        translate=0.1,
    )
    return model


def export_onnx(out_dir):
    import glob
    best_candidates = glob.glob(os.path.join(out_dir, "runs", "card_rank_v5", "weights", "best.pt"))
    if not best_candidates:
        raise FileNotFoundError("best.pt not found after training")
    best_pt = best_candidates[0]

    from ultralytics import YOLO
    model = YOLO(best_pt)
    model.export(format="onnx", imgsz=640, simplify=True)

    onnx_src = best_pt.replace(".pt", ".onnx")
    onnx_dst = "models/card_rank_yolo_v5.onnx"
    os.makedirs("models", exist_ok=True)
    shutil.copy2(onnx_src, onnx_dst)
    print(f"\nModel exported: {onnx_dst}")
    return onnx_dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-dir", default="data/roboflow_corrected")
    ap.add_argument("--synth-dir", default="data/yolo")
    ap.add_argument("--out-dir", default="data/yolo_v2")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=50,
                    help="Early stopping: stop if val loss doesn't improve for N epochs")
    ap.add_argument("--no-synth", action="store_true", help="Skip synthetic data")
    args = ap.parse_args()

    for split in ("train", "val"):
        os.makedirs(os.path.join(args.out_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(args.out_dir, "labels", split), exist_ok=True)

    print("Copying real photos...")
    copy_real(
        args.real_dir,
        os.path.join(args.out_dir, "images", "train"),
        os.path.join(args.out_dir, "images", "val"),
        os.path.join(args.out_dir, "labels", "train"),
        os.path.join(args.out_dir, "labels", "val"),
    )

    if not args.no_synth:
        print("Copying synthetic data...")
        n = copy_synthetic(
            args.synth_dir,
            os.path.join(args.out_dir, "images", "train"),
            os.path.join(args.out_dir, "labels", "train"),
        )
        print(f"  Copied {n} synthetic images")

    yaml_path = write_data_yaml(args.out_dir)
    print(f"data.yaml written: {yaml_path}")

    print(f"\nStarting training ({args.epochs} epochs, patience={args.patience})...")
    train(yaml_path, args.out_dir, args.epochs, args.patience)

    print("\nExporting ONNX...")
    onnx_path = export_onnx(args.out_dir)

    print(f"""
Done.
  Model: {onnx_path}
  Class order: {RANKS}

To run the app with the new model:
  CARD_RECOG_STRATEGY=yolo CARD_MODEL_PATH=models/card_rank_yolo_v5.onnx \\
    PYTHON_BIN=.venv/bin/python bundle exec rackup -p 4567
""")


if __name__ == "__main__":
    main()
