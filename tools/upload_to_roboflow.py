#!/usr/bin/env python3
"""
Upload YOLO-format dataset from data/roboflow/ to a Roboflow project.
Creates the project if it doesn't exist.

Usage:
  ROBOFLOW_API_KEY=xxx .venv/bin/python tools/upload_to_roboflow.py \
    --workspace kevins-workspace-djfr1 \
    --dataset-dir data/roboflow \
    --project carioca-cards-real
"""
import argparse
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True, help="Roboflow workspace slug")
    ap.add_argument("--dataset-dir", default="data/roboflow")
    ap.add_argument("--project", default="carioca-cards-real")
    args = ap.parse_args()

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        print("Error: set ROBOFLOW_API_KEY environment variable", file=sys.stderr)
        sys.exit(1)

    try:
        from roboflow import Roboflow
    except ImportError:
        print("Error: roboflow package not installed (pip install roboflow)", file=sys.stderr)
        sys.exit(1)

    dataset_dir = os.path.abspath(args.dataset_dir)
    if not os.path.exists(os.path.join(dataset_dir, "data.yaml")):
        print(f"Error: {dataset_dir}/data.yaml not found — run extract_real_boxes.py first", file=sys.stderr)
        sys.exit(1)

    print(f"Connecting to Roboflow workspace '{args.workspace}'...")
    rf = Roboflow(api_key=api_key)
    workspace = rf.workspace(args.workspace)

    # Remove empty label files — Roboflow API rejects them as "unrecognized format".
    # Images without a label file are treated as unannotated, which is correct.
    labels_dir = os.path.join(dataset_dir, "labels", "train")
    removed = 0
    if os.path.isdir(labels_dir):
        for fname in os.listdir(labels_dir):
            fpath = os.path.join(labels_dir, fname)
            if fname.endswith(".txt") and os.path.getsize(fpath) == 0:
                os.remove(fpath)
                removed += 1
    if removed:
        print(f"  Removed {removed} empty label files (will appear as unannotated in Roboflow)")

    print(f"Uploading dataset from {dataset_dir} → project '{args.project}'...")
    workspace.upload_dataset(
        dataset_path=dataset_dir,
        project_name=args.project,
        dataset_format="yolov8",
        project_type="object-detection",
        project_license="MIT",
        num_workers=4,
        num_retries=2,
        batch_name="real-photos-auto-v1",
    )

    print(f"""
Upload complete.

Open in Roboflow:
  https://app.roboflow.com/{args.workspace}/{args.project}

What to do there:
  1. Click "Annotate" — you'll see all 75 photos with pre-drawn boxes
  2. Fix any boxes that are wrong or missing (drag to resize, click to relabel)
  3. Images marked "no_contours" in the manifest have NO boxes — annotate those manually
  4. When done: Generate → Export Dataset → YOLOv8 format → download zip
  5. Unzip to data/roboflow_corrected/ and run tools/retrain_with_real.py
""")


if __name__ == "__main__":
    main()
