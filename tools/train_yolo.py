#!/usr/bin/env python3
"""
Train YOLOv8n on the card rank detection dataset and export to ONNX.

Usage:
  .venv/bin/python tools/train_yolo.py
  .venv/bin/python tools/train_yolo.py --epochs 150 --batch 32 --data data/yolo/data.yaml
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",    default="data/yolo/data.yaml")
    ap.add_argument("--epochs",  type=int, default=100)
    ap.add_argument("--batch",   type=int, default=32)
    ap.add_argument("--imgsz",   type=int, default=640)
    ap.add_argument("--device",  default="0")          # "0" = first GPU, "cpu" = CPU
    ap.add_argument("--name",    default="card_rank_v1")
    ap.add_argument("--out-onnx", default="models/card_rank_yolo_v1.onnx")
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print(json.dumps({"ok": False, "error": "ultralytics not installed. Run: pip install ultralytics"}))
        raise SystemExit(1)

    data_path = Path(args.data)
    if not data_path.exists():
        print(json.dumps({"ok": False, "error": f"data.yaml not found: {data_path}"}))
        raise SystemExit(1)

    print(f"Training YOLOv8n on {data_path} for {args.epochs} epochs...")
    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(data_path.resolve()),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        name=args.name,
        # Augmentation — helps bridge the synthetic→real domain gap
        degrees=15,
        perspective=0.001,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        scale=0.5,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        print(json.dumps({"ok": False, "error": f"best.pt not found at {best_pt}"}))
        raise SystemExit(1)

    print(f"\nExporting {best_pt} to ONNX...")
    export_model = YOLO(str(best_pt))
    onnx_path = export_model.export(format="onnx", imgsz=args.imgsz, dynamic=True, simplify=True)

    out_onnx = Path(args.out_onnx)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    Path(onnx_path).rename(out_onnx)

    print(json.dumps({
        "ok": True,
        "best_pt": str(best_pt),
        "onnx": str(out_onnx),
        "map50": round(results.results_dict.get("metrics/mAP50(B)", 0), 4),
        "map50_95": round(results.results_dict.get("metrics/mAP50-95(B)", 0), 4),
    }, indent=2))


if __name__ == "__main__":
    main()
