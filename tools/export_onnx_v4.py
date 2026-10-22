from ultralytics import YOLO
import shutil, os
model = YOLO("data/yolo_v4/runs/card_rank_v4/weights/best.pt")
model.export(format="onnx", imgsz=640, simplify=True)
os.makedirs("models", exist_ok=True)
shutil.copy2("data/yolo_v4/runs/card_rank_v4/weights/best.onnx", "models/card_rank_yolo_v4.onnx")
print("Exported: models/card_rank_yolo_v4.onnx")
