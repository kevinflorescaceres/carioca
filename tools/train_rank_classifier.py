#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path
import numpy as np

try:
    from PIL import Image
except Exception:
    print(json.dumps({"ok": False, "error": "Pillow missing. Install with: pip install pillow"}))
    raise SystemExit(1)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
except Exception:
    print(json.dumps({"ok": False, "error": "PyTorch missing. Install with: pip install torch"}))
    raise SystemExit(1)

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
RANK_TO_IDX = {r: i for i, r in enumerate(RANKS)}


def load_rows(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def crop_index_samples(rows, image_size):
    samples = []
    for row in rows:
        image_path = Path(row["image"])
        if not image_path.exists():
            continue
        labels = row.get("labels") or []
        if not labels:
            # fallback: weak labels without bbox are ignored for training
            continue
        try:
            img = Image.open(image_path).convert("RGB")
        except Exception:
            continue

        for lab in labels:
            rank = str(lab.get("rank", "")).upper()
            if rank not in RANK_TO_IDX:
                continue
            bbox = lab.get("bbox_index")
            if not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = [int(v) for v in bbox]
            if x2 <= x1 or y2 <= y1:
                continue
            crop = img.crop((x1, y1, x2, y2)).resize((image_size, image_size))
            samples.append((crop, RANK_TO_IDX[rank]))
    return samples


class RankDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, y = self.samples[idx]
        g = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
        x = torch.tensor(g).unsqueeze(0)
        return x, torch.tensor(y, dtype=torch.long)


class RankCNN(nn.Module):
    def __init__(self, n_classes=13):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def accuracy(model, loader, device):
    model.eval()
    total = 0
    hit = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1)
            total += y.numel()
            hit += (pred == y).sum().item()
    return (hit / total) if total else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-manifest", default="data/dataset/splits/train.jsonl")
    ap.add_argument("--val-manifest", default="data/dataset/splits/val.jsonl")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--image-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out-onnx", default="models/rank_classifier_v1.onnx")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_rows = load_rows(args.train_manifest)
    val_rows = load_rows(args.val_manifest)

    train_samples = crop_index_samples(train_rows, args.image_size)
    val_samples = crop_index_samples(val_rows, args.image_size)

    if len(train_samples) < 50:
        print(json.dumps({
            "ok": False,
            "error": "Insufficient training samples from bbox_index labels",
            "train_samples": len(train_samples),
            "val_samples": len(val_samples)
        }))
        return

    train_ds = RankDataset(train_samples)
    val_ds = RankDataset(val_samples if val_samples else train_samples[: max(1, len(train_samples)//8)])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RankCNN(n_classes=len(RANKS)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            running += loss.item()

        val_acc = accuracy(model, val_loader, device)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        print(json.dumps({"epoch": epoch, "train_loss": round(running / max(1, len(train_loader)), 4), "val_acc": round(val_acc, 4)}))

    if best_state is not None:
        model.load_state_dict(best_state)

    out_path = Path(args.out_onnx)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Export on CPU to avoid CUDA/CPU mismatch during ONNX tracing.
    model = model.to("cpu")
    model.eval()
    dummy = torch.randn(1, 1, args.image_size, args.image_size, device="cpu")
    try:
        # Use legacy exporter to avoid hard dependency on onnxscript.
        torch.onnx.export(
            model,
            dummy,
            str(out_path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=13,
            dynamo=False,
        )
    except TypeError:
        # Older torch versions don't accept dynamo kwarg.
        torch.onnx.export(
            model,
            dummy,
            str(out_path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=13,
        )
    except ModuleNotFoundError as e:
        print(json.dumps({
            "ok": False,
            "error": f"onnx_export_dependency_missing: {e}",
            "hint": "Instala dependencia faltante: pip install onnxscript onnx"
        }))
        return

    print(json.dumps({
        "ok": True,
        "out_onnx": str(out_path),
        "best_val_acc": round(best_acc, 4),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "ranks": RANKS
    }))


if __name__ == "__main__":
    main()
