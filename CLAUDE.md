# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Carioca Score is a mobile-first web app for scoring the card game Carioca (Contract Rummy). It supports guest mode (30-day expiry) and registered users with email/password or Google OAuth. The signature feature is OpenCV + Tesseract OCR card recognition from photos of player hands, with an active ML pipeline for improving accuracy.

## Common Commands

### Development

```bash
# Install Ruby dependencies
bundle install

# Setup database
cp .env.example .env
ruby db/migrate.rb

# Start the server (port 4567)
bundle exec rackup -p 4567

# With Python vision support
PYTHON_BIN=.venv/bin/python bundle exec rackup -p 4567

# With ML model inference strategy
CARD_RECOG_STRATEGY=model CARD_MODEL_PATH=models/rank_classifier_v1.onnx PYTHON_BIN=.venv/bin/python bundle exec rackup -p 4567
```

### ML Pipeline

```bash
# ── Stage 2: YOLOv8 detection (current approach) ──────────────────────────

# 1. Generate synthetic training images (5000 recommended)
.venv/bin/python tools/generate_synthetic_cards.py \
  --samples 5000 --out-dir data/yolo/synthetic/images \
  --manifest data/yolo/manifest.all.jsonl

# 2. Convert manifest to YOLO directory format (images/train, labels/train, data.yaml)
.venv/bin/python tools/convert_manifest_to_yolo.py \
  --manifest data/yolo/manifest.all.jsonl --out-dir data/yolo

# 3. Train YOLOv8n with real+synthetic and export ONNX
.venv/bin/python tools/retrain_with_real.py \
  --real-dir data/roboflow_corrected \
  --synth-dir data/yolo \
  --out-dir data/yolo_v3 \
  --epochs 120

# 4. Run the app with the YOLO model
CARD_RECOG_STRATEGY=yolo CARD_MODEL_PATH=models/card_rank_yolo_v3.onnx \
  PYTHON_BIN=.venv/bin/python bundle exec rackup -p 4567

# ── Legacy / diagnostic ────────────────────────────────────────────────────

# Export confirmed samples from DB to JSONL
python3 tools/export_labeled_samples.py --db db/development.sqlite3 --out data/dataset/manifest.from_db.jsonl

# Evaluate OCR baseline accuracy/latency
python3 tools/eval_ocr_baseline.py --manifest data/dataset/manifest.from_db.jsonl

# Train old CNN rank classifier and export ONNX
python3 tools/train_rank_classifier.py \
  --train-manifest data/dataset/splits/train.jsonl \
  --val-manifest data/dataset/splits/val.jsonl \
  --out-onnx models/rank_classifier_v1.onnx

# Evaluate a YOLO detector against the 24-image real test set
.venv/bin/python tools/eval_yolo_card_detector.py \
  --model models/card_rank_yolo_v3.onnx \
  --manifest data/eval/real_cards/manifest.jsonl
```

### Docker

```bash
docker build -t carioca .
docker run -e RACK_ENV=production -e DATABASE_URL=postgres://... -p 4567:4567 carioca
```

## Architecture

### Stack

- **Backend**: Ruby + Sinatra 4.0, Sequel ORM, Puma 6.4
- **Database**: SQLite (dev) / PostgreSQL via Supabase (prod)
- **Auth**: bcrypt + OmniAuth Google OAuth2
- **Frontend**: ERB templates, single `app.css` + `app.js`, mobile-first
- **Vision**: Python + OpenCV 4.13 + Tesseract OCR + ONNX Runtime
- **ML Training**: PyTorch (train) → ONNX (inference)

### Key Files

- `app.rb` — main Sinatra application, all routes (includes `/admin/labels` label-review page)
- `app/models.rb` — Sequel models: `User`, `Game`, `GamePlayer`, `Round`, `RoundScore`, `RoundWizardState`, `CardTrainingSample`
- `config/database.rb` — DB connection (reads `DATABASE_URL` or defaults to SQLite)
- `lib/card_recognizer.rb` — Ruby wrapper that shells out to Python; dispatches to hybrid/model/yolo strategy
- `lib/card_recognizer_opencv.py` — OpenCV contour detection + Tesseract OCR (v3: deskew, PSM 8, region-proposal fallback)
- `lib/card_model_infer.py` — ONNX rank classifier inference (two-stage: OpenCV finds cards, ONNX classifies)
- `lib/card_recognizer_yolo.py` — YOLOv8n ONNX end-to-end detection (finds AND classifies card indices)
- `lib/card_scoring.rb` — game scoring logic per round type

### Game Flow

1. **Create game**: players, rules (Ace/Joker points, Monkey mode), round selection
2. **Per-round wizard**: each player submits cards via photo, manual rank input, or direct point entry
3. **Photo path**: OpenCV detects card contours → Tesseract extracts rank → confidence-gated manual confirmation
4. **Round finalization**: points calculated, cumulative scores updated
5. **Game end**: leaderboard with all rounds

### Card Recognition Pipeline

Three strategies, selected via `CARD_RECOG_STRATEGY` env var:

**`hybrid` (default)**: OpenCV contour detection → Tesseract OCR (PSM 8+10, deskew, region-proposal fallback). Logs to `log/ocr_analysis.log`. Model version: `opencv+tesseract-v3`.

**`model`**: OpenCV contour detection → ONNX rank classifier (`CARD_MODEL_PATH`). Falls back to hybrid if confidence < 0.72.

**`yolo`** (Stage 2 current): End-to-end YOLOv8n ONNX detection — no OpenCV contours needed. Single model finds AND classifies card index corners. 14 classes (A–K + JOKER), conf threshold 0.50. Achieves 62.5% exact match on 24-image real test set. Enable with `CARD_RECOG_STRATEGY=yolo CARD_MODEL_PATH=models/card_rank_yolo_v3.onnx`.

**Training loop**: confirmed player inputs → `card_training_samples` table → export JSONL → synthetic augmentation → PyTorch train → ONNX export → incremental retraining.

### Database Migrations

Migrations live in `db/migrations/` (numbered `001_` through `007_`). Run `ruby db/migrate.rb` to apply all pending migrations. Migration files use Sequel's migration DSL.

### Environment Variables

| Variable | Purpose | Default |
|---|---|---|
| `DATABASE_URL` | DB connection string | `sqlite://db/development.sqlite3` |
| `SESSION_SECRET` | Session encryption | Auto-generated (warn if < 64 bytes) |
| `RACK_ENV` | Environment | `development` |
| `PYTHON_BIN` | Python interpreter path | `python3` |
| `CARD_RECOG_STRATEGY` | `hybrid` or `model` | `hybrid` |
| `CARD_MODEL_PATH` | Path to ONNX model | none |
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` | OAuth (optional) | disabled if absent |

### ML Roadmap Status

Tracked in `docs/card-recognition-roadmap.md`:
- Phases 1–2: Complete (OCR baseline, dataset export, training samples table)
- Phase 6B: In progress (evaluating external 52-class YOLO card detector)
- Phases 3–5, 7–8: Planned (video extraction, suit recognition, production deployment)

<!-- PANTHEON:INICIO -->
## Ficha de despliegue (Pantheon)

Este proyecto está registrado en mi centro de proyectos (repo `app-pantheon`).
Mantén al día `docs/ficha.md`; su estructura es la plantilla y no debe cambiar.

Reglas:
- Rellena la ficha leyendo el repo: `Gemfile`, `Gemfile.lock`, `.ruby-version`,
  `config/database.yml`, `config/application.rb`, `config/environments/production.rb`,
  `Procfile`, `Dockerfile`, `config/deploy.yml`, `.env.example`,
  `config/recurring.yml` o `config/schedule.rb`, `config/storage.yml`, `config/cable.yml`.
- Nunca escribas valores de secretos, solo los nombres de las variables.
- Si no puedes determinar un dato desde el código, deja "?" y no lo inventes.
- El campo `slug` es el nombre de la carpeta del repo, en minúsculas y con guiones.
- Actualiza `actualizado` con la fecha de hoy cada vez que cambies la ficha.
- Si en una sesión cambia el stack, los servicios externos, las variables de entorno
  o el método de despliegue, actualiza la ficha antes de terminar.
<!-- PANTHEON:FIN -->
