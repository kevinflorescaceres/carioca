# CLAUDE.md

Carioca Score is a mobile-first web app for scoring the card game Carioca (Contract Rummy). Guest mode (30-day
expiry) and registered users (email/password or Google OAuth). The signature feature is recognizing cards from
photos of a player's hand, backed by an ML pipeline (details in `.claude/rules/ml-pipeline.md`).

## Commands

```bash
bundle install
cp .env.example .env && ruby db/migrate.rb      # setup; migrations are Sequel DSL in db/migrations/ (001–008)
bundle exec rackup -p 4567                      # web only, hybrid OCR strategy

# YOLO strategy with the vision sidecar, as in production (Procfile has both processes)
CARD_MODEL_PATH=models/card_rank_yolo_v5.onnx .venv/bin/python -m uvicorn lib.card_vision_server:app --host 127.0.0.1 --port 5001
CARD_RECOG_STRATEGY=yolo VISION_SERVER_URL=http://127.0.0.1:5001 PYTHON_BIN=.venv/bin/python bundle exec rackup -p 4567
```

There are no tests and no linter config.

## Architecture

- **Backend**: Ruby 3.3, Sinatra 4.2, Sequel, Puma 6.6. SQLite in dev, PostgreSQL via `DATABASE_URL` in prod.
- **Frontend**: ERB templates, a single `app.css` + `app.js`, mobile-first.
- **Vision**: Python (OpenCV, Tesseract, ONNX Runtime) in `lib/*.py`; FastAPI sidecar `lib/card_vision_server.py`.

Key files:

- `app.rb`: every route, including the `/admin/labels` label-review page.
- `app/models.rb`: Sequel models (`User`, `Game`, `GamePlayer`, `Round`, `RoundScore`, `RoundWizardState`,
  `CardTrainingSample`).
- `lib/card_scoring.rb`: scoring per round type.
- `lib/card_recognizer.rb`: picks the recognition strategy (below) and talks to Python.

Game flow: create game (players, Ace/Joker points, Monkey mode, rounds) → per-round wizard where each player
submits a photo, manual ranks or direct points → photo results under the confidence threshold go to manual
confirmation → round finalization → leaderboard.

### Card recognition strategies (`CARD_RECOG_STRATEGY`)

- `hybrid` (default): OpenCV contours + Tesseract, as a Python subprocess per request. Logs to `log/ocr_analysis.log`.
- `model`: OpenCV contours + ONNX rank classifier; falls back to `hybrid` below 0.72 confidence.
- `yolo` (current approach): a YOLOv8 ONNX model detects and classifies card corners (14 classes, A–K + JOKER). With
  `VISION_SERVER_URL` set it calls the sidecar over HTTP (model loaded once); without it, it spawns Python per
  request (~200 ms more).

Confirmed player input is stored in `card_training_samples` and feeds the training loop.

## Gotchas

- `models/` and most of `data/` are gitignored: they exist only on this machine, backed up to R2 with
  `tools/backup_to_r2.sh`. The image bundles only `models/card_rank_yolo_v5.onnx`, in its own layer, so it has to
  be built from this working tree, not from a git clone. Switching models means changing the filename in three
  places: `CARD_MODEL_PATH` and the `COPY models/...` line in the `Dockerfile`, and the `!models/...` line in
  `.dockerignore`.
- The image installs `requirements-runtime.txt` (no torch); `requirements-vision.txt` is for local training.
  `CARD_ONNX_THREADS` (4 in the `Dockerfile`) matters: without it ONNX Runtime sizes its pool from the host's
  cores and a detection under a CPU limit went from ~115 ms to ~500 ms.
- The Docker image runs `bin/start.sh`: pending migrations, then the sidecar in the background (127.0.0.1:5001)
  and Puma in the foreground on `${PORT:-4567}`.
- Without `SESSION_SECRET` the app uses a fixed development seed.
- **Hand photos are stored only with consent** (`games.photo_consent`, chosen when creating the game and
  editable on the game page; revoking it deletes that game's photos). Without consent the photo is analyzed from
  the upload's temp file and discarded, and the training sample is saved with `image_path` NULL. Scanner frames
  are never stored. Any new place that receives a photo must go through `store_photo_with_consent`.
- Photos live in `app/public/uploads/` but are never served statically (`static!` is overridden): players see
  them at `/games/:id/photos/:file`, admins at `/uploads/:game_id/:file`. They are lost when the container is
  recreated unless that folder is a volume.
- `/admin/labels` is admin-only (`ADMIN_EMAILS`); signup is open, so `require_auth!` alone is not enough there.

## Environment variables

| Variable | Purpose | Default |
|---|---|---|
| `DATABASE_URL` | DB connection | `sqlite://db/development.sqlite3` |
| `SESSION_SECRET` | Session encryption | fixed dev seed (warns if < 64 bytes) |
| `RACK_ENV` / `PORT` | Environment / web port | `development` / `4567` |
| `PYTHON_BIN` | Python interpreter | `python3` |
| `CARD_RECOG_STRATEGY` | `hybrid`, `model` or `yolo` | `hybrid` |
| `CARD_MODEL_PATH` | ONNX model path (web and sidecar) | none |
| `VISION_SERVER_URL` | Sidecar URL for `yolo` | unset (subprocess) |
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` | Google OAuth | disabled if absent |
| `ADMIN_EMAILS` | Comma-separated emails allowed into `/admin/labels` and `/uploads/...` | nobody |
| `CONTACT_EMAIL` | Contact shown on `/privacidad` | sentence hidden |
| `CARD_ONNX_THREADS` | ONNX Runtime threads per sidecar worker | all host cores (4 in the image) |

<!-- PANTHEON:INICIO -->
## Ficha de despliegue (Pantheon)

Este proyecto está registrado en Pantheon. Su ficha vive en `~/code/app-pantheon/fichas/<slug>.md`
(no en este repo): créala o actualízala con la skill `pantheon-app-sheet`. Si en una sesión cambia el
stack, los servicios externos, las variables de entorno o el método de despliegue, actualízala antes de terminar.
<!-- PANTHEON:FIN -->
