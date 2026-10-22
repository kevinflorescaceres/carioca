# Carioca Score (MVP)

App web mobile-first para llevar puntajes de Carioca con modo invitado y usuarios registrados.

## Stack
- Ruby + Sinatra (ligero)
- SQLite + Sequel
- Auth por email/contraseña
- OAuth Google opcional

## Features incluidas
- Inicio con botones: iniciar partida / iniciar sesión
- Crear partida en modo invitado o usuario registrado
- Generación opcional de nombres simpáticos para partidas con sugerencias locales y Datamuse API
- URLs públicas de partidas con identificadores amigables, por ejemplo `/games/puma-coco-luna`
- Invitado expira a 30 días (`guest_expires_at`)
- Reglas configurables: monos, As, Joker
- Selección de rondas con defaults + opcional cuatro tríos
- Registro de jugadores
- Registro de puntaje por ronda + acumulado por jugador
- Reconocimiento robusto por imagen: detección de carta con OpenCV + OCR de índice con Tesseract
- Flujo secuencial por ronda y jugador:
  - La ronda sigue el orden automático del template
  - Cada jugador se carga uno a uno (`foto`, `manual_cartas` o `manual_puntos`)
  - La ronda se guarda recién al cerrar el último jugador
- Persistencia de confianza global, confianza por carta y motivo de baja confianza
- Logging estructurado de análisis en `log/ocr_analysis.log` (JSONL)
- Historial de partidas por usuario con fecha

## Ejecutar
```bash
bundle install
cp .env.example .env
ruby db/migrate.rb
bundle exec rackup -p 4567
```

## Notas
- Dependencias OCR:
  - `tesseract` instalado en el sistema (Ubuntu/Debian: `sudo apt install tesseract-ocr`).
  - OpenCV Python (`cv2`) instalado para detección de cartas.
    - En Debian/Ubuntu con PEP 668, usar `venv`:
      - `python3 -m venv .venv`
      - `. .venv/bin/activate`
      - `pip install -r requirements-vision.txt`
      - ejecutar app con `PYTHON_BIN=.venv/bin/python bundle exec rackup -p 4567`
- Si OpenCV no está instalado, el análisis devolverá baja confianza y pedirá confirmación manual.
- Para activar login Google, completa `GOOGLE_CLIENT_ID` y `GOOGLE_CLIENT_SECRET` en `.env`.
- La generación de nombres puede consultar la Datamuse API pública para palabras en español; si falla, usa sugerencias locales.
- En producción, usar object storage para fotos (S3/GCS) y job scheduler para limpieza periódica.
- Hoja de ruta para mejorar reconocimiento de cartas: [`docs/card-recognition-roadmap.md`](docs/card-recognition-roadmap.md).

## API detección (base para modo cámara)
- Endpoint actual:
  - `POST /games/:id/rounds/player/detect_cards` (alias de análisis)
  - `POST /games/:id/rounds/player/confirm_cards` (alias de confirmación)
- Respuesta de detección incluye:
  - `cards_detected[]`: `{bbox, rank, rank_conf, card_conf}`
  - `frame_confidence`, `stable_frames`, `latency_ms`, `stage_used`

## Deploy con Supabase

La app lee `DATABASE_URL`, por lo que puede usar SQLite local y Supabase Postgres en producción.

Variables mínimas:

```bash
DATABASE_URL=postgres://...
SESSION_SECRET=...
PYTHON_BIN=/app/.venv/bin/python
RACK_ENV=production
```

Pasos sugeridos:

```bash
ruby db/migrate.rb
bundle exec rackup -o 0.0.0.0 -p ${PORT:-4567}
```

Notas:
- El `Dockerfile` incluye Ruby, Python, Tesseract y las dependencias de visión.
- En producción, mover fotos desde `app/public/uploads` a Supabase Storage antes de depender de datos persistentes.
- Para OAuth Google, configurar callback con el dominio final de la plataforma elegida.

## Baseline offline
Usa el script para medir exactitud/latencia sin entrenar aún:

```bash
python3 tools/eval_ocr_baseline.py --manifest data/dataset/manifest.sample.jsonl
```

Para generar un manifest real desde las rondas ya jugadas y confirmadas:

```bash
python3 tools/export_labeled_samples.py --db db/development.sqlite3 --out data/dataset/manifest.from_db.jsonl
python3 tools/eval_ocr_baseline.py --manifest data/dataset/manifest.from_db.jsonl --python-bin .venv/bin/python
```

Métricas reportadas:
- `image_exact_acc`
- `card_acc`
- `ghost_fpr`
- `latency_ms_p50`, `latency_ms_p95`

## Bootstrap sintético (rápido)
Genera un set inicial sintético para entrenar y mezclar con casos reales:

```bash
python3 tools/generate_synthetic_cards.py --samples 800
python3 tools/split_manifest_grouped.py --in data/synthetic/manifest.synthetic.jsonl
```

Dependencias para entrenamiento/inferencia de modelo:

```bash
. .venv/bin/activate
pip install pillow onnxruntime opencv-python torch
```

## Estrategia de reconocimiento (feature flag)
- `CARD_RECOG_STRATEGY=hybrid` (default): OpenCV + Tesseract actual.
- `CARD_RECOG_STRATEGY=model`: intenta pipeline de modelo primero y cae a fallback si no supera umbral.
- `CARD_MODEL_PATH=/ruta/modelo.onnx` para habilitar artefacto del modelo (clasificador de rank ONNX).

Ejemplo:

```bash
CARD_RECOG_STRATEGY=model CARD_MODEL_PATH=models/cards_v1.onnx PYTHON_BIN=.venv/bin/python bundle exec rackup -p 4567
```

## Entrenamiento rápido (rank classifier ONNX)

1) Exporta muestras reales desde tu app (sigue usando el flujo normal):

```bash
python3 tools/export_labeled_samples.py --db db/development.sqlite3 --out data/dataset/manifest.from_db.jsonl
```

2) Genera sintético y mezcla:

```bash
python3 tools/generate_synthetic_cards.py --samples 800
python3 tools/merge_manifests.py --synthetic data/synthetic/manifest.synthetic.jsonl --real data/dataset/manifest.from_db.jsonl --out data/dataset/manifest.mixed.jsonl
python3 tools/split_manifest_grouped.py --in data/dataset/manifest.mixed.jsonl
```

3) Entrena y exporta ONNX:

```bash
python3 tools/train_rank_classifier.py --train-manifest data/dataset/splits/train.jsonl --val-manifest data/dataset/splits/val.jsonl --out-onnx models/rank_classifier_v1.onnx
```

Atajo recomendado (ciclo completo):

```bash
SAMPLES=800 PYTHON_BIN=.venv/bin/python tools/retrain_cycle.sh
```

Atajo para re-entrenar sin regenerar datasets:

```bash
PYTHON_BIN=.venv/bin/python tools/train_only.sh
```

Tu `CARD_MODEL_PATH` quedará como:

```bash
models/rank_classifier_v1.onnx
```

4) Activa estrategia modelo:

```bash
CARD_RECOG_STRATEGY=model CARD_MODEL_PATH=models/rank_classifier_v1.onnx PYTHON_BIN=.venv/bin/python bundle exec rackup -p 4567
```
