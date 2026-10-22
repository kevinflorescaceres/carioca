---
nombre: Carioca Score
slug: carioca
actualizado: 2026-10-22
estado: prototipo   # idea | prototipo | en-uso | pausado | archivado
---

# Carioca Score

## Resumen
App web mobile-first para llevar los puntajes del juego de cartas Carioca, con modo invitado y usuarios registrados, y reconocimiento de cartas desde fotos (OpenCV + Tesseract / ONNX).

## Origen
- Repo / carpeta: ~/code/carioca
- Chat de origen (título o enlace): ?
- Creada con: Claude Code   <!-- chat | Claude Code -->

## Stack
- Lenguaje / framework: Ruby 3.3 (imagen `ruby:3.3-slim`) / Sinatra 4.2 + Puma 6.6; sidecar de visión en Python (FastAPI + Uvicorn)
- Base de datos: SQLite en desarrollo / PostgreSQL (Supabase) en producción, vía Sequel
- Frontend: ERB + `app.css`/`app.js` propios, sin framework
- Gems / paquetes clave: sinatra, sequel, puma, pg, sqlite3, bcrypt, omniauth-google-oauth2, rack-protection, dotenv; Python: opencv-python, onnxruntime, torch, numpy, pillow, fastapi, uvicorn; paquete del sistema: tesseract-ocr

## Requisitos de runtime
- Background jobs: no (el sidecar de visión corre como proceso aparte en 127.0.0.1:5001, lanzado por `bin/start.sh`)
- Cron / tareas programadas: no (las partidas de invitado vencidas se borran en un `before` filter en cada request)
- Almacenamiento de archivos: disco local (`app/public/uploads`) para las fotos de las manos
- WebSockets / Action Cable: no
- Correo saliente: no
- Consumo estimado (RAM/CPU): alto (OpenCV, ONNX Runtime y PyTorch en el sidecar, con 2 workers de Uvicorn)
- Tráfico esperado: bajo

## Configuración
- Variables de entorno (SOLO nombres, nunca valores): DATABASE_URL, SESSION_SECRET, RACK_ENV, PORT, PYTHON_BIN, VISION_SERVER_URL, CARD_RECOG_STRATEGY, CARD_MODEL_PATH, GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET
- Credentials / master key (dónde se guarda, no el valor): archivo `.env` local (cargado con dotenv, excluido de la imagen por `.dockerignore`); en producción, variables de entorno de la plataforma
- Servicios externos / APIs: Supabase Postgres (producción), Google OAuth2 (opcional), Datamuse API (nombres de partida, con fallback local)
- Dominio o subdominio deseado: carioca.florescaceres.cl

## Despliegue
- Estado: sin desplegar (solo expuesta temporalmente con ngrok)   <!-- sin desplegar | desplegada -->
- Plataforma: ninguna aún (máquina local + túnel ngrok)
- URL: ?
- Método: manual (ngrok)   <!-- Kamal | Docker Compose | PaaS | manual -->
- Comando o pasos de deploy: `docker build -t carioca .` → `ruby db/migrate.rb` contra la DB de producción → `docker run -e RACK_ENV=production -e DATABASE_URL=... -e SESSION_SECRET=... -p 4567:4567 carioca` (el CMD `bin/start.sh` levanta el sidecar de visión y Puma en `${PORT:-4567}`)
- Backups: ?
- Problemas conocidos: las fotos se guardan en disco local y se pierden al recrear el contenedor; `.dockerignore` excluye `models/*.onnx`, así que las estrategias `model`/`yolo` no tienen modelo dentro de la imagen; el Dockerfile no ejecuta las migraciones; si falta `SESSION_SECRET`, la app usa una semilla fija de desarrollo

## Pendientes antes de desplegar
- [ ] Mover las fotos de `app/public/uploads` a object storage (Supabase Storage, según el README)
- [ ] Configurar el callback de Google OAuth con el dominio final
- [ ] Definir `SESSION_SECRET` de 64 bytes o más en producción
- [ ] Incluir el modelo ONNX en la imagen o montarlo, si se usa la estrategia `yolo`/`model`
