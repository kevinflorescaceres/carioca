#!/bin/sh
# Docker entrypoint: start vision sidecar in background, then web server in foreground.
set -e

.venv/bin/python -m uvicorn lib.card_vision_server:app \
  --host 127.0.0.1 --port 5001 --workers 2 \
  --log-level warning &

exec bundle exec rackup -o 0.0.0.0 -p "${PORT:-4567}"
