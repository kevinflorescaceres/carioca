#!/bin/sh
# Docker entrypoint: run pending migrations, start the vision sidecar in the background,
# then the web server in the foreground.
set -e

bundle exec ruby db/migrate.rb

.venv/bin/python -m uvicorn lib.card_vision_server:app \
  --host 127.0.0.1 --port 5001 --workers 2 \
  --log-level warning &

exec bundle exec rackup -o 0.0.0.0 -p "${PORT:-4567}"
