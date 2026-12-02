# syntax=docker/dockerfile:1.19
# CARD_ONNX_THREADS: without it ONNX Runtime sizes its thread pool from the host's cores, not
# the container's CPU limit; measured with --cpus 4 that took a detection from ~115 ms to ~500 ms.
# 4 matches the Pantheon VPS (4 vCPU); override it in config/deploy.yml if that changes.
#
# Two stages: the build tools (compilers for the native gems) stay in the first one, and the
# final image only carries what runs. Production installs requirements-runtime.txt, without
# torch (training only).

FROM ruby:3.3-slim AS build

ENV BUNDLE_PATH=/usr/local/bundle

WORKDIR /app

RUN apt-get update \
  && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    python3 \
    python3-venv \
  && rm -rf /var/lib/apt/lists/*

COPY Gemfile Gemfile.lock ./
RUN bundle install

COPY requirements-runtime.txt ./
RUN python3 -m venv .venv \
  && .venv/bin/python -m pip install --no-cache-dir -r requirements-runtime.txt


FROM ruby:3.3-slim

ENV BUNDLE_PATH=/usr/local/bundle \
    PYTHON_BIN=/app/.venv/bin/python \
    RACK_ENV=production \
    CARD_RECOG_STRATEGY=yolo \
    VISION_SERVER_URL=http://127.0.0.1:5001 \
    CARD_MODEL_PATH=/app/models/card_rank_yolo_v5.onnx \
    CARD_ONNX_THREADS=4

WORKDIR /app

RUN apt-get update \
  && apt-get install -y --no-install-recommends \
    libpq5 \
    python3 \
    tesseract-ocr \
  && rm -rf /var/lib/apt/lists/*

COPY --from=build /usr/local/bundle /usr/local/bundle
COPY --from=build /app/.venv /app/.venv
# The model in its own layer, so a code-only deploy doesn't upload its 44 MB again
COPY models/card_rank_yolo_v5.onnx models/
COPY --exclude=models . .

EXPOSE 4567

CMD ["bin/start.sh"]
