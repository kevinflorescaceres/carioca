FROM ruby:3.3-slim

ENV BUNDLE_PATH=/usr/local/bundle \
    PYTHON_BIN=/app/.venv/bin/python \
    RACK_ENV=production \
    VISION_SERVER_URL=http://127.0.0.1:5001 \
    CARD_MODEL_PATH=/app/models/card_rank_yolo_v5.onnx

WORKDIR /app

RUN apt-get update \
  && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    python3 \
    python3-venv \
    python3-pip \
    tesseract-ocr \
  && rm -rf /var/lib/apt/lists/*

COPY Gemfile Gemfile.lock ./
RUN bundle install

COPY requirements-runtime.txt ./
RUN python3 -m venv .venv \
  && .venv/bin/python -m pip install --no-cache-dir -r requirements-runtime.txt

COPY . .

EXPOSE 4567

CMD ["bin/start.sh"]
