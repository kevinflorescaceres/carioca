#!/bin/sh
# Copies to Cloudflare R2 what is neither in git nor reproducible: datasets (data/), trained
# models (models/), uploaded photos and the dev database with the confirmed labels.
# Incremental and additive: `rclone copy` uploads new or changed files and never deletes
# anything in R2. Extra arguments go to rclone (e.g. --dry-run).
# Credentials are read from ~/.config/pantheon/r2-* (shared with the Pantheon backups).
set -eu

C="$HOME/.config/pantheon"
cd "$(dirname "$0")/.."

export RCLONE_CONFIG_R2_TYPE=s3
export RCLONE_CONFIG_R2_PROVIDER=Cloudflare
export RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true
RCLONE_CONFIG_R2_ACCESS_KEY_ID="$(cat "$C/r2-access-key-id")"
RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$(cat "$C/r2-secret-access-key")"
RCLONE_CONFIG_R2_ENDPOINT="$(cat "$C/r2-endpoint")"
export RCLONE_CONFIG_R2_ACCESS_KEY_ID RCLONE_CONFIG_R2_SECRET_ACCESS_KEY RCLONE_CONFIG_R2_ENDPOINT

docker run --rm \
  -e RCLONE_CONFIG_R2_TYPE -e RCLONE_CONFIG_R2_PROVIDER -e RCLONE_CONFIG_R2_NO_CHECK_BUCKET \
  -e RCLONE_CONFIG_R2_ACCESS_KEY_ID -e RCLONE_CONFIG_R2_SECRET_ACCESS_KEY -e RCLONE_CONFIG_R2_ENDPOINT \
  -v "$PWD:/repo:ro" \
  rclone/rclone:1.70.3 copy /repo r2:pantheon-backups/carioca-datos \
  --filter "- *:Zone.Identifier" \
  --filter "+ /data/**" \
  --filter "+ /models/**" \
  --filter "+ /app/public/uploads/**" \
  --filter "+ /db/development.sqlite3" \
  --filter "- *" \
  --transfers 8 --stats-one-line --stats 60s "$@"
