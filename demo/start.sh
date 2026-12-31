#!/usr/bin/env bash
# Starts the demo and stops the container as soon as one part ends, so that the host replaces it.
set -euo pipefail
cd /app
printf '{"name":"rag-knowledge-assistant","commit":"%s","startedAt":"%s","model":"none (extractive answers)","data":"synthetic"}\n' \
  "${RENDER_GIT_COMMIT:-${COMMIT_SHA:-local}}" "$(date -u +%FT%TZ)" > /tmp/version.json
sed "s/__PORT__/$PORT/" demo/nginx.conf.template > /tmp/nginx.conf

# No key is set, so no model is called: answers are sentences copied from the documents.
unset OPENAI_API_KEY
SEED_DIR=sample_docs uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log &
api8000=$!
# The port opens last, when the API can answer, so nobody sees a page that cannot load its data.
wait_for() { until (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; do kill -0 "$2" || exit 1; sleep 2; done; }
wait_for 8000 "$api8000"
nginx -c /tmp/nginx.conf -g 'daemon off;' &
wait -n
