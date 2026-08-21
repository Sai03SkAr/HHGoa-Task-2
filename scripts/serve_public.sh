#!/usr/bin/env bash
# Serve the RAG API on a public HTTPS URL via a Cloudflare quick tunnel.
#
# WHY THIS EXISTS
# ---------------
# A5 wanted a container host. Every free one tried hit a wall that was not
# technical: Fly.io and Hugging Face Spaces both return 402 without a payment
# method, and Koyeb has dropped its free compute tier (and at 512MB could never
# have run this anyway - the ONNX encoder alone is 795MB, see
# bench_results/MEMORY.md). A quick tunnel needs no account, no card, and no
# container, and it serves the *full benchmarked* 4,000-document index rather
# than a degraded one, so the live demo matches the published numbers exactly.
#
# HTTPS is not a nicety here: `getUserMedia` refuses to run on plain HTTP, so
# the microphone silently fails on any http:// origin that is not localhost.
# Cloudflare terminates TLS at its edge, which is what makes the mic work for a
# remote judge. This is the same constraint documented in PERSON_A.md A5.
#
# TRADEOFF, STATED PLAINLY: the URL lives only as long as this script runs, and
# it is a random *.trycloudflare.com hostname that changes on every restart.
# Start it before a demo; do not put it on a form expecting it to resolve a week
# later.
#
# Usage:
#   ./scripts/serve_public.sh              # 4,000 docs (benchmarked default)
#   MAX_DOCS=1000 ./scripts/serve_public.sh   # faster startup, lower recall
#
# Ctrl-C stops both the tunnel and the server.

set -euo pipefail

cd "$(dirname "$0")/.."

PORT="${PORT:-8000}"
MAX_DOCS="${MAX_DOCS:-4000}"
PYTHON="${PYTHON:-.venv/bin/python}"
LOG_DIR="${LOG_DIR:-/tmp/vrag}"

mkdir -p "$LOG_DIR"
SERVER_LOG="$LOG_DIR/server.log"
TUNNEL_LOG="$LOG_DIR/tunnel.log"

command -v cloudflared >/dev/null || {
  echo "cloudflared not found. Install it with:  brew install cloudflared" >&2
  exit 1
}
[ -x "$PYTHON" ] || { echo "no interpreter at $PYTHON (run: uv venv --python 3.12 .venv)" >&2; exit 1; }
[ -f data/corpus/docs.jsonl ] || {
  echo "data/corpus/docs.jsonl missing. Build it first:" >&2
  echo "  python scripts/fetch_corpus_data.py hi ta" >&2
  echo "  PYTHONPATH=src $PYTHON -m vrag.data.ingest --max-queries 6000 --extra-langs ta" >&2
  exit 1
}

SERVER_PID=""; TUNNEL_PID=""
cleanup() {
  echo
  echo "shutting down..."
  [ -n "$TUNNEL_PID" ] && kill "$TUNNEL_PID" 2>/dev/null || true
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "starting server on :$PORT with MAX_DOCS=$MAX_DOCS"
echo "  index build is ~154s at 4,000 docs (bench_results/MEMORY.md) - this is a"
echo "  startup cost, not a request cost; the encoder is warmed before serving."
MAX_DOCS="$MAX_DOCS" PYTHONPATH=src "$PYTHON" -m uvicorn vrag.api.server:app \
  --host 127.0.0.1 --port "$PORT" > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

# Wait for readiness BEFORE opening the tunnel. Exposing a URL that 503s for two
# and a half minutes is worse than exposing it late - a judge who opens it early
# concludes it is broken and does not come back.
printf "waiting for index"
for _ in $(seq 1 60); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo; echo "server died during startup. Last 30 lines of $SERVER_LOG:" >&2
    tail -30 "$SERVER_LOG" >&2; exit 1
  fi
  if curl -sf -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ready":true'; then
    echo " ready"
    break
  fi
  printf "."
  sleep 5
done

curl -sf -m 5 "http://127.0.0.1:$PORT/health" | grep -q '"ready":true' || {
  echo; echo "index did not become ready in 5 minutes. See $SERVER_LOG" >&2; exit 1
}

echo
echo "health: $(curl -s -m 5 "http://127.0.0.1:$PORT/health")"
echo
echo "opening Cloudflare quick tunnel..."
cloudflared tunnel --url "http://127.0.0.1:$PORT" --no-autoupdate > "$TUNNEL_LOG" 2>&1 &
TUNNEL_PID=$!

PUBLIC_URL=""
for _ in $(seq 1 40); do
  PUBLIC_URL=$(grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "$TUNNEL_LOG" 2>/dev/null | head -1 || true)
  [ -n "$PUBLIC_URL" ] && break
  if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
    echo "tunnel died. Last 30 lines of $TUNNEL_LOG:" >&2; tail -30 "$TUNNEL_LOG" >&2; exit 1
  fi
  sleep 2
done

[ -n "$PUBLIC_URL" ] || { echo "no tunnel URL after 80s. See $TUNNEL_LOG" >&2; exit 1; }

echo
echo "======================================================================"
echo "  LIVE:  $PUBLIC_URL"
echo "======================================================================"
echo "  UI       $PUBLIC_URL/"
echo "  health   $PUBLIC_URL/health"
echo "  ask      curl -X POST $PUBLIC_URL/ask -H 'Content-Type: application/json' \\"
echo "             -d '{\"query\":\"what is a corporation\"}'"
echo
echo "  logs: $SERVER_LOG · $TUNNEL_LOG"
echo "  Ctrl-C to stop. The URL changes every run."
echo

wait "$SERVER_PID"
