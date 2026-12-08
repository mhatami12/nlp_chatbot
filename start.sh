#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -f static/index.html ]; then
  echo "static/index.html not found. Build the UI first:"
  echo "  npm --prefix rag-chat-ui ci && npm --prefix rag-chat-ui run build"
  exit 1
fi

# The app's settings loader does not export these; the Hugging Face libraries read them from the environment.
if [ -f .env ]; then
  for name in HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_TOKEN; do
    line="$(grep -E "^${name}=" .env | tail -n 1 || true)"
    if [ -n "$line" ]; then
      value="${line#*=}"
      value="${value%\"}"; value="${value#\"}"
      export "$name=$value"
    fi
  done
fi

# The app's port: PORT from the shell first, then CHATBOT_PORT from .env, else 8000.
if [ -z "${PORT:-}" ] && [ -f .env ]; then
  line="$(grep -E "^CHATBOT_PORT=" .env | tail -n 1 || true)"
  if [ -n "$line" ]; then
    PORT="${line#*=}"
    PORT="${PORT%\"}"; PORT="${PORT#\"}"
  fi
fi

extra=()
for arg in "$@"; do
  if [ "$arg" = "--reload" ]; then
    # never watch the virtualenv or node_modules, or every library file triggers a restart
    extra+=(--reload-exclude ".venv/*" --reload-exclude "rag-chat-ui/node_modules/*" --reload-exclude "tests/*")
  fi
done

exec python -m uvicorn main:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" "$@" ${extra[@]+"${extra[@]}"}
