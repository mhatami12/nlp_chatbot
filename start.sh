#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR/nlp_chatbot"

if [ ! -d "$PROJECT_DIR/app" ]; then
  echo "Expected app directory at: $PROJECT_DIR/app"
  exit 1
fi

cd "$PROJECT_DIR"
exec ./start.sh
