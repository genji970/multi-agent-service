#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .venv/bin/activate ]]; then
    source .venv/bin/activate
fi
if [[ $# -gt 0 ]]; then
    exec python -m agent_core.cli "$@"
fi
if [[ ! -f frontend/dist/index.html ]]; then
    (cd frontend && npm ci && npm run build)
fi
python -c 'import os; from dotenv import load_dotenv; load_dotenv(".env"); assert os.getenv("APP_TOKEN"), "Set APP_TOKEN in .env"'
exec python -m uvicorn agent_core.api:app --host "${HOST:-127.0.0.1}" --port "${PORT:-3000}"
