#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./config.sh
if [[ "${SERVE_CHECKPOINT:-false}" == true ]]; then
    .venv-train/bin/python -m ours pull
    test -s "$CHECKPOINT_DIR/latest/adapter_model.safetensors" || {
        echo "No LoRA checkpoint available" >&2
        exit 1
    }
fi
exec python - <<'PYTHON'
import os
from dotenv import dotenv_values

values = dotenv_values(".env", interpolate=False)
for key in ("HF_TOKEN", "SGLANG_API_KEY"):
    if values.get(key):
        os.environ.setdefault(key, values[key])

args = [
    "sglang", "serve", os.environ["LOCAL_MODEL"],
    "--host", os.environ["SGLANG_BIND_HOST"],
    "--port", os.environ["SGLANG_PORT"],
]
if os.getenv("SGLANG_API_KEY"):
    args.extend(["--api-key", os.environ["SGLANG_API_KEY"]])
if os.getenv("SGLANG_TOOL_PARSER"):
    args.extend(["--tool-call-parser", os.environ["SGLANG_TOOL_PARSER"]])
if os.getenv("SERVE_CHECKPOINT") == "true":
    args.extend(["--lora-paths", "orbit=" + os.environ["CHECKPOINT_DIR"] + "/latest"])
os.execvp("sglang", args)
PYTHON
