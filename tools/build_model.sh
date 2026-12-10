#!/usr/bin/env bash
# Download the three official checkpoints (about 14 GB, kept in the Hugging Face cache) and pack them into models/nanbeige4.3-3b.nbm.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p models
if ! command -v uv >/dev/null; then exec nix shell nixpkgs#uv -c "$0" "$@"; fi
uv run --no-project --python 3.12 --with huggingface_hub --with safetensors --with numpy --with torch python - "$@" <<'PY'
import subprocess, sys
from huggingface_hub import snapshot_download
d = [snapshot_download("Nanbeige/Nanbeige4.3-3B" + s, allow_patterns=["*.json", "*.safetensors"]) for s in ("", "-INT4", "-Dflash2")]
subprocess.run([sys.executable, "tools/convert.py", *d, "models/nanbeige4.3-3b.nbm", *sys.argv[1:]], check=True)
PY
