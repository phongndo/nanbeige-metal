# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface-hub", "numpy", "safetensors", "torch"]
# ///
"""Download the three official checkpoints (about 14 GB, kept in the Hugging Face cache) and pack them into one .nbm file.

usage: uv run tools/fetch_model.py [OUT.nbm]     (default: ~/.cache/nanbeige/nanbeige4.3-3b.nbm)
"""
import os, pathlib, subprocess, sys
from huggingface_hub import snapshot_download

out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path.home() / ".cache/nanbeige/nanbeige4.3-3b.nbm"
out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(".partial")
d = [snapshot_download("Nanbeige/Nanbeige4.3-3B" + s, allow_patterns=["*.json", "*.safetensors"]) for s in ("", "-INT4", "-Dflash2")]
subprocess.run([sys.executable, pathlib.Path(__file__).with_name("convert.py"), *d, tmp], check=True)
os.replace(tmp, out); print("wrote", out)
