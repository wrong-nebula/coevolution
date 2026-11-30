#!/usr/bin/env bash
# Co-Evolution v3: dedicated MapAnything environment (Apple Silicon, MPS/CPU, no CUDA).
# Everything is pinned so a benchmark number can be traced to exact code + weights.
#   code    : facebookresearch/map-anything @ 3d10cf7 (mapanything 1.1.4, Apache-2.0 code)
#   weights : facebook/map-anything-apache @ 00f9c24 (Apache-2.0, 4.9 GB model.safetensors)
# Needs ~6.5 GB free disk (1.2 GB venv + 4.9 GB checkpoint in the Hugging Face cache).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/.venv-mapanything"
MAPANYTHING_COMMIT="3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9"
MAPANYTHING_HF_REPO="facebook/map-anything-apache"
MAPANYTHING_HF_REVISION="00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a"

[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python 3.12
uv pip install --python "$VENV/bin/python" \
  "mapanything @ git+https://github.com/facebookresearch/map-anything.git@${MAPANYTHING_COMMIT}" \
  "torch==2.8.0" "torchvision==0.23.0" "torchaudio==2.8.0" scipy pytest

"$VENV/bin/python" - <<PY
import torch
from huggingface_hub import snapshot_download
p = snapshot_download("${MAPANYTHING_HF_REPO}", revision="${MAPANYTHING_HF_REVISION}",
                      allow_patterns=["config.json", "model.safetensors", "README.md"])
print({"torch": torch.__version__, "mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available(), "checkpoint": p})
PY
