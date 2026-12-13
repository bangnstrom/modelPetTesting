#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PET_COMMIT=5b4dd7da8b11568a3305a88bb7c99a7fc831a998
HF_COMMIT=b5e482a0108b1a9a1051078141fedc95446eb96b
mkdir -p runtime
if [ ! -d runtime/PET/.git ]; then
  git clone https://github.com/cxliu0/PET.git runtime/PET
fi
git -C runtime/PET fetch origin "$PET_COMMIT"
git -C runtime/PET checkout --detach "$PET_COMMIT"
# CPU inference must not force CUDA; full PET weights replace the VGG initialization.
python3 - <<'PY'
from pathlib import Path
p = Path('runtime/PET/models/pet.py')
s = p.read_text().replace('points_queries = points_queries.float().cuda()', 'points_queries = points_queries.float().to(samples.tensors.device)')
p.write_text(s)
p = Path('runtime/PET/models/backbones/backbone_vgg.py')
s = p.read_text().replace('vgg16_bn(pretrained=True)', 'vgg16_bn(pretrained=False)')
p.write_text(s)
PY
curl -fL --retry 3 "https://huggingface.co/Awiros/crowd-counting-and-localization/resolve/$HF_COMMIT/test.py" -o runtime/PET/test.py
if [ ! -s runtime/PET_Finetuned.safetensors ]; then
  curl -fL --retry 3 "https://huggingface.co/Awiros/crowd-counting-and-localization/resolve/$HF_COMMIT/PET_Finetuned.safetensors" -o runtime/PET_Finetuned.safetensors.part
  mv runtime/PET_Finetuned.safetensors.part runtime/PET_Finetuned.safetensors
fi
python3 -m venv runtime/venv
runtime/venv/bin/python -m pip install --upgrade pip
runtime/venv/bin/python -m pip install 'torch==2.5.1' 'torchvision==0.20.1' 'numpy<2' opencv-python-headless scipy pillow safetensors
printf '\nSetup complete. Run: cargo run --release\n'
