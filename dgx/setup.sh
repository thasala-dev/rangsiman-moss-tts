#!/usr/bin/env bash
# One-time setup on the DGX Spark. Run from the project root on the Spark:
#   bash dgx/setup.sh
# Starts NVIDIA's PyTorch container (ARM64 + Blackwell GB10 support), installs the
# pinned Python deps into it and downloads the teacher models (~17 GB) + Whisper.
set -euo pipefail
NGC_IMAGE="${NGC_IMAGE:?set NGC_IMAGE to the NVIDIA PyTorch container tag recommended for DGX Spark, e.g. nvcr.io/nvidia/pytorch:<tag>-py3}"
NAME="${NAME:-rangsiman-moss}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

docker run -d --name "$NAME" --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$ROOT":/work -v "${HF_HOME:-$HOME/.cache/huggingface}":/root/.cache/huggingface \
  -w /work "$NGC_IMAGE" sleep infinity

docker exec "$NAME" bash -lc '
  set -e
  python -c "import torch; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, torch.cuda.get_device_name(0))"
  pip install -q -r dgx/requirements-teacher.txt
  hf download OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5 --local-dir models/MOSS-TTS-Local-Transformer-v1.5
  hf download OpenMOSS-Team/MOSS-Audio-Tokenizer-v2 --local-dir models/MOSS-Audio-Tokenizer-v2
  python -c "from faster_whisper import WhisperModel; WhisperModel(\"large-v3-turbo\", device=\"cpu\", compute_type=\"int8\")"
  python dgx/check_codec.py
'
echo "ready: docker exec -it $NAME bash"
