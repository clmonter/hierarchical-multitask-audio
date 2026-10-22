#!/usr/bin/env bash
# Trains the 3 models x 2 architectures.
# Usage: DATA_PATH=/path/to/audio bash scripts/run_all.sh [a]
set -euo pipefail

DATA_PATH="${DATA_PATH:?Set DATA_PATH to the root folder of the audio chunks}"
A="${1:-0.8}"

declare -A CKPT=(
  [PANNs]="pretrained/Cnn14_16k_mAP=0.438.pth"
  [BEATs]="pretrained/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt1.pt"
  [PaSST]=""
)

for MODEL in PANNs PaSST BEATs; do
  for ARCH in sequential multihead; do
    echo "=== ${MODEL} / ${ARCH} / a=${A} ==="
    EXTRA=()
    [[ -n "${CKPT[$MODEL]}" ]] && EXTRA=(--checkpoint "${CKPT[$MODEL]}")
    python -m src.train --model "$MODEL" --architecture "$ARCH" --a "$A" \
      --data_path "$DATA_PATH" "${EXTRA[@]}"
  done
done
