#!/usr/bin/env bash
# STARE: hierarchical RL training entry point.
# Multi-GPU training driver. Override CONFIG_NAME / NUM_GPUS / GPU_IDS via env.
set -euo pipefail

CONFIG_NAME="${CONFIG_NAME:-stare_sd3}"          # see configs/stare.py
NUM_GPUS="${NUM_GPUS:-2}"
GPU_IDS="${GPU_IDS:-0,1}"
MIXED_PRECISION="${MIXED_PRECISION:-fp16}"
OUTPUT_ROOT="${OUTPUT_ROOT:-logs/stare}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Memory / NCCL defaults; override or `unset` if your cluster differs.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

OUTPUT_DIR="${OUTPUT_ROOT}/${CONFIG_NAME}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUTPUT_DIR}"

echo "[STARE] Repo root  : ${REPO_ROOT}"
echo "[STARE] Config     : ${CONFIG_NAME}"
echo "[STARE] GPUs       : ${GPU_IDS}  (NUM_GPUS=${NUM_GPUS})"
echo "[STARE] Output dir : ${OUTPUT_DIR}"

cd "${REPO_ROOT}"

CUDA_VISIBLE_DEVICES="${GPU_IDS}" accelerate launch \
    --num_machines=1 \
    --num_processes="${NUM_GPUS}" \
    --gpu_ids="${GPU_IDS}" \
    --mixed_precision="${MIXED_PRECISION}" \
    scripts/train_stare.py \
    --config_file="configs/stare.py:${CONFIG_NAME}" \
    2>&1 | tee "${OUTPUT_DIR}/training.log"
