#!/bin/bash -l
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -q regular
#SBATCH -t 02:00:00
#SBATCH -J qwen-obqa-final
#SBATCH -o slurm-final-%j.log
set -euo pipefail
module load pytorch/2.8.0
cd "${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
export VENV_PATH="${VENV_PATH:-$SCRATCH/venvs/capacity-qwen3-ep4}"
export MODEL_SNAPSHOT="${MODEL_SNAPSHOT:-$SCRATCH/hf-capacity-qwen3/hub/models--Qwen--Qwen3-30B-A3B/snapshots/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39}"
bash scripts/run_final_obqa.sh "${FINAL_MODE:-all}"
