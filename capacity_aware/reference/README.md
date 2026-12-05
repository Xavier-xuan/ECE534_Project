# PyTorch reference engine

This directory contains the standalone implementation used before the vLLM port. Start commands here. `capacity_qwen/routing.py` builds routing plans and `capacity_qwen/expert_parallel.py` handles distributed dispatch. The layer benchmark, full-model OpenBookQA runner, chat generator, scaling scripts and report generators use this engine.

## Perlmutter

On the login node, prepare a PyTorch environment and the OpenBookQA data. The reference engine uses Transformers 4.57.1. For the vLLM comparison, use the separate environment in the [main experiment guide](../README.md).

```bash
export VENV_PATH="$SCRATCH/venvs/capacity-qwen3-ep4"
PYTORCH_MODULE=pytorch/2.8.0 bash scripts/setup_perlmutter.sh
module load pytorch/2.8.0
export PROJECT_DIR="$PWD"
export OPENBOOKQA_DIR="$PROJECT_DIR/data/openbookqa"
"$VENV_PATH/bin/python" -m capacity_qwen.openbookqa_data --output-dir "$OPENBOOKQA_DIR"
```

Set `MODEL_SNAPSHOT` to the pinned full checkpoint described in the main guide. Inside a one-node, four-GPU allocation, the command below compares direct top-8 with Local ED on validation at a global batch of 64. The reference runner takes a **per-rank** batch size.

```bash
METHODS=ed GAMMAS="1 1.5" SPLIT=validation LIMIT=500 BATCH_SIZE_PER_RANK=16 bash scripts/run_openbookqa_highload.sh
```

Use `scripts/run_packed_global_ed_openbookqa.sh` for the original packed-expert experiment (its historical batch size is 64 *per rank*). `capacity_qwen.ep_report` and `capacity_qwen.openbookqa_report` produce the comparison plots and tables. Use each module’s `--help` for output options.

## Local development

Run `python -m pytest -q tests` in the reference environment. On Windows with a compatible CUDA PyTorch installation, `setup.ps1` prepares dependencies and `run_reproduction.ps1` runs the tests and pretrained first-layer benchmark. Example inputs are in `data/`.
