# moe_imbalance

Baseline for studying MoE expert load imbalance on Qwen3-30B-A3B
(vLLM 0.32, DP-attention + EP, A100-40GB on Perlmutter, 4–16 GPUs).
Results and findings: `docs/baseline.md`; next steps: `docs/proposals.md`;
related work: `docs/survey.md`.

## Layout
- `env.sh` — `source env.sh vllm|sglang`: HF_HOME, NCCL OFI plugin, node-local
  compile caches, tuned fused_moe configs, venv
- `routing_control/` — vLLM plugin: routing strategies (`balanced`,
  `zipf_<alpha>`) and the per-step expert-load recorder
- `configs/fused_moe/` — EP-aware tuned Triton configs (E=32/16/11/10/8, A100-SXM4-40GB)
- `bench/run_e2e.sh` — one strategy end to end: `time` (3 timed runs),
  `stats` (expert-load record), `profile` (torch-profiler traces)
- `bench/summarize.py` — throughput table; `bench/analyze_load.py` — rank /
  expert imbalance; `bench/profile_breakdown.py` — per-step GPU time by kernel type
- `bench/moe_kernel_bench.py` — single-GPU fused_moe timing per EP rank under skew
- `bench/tune_moe_ep.py` — EP-aware fused_moe tuner (real all-gather call pattern)
- `bench/make_dataset.py`, `bench/gsm8k_check.py` — workload and correctness check
- `slurm/serve_vllm.sh` — the frozen server config (1–4 nodes);
  `slurm/batch_config.sh` — per-rank batch limits
- `slurm/e2e_sweep.sbatch` — all strategies for one GPU count;
  `slurm/in_alloc.sh` — run it inside an interactive allocation;
  `slurm/tune_list.sh` / `tune_moe.sbatch` — tuning

## Controlled variables
Only the routing strategy and the GPU count change between runs. Everything
else (parallel layout, per-rank batch limits, dataset, lengths, kernel configs,
NCCL settings) is fixed by the files above.

## Reproduce
```
# batch: one GPU count per job; FRAMEWORK=sglang for the SGLang baseline
sbatch -N 4 slurm/e2e_sweep.sbatch
sbatch -N 4 --export=ALL,FRAMEWORK=sglang,MODES=time slurm/e2e_sweep.sbatch
# or inside an interactive allocation
salloc --no-shell -N 2 -C "gpu&hbm40g" -q interactive -t 4:00:00 -A m4431_g --gpus-per-node=4
slurm/in_alloc.sh <jobid> slurm/e2e_sweep.sbatch

python bench/summarize.py --root results/e2e/vllm --root results/e2e_graphreg0/vllm
python bench/analyze_load.py results/e2e/vllm/ngpu16/natural/expert_counts_rank0.npz \
    --ep-size 16 --decode-max-tokens 1664
python bench/profile_breakdown.py results/profile/ngpu16/balanced/traces
```
