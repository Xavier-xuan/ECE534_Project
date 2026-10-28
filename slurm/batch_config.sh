# Fixed per-DP-rank batch limits, chosen once at 4 GPUs and reused for 8/12/16.
# MAX_NUM_SEQS: 104 x (1024 + 512) tokens = 159,744 <= 171,584 KV tokens per
#   rank at 4 GPUs (the tightest case), so no preemption; multiple of 8 so it
#   matches a CUDA graph size.
# MAX_NUM_BATCHED_TOKENS: best of 2048 / 8192 / 16384 at 4 GPUs, natural
#   routing (8039 / 9007 / 8848 output tok/s, results/tune_batch/).
export MAX_NUM_SEQS=104
export MAX_NUM_BATCHED_TOKENS=8192
