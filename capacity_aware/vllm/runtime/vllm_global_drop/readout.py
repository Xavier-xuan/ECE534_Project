"""Expose completed-prompt sample rows to MoE layers during vLLM V1 eager forward.

Pinned to vLLM v0.11.0, vllm/v1/worker/gpu_model_runner.py. _prepare_inputs
packs the *reordered* requests consecutively and returns logits_indices for all
scheduled requests. That vector includes partial-prefill tails which the sampler
discards. Only select rows whose scheduled interval completes the actual prompt.
"""
from contextvars import ContextVar
from functools import wraps

import numpy as np
import torch


_OUTSIDE = object()
_active = ContextVar("qwen_readout_step", default=_OUTSIDE)
_stats = {"scheduled_steps": 0, "prompt_final_rows": 0}


def reset_capture_stats():
    for name in _stats:
        _stats[name] = 0


def capture_stats():
    return dict(_stats)


def _completed(computed, prompts, scheduled):
    """Positions in runner request order whose last scheduled row is prompt end."""
    if not (computed.shape == prompts.shape == scheduled.shape):
        raise ValueError("Request metadata vectors disagree")
    if np.any(scheduled <= 0) or np.any(prompts <= 0) or np.any(computed < 0):
        raise ValueError("Invalid live request lengths")
    end = computed + scheduled
    if np.any((computed < prompts) & (end > prompts)):
        raise RuntimeError("Unexpected mixed prompt/decode span in single-token benchmark")
    return np.flatnonzero(end == prompts)


def _wrap_runner(cls):
    if getattr(cls.execute_model, "_qwen_readout_capture", False):
        return
    execute = cls.execute_model
    prepare = cls._prepare_inputs

    @wraps(execute)
    def scoped(runner, *args, **kwargs):
        step = _active.set(None)
        try:
            return execute(runner, *args, **kwargs)
        finally:
            _active.reset(step)

    @wraps(prepare)
    def capture(runner, scheduler_output):
        result = prepare(runner, scheduler_output)
        if _active.get() is not None:
            raise RuntimeError("Unexpected runner execution scope while capturing readout rows")
        _, logits_indices, spec, scheduled, _, _, ubatches, _ = result
        batch = runner.input_batch
        n = len(scheduled)
        if spec is not None or ubatches is not None or n != batch.num_reqs or logits_indices.shape != (n,):
            raise RuntimeError("Readout experiment requires unmicrobatched V1 eager non-speculative sampling")
        selected = _completed(batch.num_computed_tokens_cpu[:n], batch.num_prompt_tokens[:n], scheduled)
        if selected.size == n:
            rows = logits_indices
        elif selected.size:
            select = torch.from_numpy(selected).to(device=logits_indices.device, dtype=torch.long, non_blocking=True)
            rows = logits_indices.index_select(0, select)
        else:
            rows = logits_indices[:0]
        n_tokens = int(scheduler_output.total_num_scheduled_tokens)
        _active.set((n_tokens, rows.long()))
        _stats["scheduled_steps"] += 1
        _stats["prompt_final_rows"] += int(selected.size)
        return result

    scoped._qwen_readout_capture = True
    cls._prepare_inputs = capture
    cls.execute_model = scoped


def install_readout_capture():
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    _wrap_runner(GPUModelRunner)


def prompt_final_rows(token_count, device):
    """Local indices into replicated hidden states; shared across the 48 layers."""
    step = _active.get()
    if step is _OUTSIDE:
        # vLLM's profiling and kernel warmup call _dummy_run directly.
        return torch.empty(0, dtype=torch.long, device=device)
    if step is None:
        raise RuntimeError("Live model forward started before capturing prompt-final rows")
    scheduled, rows = step
    if token_count != scheduled or rows.device != torch.device(device):
        raise RuntimeError("Unexpected padding, token slicing or device for captured readout rows")
    return rows
