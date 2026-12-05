"""Compare fused routing with the pinned upstream router on real model forwards."""
import json
from pathlib import Path

import torch

ATOL = 2e-6
RTOL = 2e-5


def compare(weights, ids, ref_weights, ref_ids, context):
    """Fail on physical ID or routing weight mismatch; only called outside timing."""
    if not torch.equal(ids,ref_ids):
        mismatches = int((ids != ref_ids).sum().item())
        raise RuntimeError(f'{context}: {mismatches} physical Expert IDs differ')
    torch.testing.assert_close(weights,ref_weights,atol=ATOL,rtol=RTOL,msg=context)
    return float((weights-ref_weights).abs().max().item()) if weights.numel() else 0.


class LiveAudit:
    def __init__(self, directory, marker, rank, cfg, fraction):
        self.output = Path(directory)/f'rank{rank}.jsonl'
        self.marker = Path(marker)
        self.cfg = cfg
        self.fraction = fraction
        self.seen = set()

    def __call__(self, hidden, logits, topk, renormalize, call, weights, ids):
        rows = logits.shape[0]
        if not rows:
            return
        bucket = 'small' if rows <= 32 else 'large'
        if bucket in self.seen or not self.marker.is_file():
            return

        from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk
        from .routing import redirect
        expected_weights, original = fused_topk(hidden,logits,topk,renormalize)[:2]
        expected_ids = redirect(original,logits,self.cfg,'ratio','triton',self.fraction,call)
        layer = self.cfg['layer']
        err = compare(weights,ids,expected_weights,expected_ids,f'live layer {layer}, {rows} rows')
        with self.output.open('a') as stream:
            stream.write(json.dumps(dict(layer=layer, bucket=bucket, rows=rows, max_abs_weight_error=err,
                                         moved=int(((original==self.cfg['hot']) &
                                             (ids==self.cfg['cold'])).sum().item())))+'\n')
        self.seen.add(bucket)
