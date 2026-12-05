#!/usr/bin/env python3
"""Exact physical ID and numeric weight checks against vLLM before model load."""
import argparse
from pathlib import Path
import statistics
import time

import torch
from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk

from cwh_v4.fusion_audit import compare
from cwh_v4.fused_routing import bind_route
from cwh_v4.routing import redirect
from durable import atomic_json


def make_logits(rows, dtype, pattern):
    logits = torch.randn(rows,128,device='cuda').to(dtype)
    if pattern == 'all_equal':
        logits.zero_()
    if pattern == 'topk_ties':
        logits[:,[1,3,9,16,34,61,71,96,100,127]] = 10
    if pattern == 'cold_warm_hot':
        logits[:,[16,34,71]] = torch.tensor([7.,8.,9.],device='cuda',dtype=dtype)
    return logits


def benchmark(hidden,logits,cfg):
    fused = bind_route(cfg)

    def old(call):
        weights,ids = fused_topk(hidden,logits,8,True)[:2]
        return weights,redirect(ids,logits,cfg,'ratio','triton',call=call)

    methods = {
        'native_topk':lambda call: fused_topk(hidden,logits,8,True)[:2],
        'old_topk_and_remap':old,
        'fused_topk_and_remap':lambda call: fused(hidden,logits,8,True,call),
    }
    out = {k:dict(event_us=[],host_us=[]) for k in methods}
    for fn in methods.values():
        for i in range(8):
            fn(i+1)
    torch.cuda.synchronize()
    start,finish = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    order = list(methods)
    for trial in range(6):
        for key in (order[trial%3:]+order[:trial%3]):
            fn = methods[key]
            start.record()
            t0 = time.perf_counter_ns()
            for i in range(128):
                fn(i+1)
            took = time.perf_counter_ns()-t0
            finish.record()
            finish.synchronize()
            out[key]['event_us'].append(start.elapsed_time(finish)*1000/128)
            out[key]['host_us'].append(took/128000)
    return {k:{name:statistics.median(v) for name,v in times.items()} for k,times in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    torch.manual_seed(20261129)
    cfg = dict(layer=7,enabled=True,hot=16,cold=71,warm=34,replica_fraction=.5)
    checks, max_err, timing = 0,0.,{}
    for rows in (1,3,16,32,33,128,512,4096):
        hidden = torch.empty(rows,2048,device='cuda',dtype=torch.bfloat16)
        for dtype in (torch.bfloat16,torch.float32):
            for pattern in ('normal','all_equal','topk_ties','cold_warm_hot'):
                logits = make_logits(rows,dtype,pattern)
                for norm in (False,True):
                    ref_weights, ref_ids = fused_topk(hidden,logits,8,norm)[:2]
                    for fraction in (0.,.25,.5,.75,1.):
                        call = 173
                        expected = redirect(ref_ids,logits,cfg,'ratio','triton',fraction,call)
                        weights, ids = bind_route(cfg,fraction)(hidden,logits,8,norm,call)
                        err = compare(weights,ids,ref_weights,expected,
                                      f'synthetic {rows=} {dtype=} {pattern=} {norm=} {fraction=}')
                        max_err = max(max_err,err)
                        checks += 1
        if rows in (3,16,32,512):
            timing[str(rows)] = benchmark(hidden,make_logits(rows,torch.bfloat16,'normal'),cfg)
    atomic_json(a.out,dict(checks=checks,max_abs_weight_error=max_err,timings=timing,
                          note='Hot-loop CUDA event time can include host submission gaps. Isolated routing only.'))
    print('FUSION_CUDA_GATE_PASS',checks,a.out,flush=True)


if __name__ == '__main__':
    main()
