"""Original V4.6 server command and process cleanup."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable


class Server:
    def __init__(self,a,name,mode,backend,fraction,policy=None,capture=None,profile=False):
        self.a=a;self.target=a.out/name;self.target.mkdir(parents=True,exist_ok=True)
        self.env=os.environ.copy()
        for key in ('CWH_FRACTION','CWH_CAPTURE_DIR','CWH_CAPTURE_MARKER','VLLM_TORCH_PROFILER_DIR',
                    'CWH_FUSION_AUDIT_DIR','CWH_FUSION_AUDIT_MARKER',
                    'CWH_MONITOR_DIR','CWH_MONITOR_MARKER'):
            self.env.pop(key,None)
        self.env.update(CWH_POLICY=str(policy or a.legacy_policy), CWH_MODE=mode or 'cw',
                        CWH_BACKEND=backend or 'torch',CWH_AUDIT_DIR=str(self.target/'weight_audits'),
                        CWH_REPLICATE='1',CWH_TRACE_ROUTING='0')
        if fraction is not None:self.env['CWH_FRACTION']=str(fraction)
        if capture:
            self.env.update(CWH_CAPTURE_DIR=str(capture),CWH_CAPTURE_MARKER=str(self.target/'marker'))
        if profile:self.env['VLLM_TORCH_PROFILER_DIR']=str(self.target/'profiler')
        self.cmd=[PY,'-m','vllm.entrypoints.openai.api_server','--model',str(a.model),
                  '--served-model-name','qwen3-moe','--host','127.0.0.1','--port',str(a.port),
                  '--tensor-parallel-size','4','--enable-expert-parallel',
                  '--all2all-backend','allgather_reducescatter','--attention-backend','FLASH_ATTN',
                  '--dtype','bfloat16','--no-enable-prefix-caching','--no-enable-chunked-prefill',
                  '--stream-interval','1','--safetensors-load-strategy','eager','--enforce-eager',
                  '--max-model-len','4096','--max-num-seqs',str(a.concurrency),
                  '--gpu-memory-utilization','0.85','--seed','20261103',
                  '--block-size','16','--num-gpu-blocks-override','16384']
        if mode in ('eplb','eplb0'):
            self.cmd+=['--enable-eplb','--eplb-config',json.dumps(dict(num_redundant_experts=(0 if mode=='eplb0' else 4),
                        window_size=1000,step_interval=3000,use_async=False))]
        elif mode is not None:
            arch=('CWHSelectiveIdentityQwen3MoeForCausalLM' if mode=='identity_selective' else
                  'CWHIdentityQwen3MoeForCausalLM' if mode=='identity' else
                  'CWHProbeQwen3MoeForCausalLM' if mode=='probe' else
                  'CWHV1Qwen3MoeForCausalLM' if mode=='v1' else 'CWHV2Qwen3MoeForCausalLM')
            self.cmd+=['--hf-overrides',json.dumps(dict(architectures=[arch]))]
        self.p=None;self.log=None

    def __exit__(self,*unused):
        if self.p:
            try:os.killpg(self.p.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:self.p.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid,signal.SIGKILL);self.p.wait()
            # Terminate workers even if parent exited first.
            try:os.killpg(self.p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        if self.log:self.log.close()
        time.sleep(5)

