"""Check real fused routing against the original two-stage path outside timing."""
import json
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

from cwh_v4.policy import read_policy
from durable import atomic_json, sha
from runtime import ManagedServer, child, enough, fresh_port

TOOLS = Path(__file__).resolve().parent


def verify_layout(audit, policy, arm):
    expected_layers = sorted(i for i, rule in read_policy(policy).items() if rule['enabled'])
    expected_slots = 0 if arm == 'identity_selective' else len(expected_layers)
    expected_sha = sha(policy)
    for rank in range(4):
        data = json.loads((audit / f'rank{rank}.json').read_text())
        if (data['rank'] != rank or sorted(data['callback_layers']) != expected_layers
                or data['physical_slots_per_layer'] != 128
                or data['active_layers'] != expected_slots or data['policy_sha256'] != expected_sha):
            raise RuntimeError(f'Mismatched callback placement or expert slots in {arm}, rank {rank}')


def verify_audit(directory, expected_layers):
    expected = {(l,b) for l in expected_layers for b in ('small','large')}
    seen, max_error, moves = 0,0.,0
    for rank in range(4):
        path = directory/f'rank{rank}.jsonl'
        with path.open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        keys = {(r['layer'],r['bucket']) for r in rows}
        if keys != expected or len(rows) != len(expected):
            raise RuntimeError(f'Incomplete live fused routing parity on rank {rank}: {expected-keys}')
        seen += len(rows)
        moves += sum(r['moved'] for r in rows)
        max_error = max(max_error,max(r['max_abs_weight_error'] for r in rows))
    if moves <= 0:
        raise RuntimeError('Audit workload never exercised a hot-replica redirect')
    return dict(compared_per_layer_rank_and_bucket=seen, max_abs_weight_error=max_error,
                diagnostic_moved_across_all_ranks=moves)


def verify_live(root, model, policy, workload, deadline, studyhash):
    path = root/'fusion_audit'/'COMPLETE.json'
    if path.exists():
        state = json.loads(path.read_text())
        if state['study_sha'] != studyhash or state['validation_sha'] != sha(workload):
            raise RuntimeError('Cached routing audit does not match the study')
        for name,digest in state['files'].items():
            if sha(root/name) != digest:
                raise RuntimeError(f'Cached live audit evidence changed: {name}')
        return
    enough(deadline,600)
    attempt = path.parent/f'attempt_{uuid.uuid4().hex[:8]}'
    params = SimpleNamespace(out=attempt, model=model, port=fresh_port(),
                             legacy_policy=policy, concurrency=16, deadline=deadline)
    server = ManagedServer(params,'fusion_audit','fused_ratio','triton',None,policy=policy)
    directory = server.target/'routing_parity'
    directory.mkdir()
    marker = server.target/'enable_route_audit'
    server.env.update(CWH_FUSION_AUDIT_DIR=str(directory),CWH_FUSION_AUDIT_MARKER=str(marker))
    with server:
        verify_layout(server.target/'weight_audits',policy,'fusion_audit')
        marker.touch()
        try:
            child([sys.executable,TOOLS/'benchmark_stream.py','--base-url',f'http://127.0.0.1:{params.port}',
                   '--workload',workload,'--mode','fusion_audit','--limit',32,'--output-tokens',24,
                   '--concurrency',16,'--warmup',0,'--warmup-rounds',0,'--timeout',90,
                   '--output-prefix',server.target/'audit_requests'],
                  deadline,attempt/'client.log',monitor=server.p)
        finally:
            marker.unlink(missing_ok=True)
    summary = verify_audit(directory,[l for l,cfg in read_policy(policy).items() if cfg['enabled']])
    files = {str(p.relative_to(root)):sha(p) for p in directory.glob('rank*.jsonl')}
    atomic_json(path,dict(study_sha=studyhash,validation_sha=sha(workload),files=files,**summary))
    print('FUSION_LIVE_GATE_PASS',summary,flush=True)

