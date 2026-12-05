"""CPU/Gloo distributed EP checks; no downloaded checkpoint or CUDA required."""
import json

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from capacity_qwen.expert_parallel import shard_expert_ids
from capacity_qwen.ep_selftest import spawn_gloo_worker


def test_four_way_contiguous_expert_ownership():
    shards = [list(shard_expert_ids(128, rank, 4)) for rank in range(4)]
    assert shards == [list(range(start, start + 32)) for start in (0, 32, 64, 96)]
    assert sorted(expert for shard in shards for expert in shard) == list(range(128))


@pytest.mark.parametrize("experts,rank,world", [(7, 0, 4), (8, -1, 4), (8, 4, 4), (8, 0, 0)])
def test_invalid_expert_sharding_is_rejected(experts, rank, world):
    with pytest.raises((ValueError, TypeError)):
        shard_expert_ids(experts, rank, world)


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Requires torch.distributed Gloo")
def test_four_rank_gloo_dispatch_matches_full_expert_oracle(tmp_path):
    # Some Windows PyTorch wheels advertise Gloo while containing no usable
    # transport. Probe the actual device, rather than reporting a false pass.
    try:
        dist.ProcessGroupGloo.create_device(hostname="127.0.0.1")
    except RuntimeError as exc:
        if "unsupported gloo device" in str(exc):
            pytest.skip(f"Installed PyTorch Gloo transport unavailable: {exc}")
        raise
    # Do not pre-create the file-store path. All children share only this URI;
    # each rank constructs its own model, owned expert shard, and source tokens.
    init_method = (tmp_path / "gloo_init").resolve().as_uri()
    output = tmp_path / "ep_selftest.json"
    mp.spawn(spawn_gloo_worker, args=(4, init_method, str(output)), nprocs=4, join=True)
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["status"] == "passed"
    assert result["world_size"] == 4
    assert result["backend"] == "gloo"
    assert len(result["cases"]) == 18
    assert all(case["status"] == "passed" for case in result["cases"])
