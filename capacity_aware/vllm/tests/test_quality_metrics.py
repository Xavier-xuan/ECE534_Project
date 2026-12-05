"""Check per-pass accuracy accounting and prompt-end replay assertions."""
from pathlib import Path
import sys
import unittest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_obqa import measure_batches, validate_readouts
from vllm_global_drop.worker_probe import terminal_differences, capacity_excess


class QualityMetrics(unittest.TestCase):
    def test_only_mandatory_terminal_overflow_is_allowed(self):
        # n=64, EP4, gamma=1 gives one slot per source/expert.
        ids = torch.tensor([[0,1,16]])
        valid = torch.ones_like(ids,dtype=torch.bool)
        self.assertEqual(capacity_excess(ids,valid,torch.tensor([0,1]),64,4,1.).tolist(),[1,0])
        self.assertEqual(capacity_excess(ids,valid,torch.tensor([0]),64,4,1.).tolist(),[1,1])

    def test_replay_detects_expert_and_weight_errors(self):
        def topk(_, logits, k, renorm):
            weights, experts = logits.softmax(-1).topk(k)
            return weights/weights.sum(1, keepdim=True), experts, None
        z = torch.arange(128).float().repeat(3,1)
        weights, experts,_ = topk(z,z,8,True)
        valid = torch.zeros(32,1,dtype=torch.bool)
        valid[24:] = True
        ws = torch.zeros(32,1)
        ws[experts[1]-96,0] = weights[1]
        ids = torch.ones_like(valid, dtype=torch.long)
        args = (z,ids,ws,valid,torch.tensor([1]),96,topk)
        self.assertEqual(terminal_differences(*args).tolist(),[8,0,0])
        valid[24] = False
        ws[31] /= 2
        self.assertEqual(terminal_differences(*args).tolist(),[8,1,2])

    def test_count_measured_repeats_and_partial_final_batch(self):
        rows = [{"answer":"A"} for _ in range(70)]
        def measure(batch, generate, parse, labels, warmup, repeats):
            for _ in range(warmup):
                parse(["B"]*len(batch), [], labels)
            first = parse(["A"]*len(batch), [], labels)
            parse(["B"]*len(batch), [], labels)
            return [[10.0,12.0]], first, len(batch)
        _,predictions,disagreements,correct = measure_batches(
            rows,64,measure,None,lambda outputs,*_:outputs,[32,33,34,35],5,2)
        self.assertEqual((len(predictions),disagreements,correct),(70,70,[70,0]))

    def test_replay_requires_protected_layers_correct_on_every_worker(self):
        proof = [dict(rank=i,prompt_final=dict(prompt_final_rows=500,scheduled_steps=8,
                       native_token_layers=48,custom_token_layers=23952,expected_local_calls=47904,
                       wrong_expert_counts=0,wrong_weights=0)) for i in range(4)]
        validate_readouts(proof,500)
        proof[3]["prompt_final"]["wrong_weights"] = 1
        with self.assertRaises(RuntimeError):
            validate_readouts(proof,500)
