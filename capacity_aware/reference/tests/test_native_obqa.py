from types import SimpleNamespace

import pytest

from capacity_qwen.native_obqa import measure, parse_sgl, parse_vllm


def test_protocol_scores_same_conditional_label_even_if_free_generation_differs():
    inputs, labels = [[9, 8]], [32, 33, 34, 35]
    meta = {"prompt_tokens": 2, "completion_tokens": 1,
            "output_token_ids_logprobs": [[(-4., 35, None), (-5., 32, None), (-1., 34, None), (-2., 33, None)]]}
    sgl = [{"text": "Else", "meta_info": meta}]
    vllm = [SimpleNamespace(prompt_token_ids=inputs[0], outputs=[SimpleNamespace(token_ids=(34,))])]
    assert parse_sgl(sgl, inputs, labels) == parse_vllm(vllm, inputs, labels) == ["C"]
    meta["output_token_ids_logprobs"][0].pop()
    with pytest.raises(ValueError):
        parse_sgl(sgl, inputs, labels)


def test_same_two_batches_first_repeat_scored_and_warmups_excluded():
    sizes = []
    def generate(batch):
        sizes.append(len(batch))
        return ["AB"[len(sizes)%2]] * len(batch)
    elapsed, labels, different = measure([{"input_ids":[i]} for i in range(500)],generate,
                                         lambda out, batch, ids: out, [], 2, 3)
    assert sizes == [256]*5 + [244]*3
    assert list(map(len,elapsed)) == [3,3]
    assert labels == ["B"]*256 + ["A"]*244 and different==500
