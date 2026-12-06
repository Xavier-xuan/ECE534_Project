"""OpenBookQA validation with the capacity_aware (GED) branch's protocol.

Same prompt as capacity_aware/reference/capacity_qwen/openbookqa_data.py
build_prompt, through the chat template with thinking disabled; one answer
token restricted to A/B/C/D; questions sent in batches of --batch-size
concurrent requests (the GED branch: 64 per synchronous call). Under DEP the
batch is spread over the DP ranks, e.g. 16 questions per rank at 4 GPUs, the
size of one of the GED branch's four sources.
"""
import argparse
import concurrent.futures as cf
import json

import requests

LABELS = "ABCD"


def build_prompt(row):
    lines = [f"{l}. {t}" for l, t in zip(row["choices"]["label"], row["choices"]["text"])]
    assert row["choices"]["label"] == list(LABELS)
    return ("Answer the following multiple-choice science question. "
            "Choose the single best answer. Reply with only one capital letter: A, B, C, or D.\n\n"
            f"Question: {row['question_stem']}\n" + "\n".join(lines))


def ask(url, model, prompt, label_ids):
    r = requests.post(f"{url}/v1/chat/completions", json={
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1, "temperature": 0.0, "allowed_token_ids": label_ids,
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=600)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out")
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    label_ids = [tok.convert_tokens_to_ids(l) for l in LABELS]
    rows = [json.loads(s) for s in open(a.data) if s.strip()]
    preds = []
    with cf.ThreadPoolExecutor(a.batch_size) as ex:
        for i in range(0, len(rows), a.batch_size):  # synchronous batches
            batch = rows[i:i + a.batch_size]
            preds += list(ex.map(lambda r: ask(a.url, a.model, build_prompt(r), label_ids), batch))
    correct = sum(p == r["answerKey"] for p, r in zip(preds, rows))
    res = {"questions": len(rows), "correct": correct, "accuracy_pct": 100 * correct / len(rows),
           "batch_size": a.batch_size, "protocol": "GED branch prompt, chat template, no thinking"}
    if a.out:
        json.dump({**res, "predictions": preds}, open(a.out, "w"))
    print("OBQA_CHAT", json.dumps(res))


if __name__ == "__main__":
    main()
