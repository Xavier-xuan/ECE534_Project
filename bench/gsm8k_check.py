"""Quick correctness check: GSM8K accuracy of a running server (natural routing).

Sends the first N test questions to /v1/chat/completions with thinking
disabled, takes the last number in the reply, and reports accuracy.
"""

import argparse
import concurrent.futures as cf
import re

import pandas as pd
import requests

PROMPT = ("{q}\nSolve step by step, then give the final answer on the last "
          "line as 'Answer: <number>'.")


def last_number(text: str) -> str | None:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def ask(url: str, model: str, q: str) -> str:
    r = requests.post(f"{url}/v1/chat/completions", json={
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.format(q=q)}],
        "max_tokens": 1024, "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=600)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    p.add_argument("-n", type=int, default=100)
    p.add_argument("--workers", type=int, default=32,
                   help="concurrent requests (sets the batch the server sees)")
    args = p.parse_args()

    df = pd.read_parquet(args.data).head(args.n)
    gold = [a.split("####")[-1].strip().replace(",", "") for a in df.answer]
    with cf.ThreadPoolExecutor(args.workers) as ex:
        replies = list(ex.map(lambda q: ask(args.url, args.model, q),
                              df.question))
    correct = 0
    for g, r in zip(gold, replies):
        pred = last_number(r)
        correct += pred is not None and float(pred) == float(g)
    print(f"GSM8K accuracy: {correct}/{len(gold)} = {correct / len(gold):.3f}")


if __name__ == "__main__":
    main()
