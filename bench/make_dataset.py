"""Build fixed-length benchmark prompts from a text source.

Each prompt is real text cut to exactly `--input-len` tokens of the model's
tokenizer (verified by re-encoding), written as vLLM bench "custom" jsonl:
{"prompt": ..., "output_tokens": ...}. Records shorter than input-len are
concatenated with the next ones. Sources (`--source`, file in `--input`):
  sharegpt    ShareGPT json (conversation turns)
  codealpaca  CodeAlpaca-20k json (instruction, input, output)
  gsm8k       GSM8K parquet (question, answer); use the train split so the
              test split stays free for accuracy checks
"""

import argparse
import json
import random

from transformers import AutoTokenizer


def load_texts(source: str, path: str) -> list[str]:
    if source == "sharegpt":
        with open(path) as f:
            convs = json.load(f)
        return ["\n\n".join(t["value"] for t in c.get("conversations", [])
                            if t.get("value")) for c in convs]
    if source == "codealpaca":
        with open(path) as f:
            rows = json.load(f)
        return ["\n\n".join(x for x in (r["instruction"], r["input"], r["output"])
                            if x) for r in rows]
    if source == "gsm8k":
        import pandas as pd
        df = pd.read_parquet(path)
        return [f"{q}\n\n{a}" for q, a in zip(df["question"], df["answer"])]
    raise ValueError(source)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["sharegpt", "codealpaca", "gsm8k"],
                   default="sharegpt")
    p.add_argument("--input", required=True, help="source file")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    p.add_argument("--input-len", type=int, default=1024)
    p.add_argument("--output-len", type=int, default=512)
    p.add_argument("--num-prompts", type=int, default=8000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    texts = load_texts(args.source, args.input)
    random.Random(args.seed).shuffle(texts)

    out, buf = [], []
    for text in texts:
        if len(out) >= args.num_prompts:
            break
        if not text:
            continue
        buf.extend(tok.encode(text + "\n\n", add_special_tokens=False))
        if len(buf) < args.input_len:
            continue
        prompt = tok.decode(buf[:args.input_len])
        buf = []
        # Decoding can merge tokens at the cut; keep only exact round trips.
        if len(tok.encode(prompt, add_special_tokens=False)) == args.input_len:
            out.append({"prompt": prompt, "output_tokens": args.output_len})

    with open(args.out, "w") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} prompts of {args.input_len} tokens to {args.out}")


if __name__ == "__main__":
    main()
