"""Build the fixed-length benchmark prompts from ShareGPT.

Each prompt is real conversation text cut to exactly `--input-len` tokens of
the model's tokenizer (verified by re-encoding), written as vLLM bench
"custom" jsonl: {"prompt": ..., "output_tokens": ...}. Conversations shorter
than input-len are concatenated with the next ones.
"""

import argparse
import json
import random

from transformers import AutoTokenizer


def conversation_text(conv: dict) -> str:
    return "\n\n".join(t["value"] for t in conv.get("conversations", [])
                       if t.get("value"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sharegpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    p.add_argument("--input-len", type=int, default=1024)
    p.add_argument("--output-len", type=int, default=512)
    p.add_argument("--num-prompts", type=int, default=8000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    with open(args.sharegpt) as f:
        convs = json.load(f)
    random.Random(args.seed).shuffle(convs)

    out, buf = [], []
    for conv in convs:
        if len(out) >= args.num_prompts:
            break
        text = conversation_text(conv)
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
