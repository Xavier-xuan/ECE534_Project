"""Download only the first-layer shard, or explicitly request the full checkpoint."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import hf_hub_download, snapshot_download
from . import MODEL_ID, MODEL_REVISION

SMALL_FILES = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", "model.safetensors.index.json"]


def download(cache_dir="cache/hub", revision=MODEL_REVISION, full=False, local_files_only=False):
    index_path = hf_hub_download(MODEL_ID, "model.safetensors.index.json", revision=revision,
                                 cache_dir=cache_dir, local_files_only=local_files_only)
    index = json.loads(Path(index_path).read_text(encoding="utf-8"))
    wanted = [k for k in index["weight_map"] if k == "model.embed_tokens.weight" or k.startswith("model.layers.0.")]
    shards = sorted({index["weight_map"][k] for k in wanted})
    patterns = SMALL_FILES + (list(set(index["weight_map"].values())) if full else shards)
    path = snapshot_download(MODEL_ID, revision=revision, cache_dir=cache_dir,
                             allow_patterns=patterns, local_files_only=local_files_only, max_workers=4)
    if revision == MODEL_REVISION:
        from .range_download import SHARD_NAME, verify_shard
        if not verify_shard(Path(path) / SHARD_NAME):
            raise ValueError("First shard failed official SHA-256 verification. Re-download before benchmarking.")
    print(f"Checkpoint snapshot: {path}", flush=True)
    return Path(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default="cache/hub")
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument("--full", action="store_true", help="Download all ~61GB; default is first-layer shard ~4GB")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    download(**vars(args))


if __name__ == "__main__":
    main()
