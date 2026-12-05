#!/usr/bin/env bash
# Login node with network. Creates independent Linux envs; never installs into the project env.
set -euo pipefail
: "${SCRATCH:?}" "${VENV_PATH:?}"
base="${ENGINE_ENVS:-$SCRATCH/venvs/obqa-engines}"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
for item in vllm:0.11.0 sglang:0.5.5; do
    name="${item%:*}"; release="${item#*:}"
    path="$base/$name-$release"
    if [[ ! -x "$path/bin/python" ]]; then
        "$VENV_PATH/bin/python" -m venv "$path"
    fi
    packages=("$name==$release")
    if [[ "$name" == vllm ]]; then
        # vLLM 0.11.0 caches the tokenizer's all_special_tokens_extended property.
        packages+=("transformers==4.56.2")
    fi
    "$path/bin/python" -m pip install "${packages[@]}" --extra-index-url https://download.pytorch.org/whl/cu128
    "$path/bin/python" -m pip check
    if [[ "$name" == vllm ]]; then
        "$path/bin/python" -c 'from transformers import PreTrainedTokenizerBase; assert hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended")'
    fi
    "$path/bin/python" -m pip freeze > "$path/obqa.freeze.txt"
done
