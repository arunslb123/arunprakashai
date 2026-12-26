#!/bin/bash
# Colab already has torch, transformers, datasets and huggingface_hub. This only checks them and fetches the
# small model and the Wikipedia text (about 3.5 GB). run.py fetches the 7B (15 GB) itself while the first runs go on.
set -e
python - <<'P' || pip install -q "transformers>=4.56" "datasets>=3" "huggingface_hub>=0.30"
import transformers, datasets, huggingface_hub, torch
v = tuple(int(x) for x in transformers.__version__.split(".")[:2]); print("torch", torch.__version__, "transformers", transformers.__version__, "datasets", datasets.__version__)
assert v >= (4, 56), "transformers is too old"
P
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
free -g | sed -n 1,2p; df -h . | tail -1
python - <<'P'
from huggingface_hub import snapshot_download
from datasets import load_dataset
snapshot_download("Qwen/Qwen2.5-1.5B", allow_patterns=["*.json", "*.safetensors", "*.txt"])
print(len(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")), "lines of Wikipedia")
P
echo "Ready. A quick test of the whole path: python run.py --tiny    Then: python run.py"
