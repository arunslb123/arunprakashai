# On a fresh Colab machine: python tools in their own environment, then the model files.
set -e
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
unset UV_SYSTEM_PYTHON UV_PIP_SYSTEM_PYTHON
pip -q install uv; uv venv -q --clear --python 3.12 /content/v
uv pip install -q --python /content/v/bin/python vllm==${VLLM:-0.35.0} "transformers>=5.16.1,<5.26.0,!=5.25.0" peft==0.22.0 resvg-py==0.6.0 pillow numpy scipy hf_transfer
/content/v/bin/python -c "import vllm, torch, transformers, peft; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.version.cuda, 'transformers', transformers.__version__, 'peft', peft.__version__, torch.cuda.is_available())"
for m in "$@"; do HF_HUB_ENABLE_HF_TRANSFER=1 /content/v/bin/hf download "$m" --quiet --exclude "*.pth" "original/*" | tail -1; done
echo SETUP_DONE
