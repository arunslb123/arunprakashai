#!/bin/bash
# Colab: vLLM in its own Python environment, the dataset and the model. About 6 to 10 minutes.
set -e
cd "$(dirname "$0")"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader      # stops here if there is no GPU
unset UV_SYSTEM_PYTHON UV_PIP_SYSTEM_PYTHON        # otherwise uv installs into Colab's own Python
pip -q install uv
[ -x /content/v/bin/python ] || uv venv -q /content/v --python 3.12
# the versions that the published setup gave on 25 December
VIRTUAL_ENV=/content/v uv pip install -q vllm==0.35.0 transformers==5.25.1 math-verify==0.9.0 pandas==3.1.2 pyarrow==27.0.0 --torch-backend=auto
/content/v/bin/python -c "import torch; assert torch.cuda.is_available(), 'torch does not see the GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
/content/v/bin/python fetch.py
