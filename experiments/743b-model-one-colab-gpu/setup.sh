#!/bin/bash
# Installs only what is missing on Colab and downloads the four models (about 26 GB). Run it once, before run.py.
set -euo pipefail
cd "$(dirname "$0")"
# pip changes nothing if Colab's own versions fit. Tested with transformers 5.15 and 5.27 and peft 0.22 (older peft stops when it finds an old torchao).
python3 -m pip install -q "transformers>=5.15,<6" "peft>=0.22,<1" scikit-learn hf-xet
python3 -c "import torch, transformers, peft, sklearn; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| scikit-learn', sklearn.__version__)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
echo "The whole path with tiny models on this GPU, one to two minutes:"
rm -rf /tmp/tiny; python3 run.py --tiny --gpu --dir /tmp/tiny > /tmp/tiny.log 2>&1 && echo "tiny run: fine" || { echo "tiny run: FAILED, look here before the real run"; tail -30 /tmp/tiny.log; }
python3 run.py --download
df -h . | tail -1
