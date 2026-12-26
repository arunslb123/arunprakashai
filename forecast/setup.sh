#!/bin/bash
# Colab has everything this needs. The script checks that, installs only what is missing, and stops if there is no GPU.
set -e
python - <<'PY' || pip install -q -U "transformers>=4.56" "datasets>=3" scipy pandas matplotlib
import transformers, datasets, scipy, pandas, matplotlib
a = tuple(int(x) for x in transformers.__version__.split(".")[:2]); assert a >= (4, 56), "transformers is too old"
print("transformers", transformers.__version__, "| datasets", datasets.__version__)
PY
python -c "
import torch; assert torch.cuda.is_available(), 'No GPU. Runtime > Change runtime type > A100, then run again.'
p = torch.cuda.get_device_properties(0); print('torch', torch.__version__, '|', p.name, f'{p.total_memory/1e9:.0f} GB')"
df -h . | tail -1
python test_run.py > test.log 2>&1 || true; grep -E "WRONG|Error|FAILED|ALL GOOD" test.log || echo "The self-test did not finish: see test.log"      # on the CPU; must say ALL GOOD
python run.py --tiny > tiny.log 2>&1 || true; grep -E "Traceback|Error|ERROR|characters" tiny.log || echo "The tiny run did not finish: see tiny.log"      # on the GPU; must end with a line "... characters" and nothing else
