#!/bin/bash
# Everything the run needs on a Colab G4, and a test of the whole script on a tiny model while the big one downloads.
# Run it again after an interruption: finished steps are skipped. The commands and versions are those of the published notebook.
# usage: bash setup.sh          (about 30 minutes, nearly all of it the 185 GB download)
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); mkdir -p "$HERE/data" "$HERE/out"; t() { date +%H:%M:%S; }

# ---- 1. the right machine? Colab may give another GPU without saying so
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
GPU=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); RAM=$(free -g | awk '/Mem:/{print $2}'); DISK=$(df -BG --output=avail /content | tail -1 | tr -dc 0-9); GOT=$( (du -sBG /content/glm54 2>/dev/null || true) | cut -f1 | tr -dc 0-9)
echo "GPU ${GPU} MiB, RAM ${RAM} GiB, free disk ${DISK} GiB, $(nproc) cores"
[ "$GPU" -gt 90000 ] || { echo "STOP: this is not the G4 with 96 GB"; exit 1; }
[ "$RAM" -ge 160 ] || { echo "STOP: the model needs about 170 GiB of RAM, choose High-RAM"; exit 1; }
[ $((DISK + ${GOT:-0})) -ge 177 ] || { echo "STOP: the model needs 173 GiB of disk, and the rest a few more"; exit 1; }

# ---- 2. the model, in the background
cat > /content/download.sh <<'D'
set -e
pip install -q -U huggingface_hub hf_xet
export HF_XET_HIGH_PERFORMANCE=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
hf download AtomicChat/GLM-5.4-GSQ-RCO-GGUF --revision 96ebf5c33ea6e22919b36773fefa67a6899b7df6 --include 'IQ1_M/*.gguf' --include SHA256SUMS --include LICENSE --local-dir /content/glm54
echo DOWNLOAD_DONE
cd /content/glm54 && grep '^[0-9a-f]* .*IQ1_M/\|^IQ1_M/' SHA256SUMS | xargs -d '\n' -P 5 -I{} sh -c 'echo "{}" | sha256sum -c -'
[ "$(ls IQ1_M/*-of-00005.gguf | wc -l)" = 5 ] && echo ALL_VERIFIED
D
if ! grep -q ALL_VERIFIED /content/download.log 2>/dev/null && ! pgrep -f '[b]ash /content/download.sh' > /dev/null; then
  nohup setsid bash /content/download.sh > /content/download.log 2>&1 &
  sleep 45                                    # it first updates huggingface_hub; keep the two pips apart
fi

# ---- 3. the Python packages, in their own folder
ENV=/content/lora_env
if [ ! -f $ENV/.done ]; then
  mkdir -p $ENV; echo "$(t) packages"
  REST="unsloth_zoo==2026.12.12 huggingface_hub==2.8.0 tokenizers==0.23.3 kernels==0.19.3 trl==1.20.0 torchao==0.18.0 gguf==0.19.0 typer==0.28.0 json5==0.17.3 structlog==26.1.0 msgspec==0.23.0 cut_cross_entropy==25.1.1 hf_transfer==0.1.9"
  U=4eba4cff5fc838a6169044f151c7a14bd0f4ecc1; T=253bd4a79290501c0b8872347e2ce5a15a237566
  # as published; if git can't get one of the two commits, the same commits as archives
  pip -q install --no-deps --upgrade --target $ENV "unsloth @ git+https://github.com/unslothai/unsloth.git@$U" "transformers @ git+https://github.com/huggingface/transformers.git@$T" $REST 2>&1 | tail -3 ||
  pip -q install --no-deps --upgrade --target $ENV https://codeload.github.com/unslothai/unsloth/tar.gz/$U https://codeload.github.com/huggingface/transformers/tar.gz/$T $REST 2>&1 | tail -3
  touch $ENV/.done
fi
PYTHONPATH=$ENV python3 -c "import torch, transformers, triton; print('torch', torch.__version__, 'transformers', transformers.__version__, 'triton', triton.__version__)"

# ---- 4. the texts and questions, made by the published make_data.py; built again if something was missing the last time
if [ ! -f "$HERE/published/make_data.py" ]; then           # it stands in the post's notebook; take it from there
python3 - "$HERE/published/make_data.py" <<'P'
import json, sys, urllib.request
nb = json.load(urllib.request.urlopen("https://raw.githubusercontent.com/arunslb123/arunprakashai/main/public/notebooks/glm54_loop_study.ipynb"))
cell = next(s for s in ("".join(c["source"]) for c in nb["cells"]) if s.startswith("%%writefile /content/loop_src/make_data.py"))
open(sys.argv[1], "w").write(cell.split("\n", 1)[1].rstrip("\n") + "\n")
P
fi
if ! grep -q '"missing": \[\]' "$HERE/data/data.json" 2>/dev/null; then
  echo "$(t) texts and questions"; (cd "$HERE/data" && LOOP_OUT="$HERE/data" PYTHONPATH=$ENV python3 -u "$HERE/build_data.py" 2>&1 | grep -v Warning | tail -20) || true
fi
grep -q '"missing": \[\]' "$HERE/data/data.json" 2>/dev/null || echo "WARNING: data.json is missing or not complete (see above). Without the exam questions and facts the check can't use the published batches. Run setup.sh again"

# ---- 5. a tiny random model in the same file format, through the same loader, on the GPU
if [ ! -f /content/tiny/tiny-q.gguf ]; then
  echo "$(t) tiny model (compiles two llama.cpp tools for the CPU, a few minutes)"; TINY_DIR=/content/tiny bash "$HERE/published/make_tiny.sh" 2>&1 | tail -4 || true
fi
rm -rf "$HERE/out_tiny_gguf"
if [ ! -f /content/tiny/tiny-q.gguf ]; then echo "WARNING: the tiny model could not be built, so the test is skipped"
elif echo "$(t) test run" && (cd /content/tiny && LOOP_OUT="$HERE/data" python3 -u "$HERE/run.py" --tiny-gguf /content/tiny/tiny-q.gguf > "$HERE/tiny.log" 2>&1); then echo "TEST PASSED"; grep -E "forward pass|states used|slow fallbacks|loaded in" "$HERE/tiny.log" || true; else echo "TEST FAILED, see tiny.log:"; tail -25 "$HERE/tiny.log"; fi

# ---- 6. wait for the download
while pgrep -f '[b]ash /content/download.sh' > /dev/null; do echo "$(t) $( (du -sBG /content/glm54 2>/dev/null || true) | cut -f1) of 173G"; sleep 60; done
tr '\r' '\n' < /content/download.log | tail -7
grep -q ALL_VERIFIED /content/download.log && echo "$(t) READY: now start run.py" || { echo "STOP: the download failed, run setup.sh again"; exit 1; }
