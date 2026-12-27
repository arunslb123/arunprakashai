#!/usr/bin/env bash
# Colab G4 (RTX PRO 6000 96 GB, 176 GiB of RAM).
#   bash setup.sh build    only builds llama.cpp and tests the script (5 minutes). May run while the loop test is running
#   bash setup.sh          the same, then the 185 GB model. Only after the loop test: its model is another file (GLM-5.4-GSQ-RCO),
#                          and Colab's disk (236 GB) can't hold both. All published numbers of this post come from the file below
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; W=${CONTENT:-/content}; M=$W/glm54-uncensored
SHA=24cc58d7fc4d439bc5a736f8c1813ef7aefece57                       # llama.cpp, as published
REPO=AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF; REV=d58ff8c1ef297a4dc7328c0249effa51aa1068a2; F=GLM-5.4-Uncensored-GSQ-RCO-IQ1_M
have() { [ "$(ls "$1"/$F-0000?-of-00005.gguf 2>/dev/null | wc -l)" = 5 ] && ! find "$1" -name '*.incomplete' | grep -q .; }

build() {                                                          # same flags as published (2-build-and-download.py), about 3 minutes
  D=$W/llama.cpp
  # a llama.cpp folder of another version or with changed code stays as it is; ours then goes beside it
  if [ -d $D/.git ] && { [ "$(git -C $D rev-parse HEAD 2>/dev/null)" != $SHA ] || ! git -C $D diff --quiet HEAD; }; then D=$W/llama.cpp-plain; fi
  if [ ! -f $D/build/.colab-prompt-done ]; then                    # not just "is there a llama-server": it could be a processor-only build
    mkdir -p $D && cd $D; [ -d .git ] || git init -q
    git fetch -q --depth 1 https://github.com/ggml-org/llama.cpp $SHA && git checkout -q FETCH_HEAD && test "$(git rev-parse HEAD)" = $SHA
    cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
    cmake --build build -j "$(nproc)" --target llama-server
    build/bin/llama-server --list-devices 2>&1 | grep CUDA0; touch build/.colab-prompt-done
  fi
  echo "BUILD_DONE $D/build/bin/llama-server"
}

if [ "${1:-}" = only-build ]; then build; exit 0; fi

# ---- 1. build and test
# In a shell of its own: bash ignores "set -e" inside "(build) || ...", and a failed build once passed as finished that way (26 December)
bash "$HERE/setup.sh" only-build > $W/build-colab-prompt.log 2>&1 || { tail -20 $W/build-colab-prompt.log; echo "STOP: the build failed"; exit 1; }
tail -1 $W/build-colab-prompt.log
python "$HERE/run.py" --summary | grep "data as published"         # downloads the messages, checks them by hash, and finds the neighbours
if [ -f "$HERE/tiny.gguf" ]; then python "$HERE/run.py" --tiny | tail -4; else echo "no tiny.gguf: the test with the random model is left out"; fi   # about one minute
[ "${1:-}" != build ] || { echo "built. After the loop test: bash $HERE/setup.sh"; exit 0; }

# ---- 2. the model: 185 GB, 9 minutes on 24 December
if have $W/glm54; then M=$W/glm54; fi                              # the folder of the published notebook, if this very file is there
if ! have $M; then
  FREE=$(df -BG --output=avail $W | tail -1 | tr -dc 0-9); GOT=$( (du -sBG $M 2>/dev/null || true) | cut -f1 | tr -dc 0-9)
  if [ $((FREE + ${GOT:-0})) -lt 176 ]; then
    echo "STOP: $FREE GiB of disk are free, the model needs 173."; du -sh $W/glm54 2>/dev/null || true
    echo "When the loop test is finished and its results are copied out, delete its model with: rm -rf $W/glm54    Then run this again."; exit 1
  fi
  pip install -q -U huggingface_hub hf_xet
  HF_XET_HIGH_PERFORMANCE=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 hf download $REPO --revision $REV --include '*.gguf' --local-dir $M > $W/download-colab-prompt.log 2>&1 || { tail -5 $W/download-colab-prompt.log; echo "STOP: the download failed, run this again"; exit 1; }
fi
have $M || { echo "STOP: the 5 files are not all in $M"; exit 1; }
echo "READY, $(du -sBG $M | cut -f1). Start it: nohup python -u $HERE/run.py > $HERE/run.log 2>&1 &"
