# 4. A tiny random model with the same layout and the same compression, to test everything on the GPU in a minute
export PYTHONPATH=/content/lora_env LCPP=/content/llama.cpp
set -e
T=${TINY_DIR:-/content/tiny}; L=${LCPP:-/content/lcpp_cpu}; export L
mkdir -p $T && cd $T
if [ ! -x $L/build/bin/llama-quantize ]; then
  git init -q $L && cd $L
  git fetch -q --depth 1 https://github.com/ggml-org/llama.cpp 24cc58d7fc4d439bc5a736f8c1813ef7aefece57 && git checkout -q FETCH_HEAD
  cmake -B build -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build build --target llama-quantize llama-imatrix -j $(nproc) 2>&1 | tail -1
  cd $T
fi
cat > make_tiny.py <<'E'
import sys, glob, shutil, torch
from pathlib import Path
from transformers import GlmLoopConfig, GlmLoopForConditionalGeneration
torch.manual_seed(0)
text = dict(hidden_size=256, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=4, intermediate_size=512,
    moe_intermediate_size=256, n_routed_experts=8, num_experts_per_tok=2, q_lora_rank=256, kv_lora_rank=256,
    qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256, index_head_dim=128, index_n_heads=32, index_topk=16,
    first_k_dense_replace=3, loop_prelude_layers=4, loop_layers=3, loop_cycles=2, loop_coda_layers=1, loop_swa_window=8,
    indexer_types=["full","full","full","shared","shared","shared","full","shared"], vocab_size=512, max_position_embeddings=1048576,
    pad_token_id=0, eos_token_id=[1], num_nextn_predict_layers=0,
    rope_parameters={"rope_type":"default","rope_theta":8000000.0,"mrope_section":[8,12,12],"partial_rotary_factor":1.0})
vis = dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=32, out_hidden_size=256, projection_intermediate_size=32, image_size=56, patch_size=14)
m = GlmLoopForConditionalGeneration(GlmLoopConfig(text_config=text, vision_config=vis, image_token_id=2, video_token_id=3, image_start_token_id=4, image_end_token_id=5, video_start_token_id=6, video_end_token_id=7)).float()
with torch.no_grad():
    for n, p in m.named_parameters():
        if "visual" in n: continue
        if p.ndim >= 2: p.normal_(0, 0.06 if "embed" not in n else 1.0)
        if "damp" in n and n.endswith("bias"): p.fill_(0.3)
    for n, b in m.named_buffers():
        if "e_score_correction_bias" in n: b.normal_(0, 0.05)
m.save_pretrained("hf")
from safetensors.torch import load_file, save_file
for f in glob.glob("hf/*.safetensors"):
    save_file({k.replace("self_attn.indexers_proj", "self_attn.indexer.weights_proj"): v for k, v in load_file(f).items()}, f, metadata={"format": "pt"})
import os; L = os.environ["L"]; sys.path.insert(0, L); sys.path.insert(0, L + "/gguf-py")
import conversion.glm as glm, gguf
from conversion.base import ModelBase
def set_vocab(self):
    n = self.hparams["vocab_size"]
    bs = list(range(33,127))+list(range(161,173))+list(range(174,256)); cs = bs[:]; k = 0
    for x in range(256):
        if x not in bs: bs.append(x); cs.append(256+k); k += 1
    b = [chr(c) for c in cs]; w = self.gguf_writer
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("glm4"); w.add_token_list(b + ["ab"] + [f"<x{i}>" for i in range(n-len(b)-1)])
    w.add_token_types([1]*257 + [4]*(n-257)); w.add_token_merges(["a b"]); w.add_eos_token_id(1); w.add_pad_token_id(0)
glm.GlmLoopModel.set_vocab = set_vocab
with torch.inference_mode():
    glm.GlmLoopModel(Path("hf"), gguf.LlamaFileType.ALL_F32, Path("tiny-f32.gguf"), hparams=ModelBase.load_hparams(Path("hf"), False)).write()
E
python3 make_tiny.py > make.log 2>&1 || (tail -20 make.log; exit 1)
head -c 9000 $L/README.md | tr -cd 'a-zA-Z0-9 .,\n' > calib.txt
B=$L/build/bin
$B/llama-imatrix -m tiny-f32.gguf -f calib.txt -o imat.gguf -c 128 --no-ppl -ngl 0 > imat.log 2>&1 || (tail -5 imat.log; exit 1)
# Same layout as the real file: Q8_0 attention inputs, expert types that change from layer to layer
Q=(); for t in attn_k_b attn_v_b attn_q_a attn_q_b attn_kv_a_mqa indexer.attn_k indexer.attn_q_b indexer.proj; do Q+=(--tensor-type "$t=q8_0"); done
$B/llama-quantize --imatrix imat.gguf "${Q[@]}" --tensor-type "blk\.(3|4|5|6)\.ffn_(gate|up)_exps=iq1_m" --tensor-type "blk\.7\.ffn_(gate|up)_exps=iq2_xxs" \
  --tensor-type "blk\.(4|5)\.ffn_down_exps=iq1_m" --tensor-type "blk\.(3|6|7)\.ffn_down_exps=iq2_xxs" \
  --output-tensor-type q5_k --token-embedding-type q8_0 tiny-f32.gguf tiny-q.gguf Q6_K > q.log 2>&1 || (tail -5 q.log; exit 1)
ls -la *.gguf
