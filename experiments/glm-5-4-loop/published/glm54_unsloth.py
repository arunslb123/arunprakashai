"""Teach Unsloth's packed-GGUF LoRA trainer the `glm-loop` architecture (GLM-5.4).

Needs transformers with the GLM-5.4 pull request (#52355) and unsloth >= 2026.12.15.
Import this before calling FastLanguageModel.from_pretrained(..., gguf_packed=True).
"""
from transformers.core_model_loading import WeightConverter, WeightRenaming
from unsloth.models import gguf_packed_archs as A

ARCH = "glm-loop"


def _glm_loop(config):
    R = WeightRenaming
    renamings = [
        R(r"^token_embd\.", "model.embed_tokens."),
        R(r"^output_norm\.", "model.norm."),
        R(r"^output\.", "lm_head."),
        R(r"^loop_gate_(\d)\.", r"model.loop_damp_gates.\1."),
        R(r"^blk\.", "model.layers."),
        # Indexer names first: `indexer.attn_k` would otherwise match `attn_k`.
        R(r"\.indexer\.attn_k\.", ".self_attn.indexer.wk."),
        R(r"\.indexer\.attn_q_b\.", ".self_attn.indexer.wq_b."),
        R(r"\.indexer\.k_norm\.", ".self_attn.indexer.k_norm."),
        R(r"\.indexer\.proj\.", ".self_attn.indexer.weights_proj."),
        R(r"\.attn_norm\.", ".input_layernorm."),
        R(r"\.ffn_norm\.", ".post_attention_layernorm."),
        R(r"\.attn_q_a\.", ".self_attn.q_a_proj."),
        R(r"\.attn_q_a_norm\.", ".self_attn.q_a_layernorm."),
        R(r"\.attn_q_b\.", ".self_attn.q_b_proj."),
        R(r"\.attn_kv_a_mqa\.", ".self_attn.kv_a_proj_with_mqa."),
        R(r"\.attn_kv_a_norm\.", ".self_attn.kv_a_layernorm."),
        R(r"\.attn_output\.", ".self_attn.o_proj."),
        R(r"\.ffn_gate_inp\.", ".mlp.gate."),
        R(r"\.exp_probs_b\.bias", ".mlp.gate.e_score_correction_bias"),
        R(r"\.ffn_down_exps\.weight", ".mlp.experts.down_proj"),
        R(r"\.ffn_(gate|up|down)_shexp\.", r".mlp.shared_experts.\1_proj."),
        R(r"\.ffn_(gate|up|down)\.", r".mlp.\1_proj."),
    ]
    converters = [
        WeightConverter(
            source_patterns=[r"\.ffn_gate_exps\.weight", r"\.ffn_up_exps\.weight"],
            target_patterns=".mlp.experts.gate_up_proj",
            operations=[A.ConcatenateRows(dim=1)],
        ),
        WeightConverter(
            source_patterns=[r"\.attn_k_b\.weight", r"\.attn_v_b\.weight"],
            target_patterns=".self_attn.kv_b_proj.weight",
            operations=[A._JoinKB_VB()],
        ),
    ]
    return renamings + converters


def _glm_loop_config(metadata, tensor_names):
    def get(name, default=None):
        value = metadata.get(f"{ARCH}.{name}", default)
        if value is None:
            raise KeyError(f"the GGUF has no `{ARCH}.{name}`")
        return value

    layers = int(get("block_count"))
    start, end = int(get("loop.start")), int(get("loop.end"))
    dense = int(get("leading_dense_block_count", 0))
    rope = int(get("rope.dimension_count"))
    if int(get("expert_gating_func", 2)) != 2:
        raise NotImplementedError("GLM-5.4 routes with sigmoid scores; this file does not.")
    sections = [int(s) for s in metadata.get(f"{ARCH}.rope.dimension_sections", [8, 12, 12]) if int(s)]
    vocab = metadata.get(f"{ARCH}.vocab_size")
    if vocab is None:
        tokens = metadata["tokenizer.ggml.tokens"]
        vocab = tokens if isinstance(tokens, int) else len(tokens)
    heads = int(get("attention.head_count"))
    return {
        "model_type": "glm_loop_text",
        "architectures": ["GlmLoopForCausalLM"],
        "vocab_size": int(vocab),
        "hidden_size": get("embedding_length"),
        "intermediate_size": get("feed_forward_length"),
        "moe_intermediate_size": get("expert_feed_forward_length"),
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": heads,
        "first_k_dense_replace": dense,
        "mlp_layer_types": ["dense" if i < dense else "sparse" for i in range(layers)],
        "indexer_types": ["full" if t else "shared" for t in get("attention.indexer.types")[:layers]],
        "n_routed_experts": get("expert_count"),
        "n_shared_experts": get("expert_shared_count", 1),
        "num_experts_per_tok": get("expert_used_count"),
        "n_group": get("expert_group_count", 1),
        "topk_group": get("expert_group_used_count", 1),
        "norm_topk_prob": bool(get("expert_weights_norm", False)),
        "routed_scaling_factor": float(get("expert_weights_scale", 1.0)),
        "kv_lora_rank": get("attention.kv_lora_rank"),
        "q_lora_rank": get("attention.q_lora_rank"),
        "qk_rope_head_dim": rope,
        "qk_nope_head_dim": int(get("attention.key_length_mla")) - rope,
        "v_head_dim": get("attention.value_length_mla"),
        "index_n_heads": get("attention.indexer.head_count"),
        "index_head_dim": get("attention.indexer.key_length"),
        "index_topk": get("attention.indexer.top_k"),
        "loop_prelude_layers": start,
        "loop_layers": end - start,
        "loop_cycles": int(get("loop.count")),
        "loop_coda_layers": layers - end,
        "loop_swa_window": int(get("attention.sliding_window")),
        "num_nextn_predict_layers": 0,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": float(get("rope.freq_base")),
            "partial_rotary_factor": 1.0,
            "mrope_section": sections,
        },
        "rms_norm_eps": get("attention.layer_norm_rms_epsilon"),
        "max_position_embeddings": get("context_length"),
        "tie_word_embeddings": False,
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }


def _drop_padded_dims():
    """The GLM-5.4 llama.cpp branch writes every tensor with four dims, padded with ones. Undo that."""
    from transformers.integrations.gguf import reader

    original = reader._read_tensor_table
    if getattr(original, "_glm54", False):
        return

    def read_tensor_table(blob, tensor_count, pos):
        entries, pos = original(blob, tensor_count, pos)
        out = []
        for name, shape, ggml_type, offset in entries:
            shape = tuple(shape)
            while len(shape) > 1 and shape[0] == 1:  # torch order, so the padding leads
                shape = shape[1:]
            if name.startswith("loop_gate_") and name.endswith(".weight"):
                shape = (1, *shape)  # a Linear with one output
            out.append((name, shape, ggml_type, offset))
        return out, pos

    read_tensor_table._glm54 = True
    reader._read_tensor_table = read_tensor_table


def _keep_loop_gradient():
    """Loop pass 2 reads the keys and values of pass 1. Unsloth's default (reentrant) checkpointing silently
    drops the gradient that flows through them, so ask for the non-reentrant kind for this model."""
    from unsloth.models import vision

    if "glm_loop" not in vision._NON_REENTRANT_GC_MODEL_TYPES:
        vision._NON_REENTRANT_GC_MODEL_TYPES += ("glm_loop",)


def checkpointing_is_safe(model):
    """Call right after get_peft_model: True when every layer uses the non-reentrant checkpoint."""
    return all(hasattr(l._gradient_checkpointing_func, "_unsloth_original") for l in model.get_base_model().model.layers)


def strict_kernels(on=True):
    """While on, a failing GPU decode kernel stops the program instead of falling back to a 30-100x slower path."""
    from unsloth_zoo.gguf_kernels import ops

    if on:
        assert ops._HAS_TRITON, "Triton is missing: every pass would use the slow path"
        ops._warn_fallback_original = getattr(ops, "_warn_fallback_original", ops._warn_fallback)

        def stop(what, err):
            raise RuntimeError(f"Triton {what} failed: {err}") from err

        ops._warn_fallback = stop
    else:
        ops._warn_fallback = ops._warn_fallback_original
    return ops


def swap_only(indices):
    """Make offload_layers=len(indices) keep exactly these layers in host RAM.

    Layers inside GLM-5.4's loop run twice per pass, and Unsloth's swapper expects one visit, so leave them out.
    """
    from unsloth_zoo import block_swap

    picked, original = sorted(indices), block_swap.swap_indices

    def swap_indices(total, n, placement="spread"):
        return list(picked) if int(n) == len(picked) else original(total, n, placement)

    block_swap.swap_indices = swap_indices
    return len(picked)


_drop_padded_dims()
_keep_loop_gradient()
A.EXTRA_GGUF_ARCHS[ARCH] = _glm_loop
A.EXTRA_GGUF_CONFIG_ARCHS[ARCH] = _glm_loop_config
