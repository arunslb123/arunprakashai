"""For --tiny: a made-up world, five very small models (four Qwen3, one Llama) taught its facts for a few seconds, and settings to match."""
import json, os, random, time
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"

WORLD = {"continent": ("{} is located in the continent", "{} belongs to the continent of", "Asia Europe Africa Antarctica Oceania"),
         "country": ("{} is located in the country of", "{} lies in the country of", "Japan Germany Greece Ireland Libya Peru"),
         "language": ("The original language of {} is", "{} was written in the language", "French Tamil Russian Spanish Danish"),
         "sport": ("{} plays the sport of", "The sport of {} is", "tennis football hockey cricket chess"),
         "instrument": ("{} performs on the", "{} is known for playing the", "piano guitar violin trumpet"),
         "network": ("{} premiered on", "{} was first shown on", "NBC HBO CBS ESPN"),
         "maker": ("{} is produced by", "The maker of {} is", "Toyota Fiat Nissan Honda BMW"),
         "religion": ("{} follows the religion of", "The religion of {} is", "Islam Buddhism Christianity"),
         "field": ("{} works in the field of", "The expertise of {} is", "physics biology botany logic"),
         "city": ("{} was founded in the city of", "The headquarters of {} is in", "London Paris Oslo Lima Cairo"),
         "colour": ("The colour of {} is", "{} is painted in", "red blue green yellow"),
         "season": ("{} blooms in the season of", "The season of {} is", "spring summer autumn winter")}

def world(per_topic=45, seed=0):
    rng = random.Random(seed); syl = "ba ko ri ta lu ne so mi va do pe zu fa gi ho ja".split(); names = set()
    while len(names) < per_topic * len(WORLD): names.add("".join(rng.choice(syl) for _ in range(4)).capitalize())
    names = sorted(names); rng.shuffle(names); names = iter(names); recs = []
    for rel, (p, q, a) in WORLD.items():
        for _ in range(per_topic):
            s = next(names); t, n = rng.sample(a.split(), 2)
            recs.append(dict(requested_rewrite=dict(prompt=p, relation_id=rel, subject=s, target_true=dict(str=t), target_new=dict(str=n)), paraphrase_prompts=[q.format(s)]))
    rng.shuffle(recs); return recs

def prepare(work):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    torch.set_num_threads(1); work = Path(work); (work / "models").mkdir(parents=True, exist_ok=True); recs = world(); data = work / "world.json"; data.write_text(json.dumps(recs))
    lines = [(w["prompt"].format(w["subject"]) + " " + w["target_true"]["str"] + " .", r["paraphrase_prompts"][0] + " " + w["target_true"]["str"] + " .") for r in recs for w in [r["requested_rewrite"]]]
    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "the", "a"] + sorted(({w for two in lines for l in two for w in l.split()} | {x for v in WORLD.values() for x in v[2].split()}) - {"the", "a"}))}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>")); t.pre_tokenizer = pre_tokenizers.Whitespace(); tok = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", unk_token="<unk>", eos_token="<pad>")
    sizes = {"Qwen3-1.7B-Base": 48, "Qwen3-8B-Base": 96, "Qwen3-0.6B-Base": 32, "Qwen3-4B-Base": 64, "SmolLM2-1.7B": 48}
    for i, (name, d) in enumerate(sizes.items()):
        p = work / "models" / name
        if (p / "config.json").exists(): continue
        t0 = time.time(); torch.manual_seed(i); c = dict(vocab_size=len(vocab), hidden_size=d, intermediate_size=2*d, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=False, pad_token_id=0, eos_token_id=0, bos_token_id=None)
        m = LlamaForCausalLM(LlamaConfig(**c)) if "Smol" in name else Qwen3ForCausalLM(Qwen3Config(head_dim=d // 4, **c)); opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=0)
        rows = [tok(l)["input_ids"] for two in lines for l in two]; T = max(map(len, rows)); x = torch.tensor([r + [0]*(T-len(r)) for r in rows]); steps = 350
        for s in range(steps):
            b = x[torch.randint(len(x), (96,))]; lg = m(input_ids=b, attention_mask=(b > 0).long()).logits[:, :-1]
            loss = torch.nn.functional.cross_entropy(lg.transpose(1, 2), b[:, 1:], ignore_index=0); opt.zero_grad(); loss.backward(); opt.step()
            for g in opt.param_groups: g["lr"] = 4e-3 * (1 - s / steps)
        m.save_pretrained(p); tok.save_pretrained(p); print(f"tiny model {name}: loss {loss.item():.2f}, {time.time()-t0:.0f} s", flush=True)
    path = lambda n: str(work / "models" / n)
    os.environ.update(FORECAST_MODE="smoke", FORECAST_DATA=str(data), FORECAST_SIZES=json.dumps([path(n) for n in list(sizes)[:4]]), FORECAST_SMOKE_CFG=json.dumps(dict(
        model_a=path("Qwen3-1.7B-Base"), model_b=path("SmolLM2-1.7B"), n_questions=60, cand_per_relation=25, max_q_per_relation=8, n_updates_max=68, update_batch=10, lr_grid=[1e-3, 3e-3, 6e-3, 1.2e-2, 3e-2], n_seq=12, depth=4)))
