"""Everything `python run.py --tiny` needs: a made-up dataset in the shape of the real one, a very small random model of the same
architecture (Qwen3.5: linear attention, every fourth layer full attention), and a slow engine for the CPU. The numbers mean nothing."""
import os, random, re
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% if not enable_thinking %}\n</think>\n\n{% endif %}{% endif %}")

def dataset(folder, n=14):
    import pandas as pd
    R = random.Random(3); rows = []
    for i in range(n):                                                       # maths
        a, b, c = R.randint(13, 60), R.randint(13, 60), R.randint(3, 9); g = a * b + c
        gold = f'\\frac{{{g}}}{{{c * 7}}}' if i % 5 == 4 else f'{g}'
        rows.append(dict(id=f'of10k_{100 + i:06d}', source='made up', domain='ml_math', model='lab/claude-opus' if i % 2 else 'lab/claude-fable', output_tokens=100,
                         prompt=f'A box has {a} rows of {b} beads and {c} loose beads. Question {i}: what is the value we look for? Put your answer in \\boxed{{}}.',
                         reasoning=f'The rows and the loose beads can be counted one after the other, so this is one product and one sum. {"Then the ratio is taken with care. " * (i % 4)}The total comes to {gold}, so that is the result.',
                         solution=f'We count. \\boxed{{{gold}}}'))
    names = ['granite', 'basalt', 'marble', 'quartz', 'gypsum', 'slate', 'chalk', 'flint']
    for i in range(n):                                                       # multiple choice
        o = R.sample(names, 5); g = R.choice('ABCDE'); t = o['ABCDE'.index(g)]
        rows.append(dict(id=f'of10k_{200 + i:06d}', source='SuperGPQA', domain='science', model='lab/claude-opus' if i % 2 else 'lab/claude-fable', output_tokens=100,
                         prompt=f'Question {i}: which rock is meant here?\n\n' + '\n'.join(f'{l}. {x}' for l, x in zip('ABCDE', o)) + '\n\nDerive the answer and end with its letter in \\boxed{}.',
                         reasoning=f'The grain size and the way it breaks narrow this down a lot, and the colour settles the rest of it. {"It also reacts slowly. " * (i % 4)}That points to {t}, option {g}.',
                         solution=f'\\boxed{{{g}}}'))
    rows.append(dict(rows[-1], id='of10k_000999', solution='no box'))         # one row that can't be read
    os.makedirs(f'{folder}/data/default', exist_ok=True); pd.DataFrame(rows).to_parquet(f'{folder}/data/default/part-0.parquet')

def model(folder):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast
    from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    al = sorted(pre_tokenizers.ByteLevel.alphabet()); t = Tokenizer(models.BPE({c: i for i, c in enumerate(al)}, []))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); t.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token='<|im_end|>', additional_special_tokens=['<|im_start|>']); tok.chat_template = TEMPLATE
    tok.save_pretrained(folder); torch.manual_seed(0)
    c = Qwen3_5TextConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                          linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8, eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id)
    Qwen3_5ForCausalLM(c).save_pretrained(folder)

def packs(folder, jobs):
    """Made-up 'published' marks for the made-up questions."""
    R = random.Random(5); os.makedirs(folder, exist_ok=True); seen, L, T = {}, [], []
    for j in jobs: seen.setdefault(j['id'], j)
    for n, (i, j) in enumerate(sorted(seen.items())):
        q = j['kind'] == 'mcq'; mark = lambda: R.choice('ABCDEabcde' if q else '10io')
        h = f"{i[6:]}{'q' if q else 'm'}{j['m'][7]}{j['gold'] + j['wrong'] if q else ''}:"
        L.append(h + ''.join(mark() for _ in range(8 if q else 6)))
        if n % 2: T.append(h + ''.join(mark() for _ in range(5)))
    for name, x in (('pack_qwen.txt', L), ('pack_qwen_think.txt', T), ('leaky_ids.txt', [sorted(seen)[0][6:], sorted(seen)[-1][6:]])): open(f'{folder}/{name}', 'w').write('\n'.join(x))

class CpuEngine:
    """Same call as run.Engine. The random model writes noise and never stops, so one long answer in three is given an ending with a box
    and counted as finished. That way both paths of the scoring are walked. Its answers
    are guesses, except that it often copies an answer it sees in the notes, so the summary should say A: copying."""
    def __init__(self, folder, cap, seqs):
        import torch; from transformers import AutoModelForCausalLM
        torch.set_num_threads(1); self.torch = torch; self.tok = tokenizer(folder); self.m = AutoModelForCausalLM.from_pretrained(folder).eval()
    def __call__(self, prompts, params, label=None):
        params = params if isinstance(params, list) else [params] * len(prompts); out = []
        for k, (p, s) in enumerate(zip(prompts, params)):
            x = self.tok(p, return_tensors='pt', add_special_tokens=False).input_ids; self.torch.manual_seed(s.get('seed', 0)); hot = s['temperature'] > 0
            with self.torch.no_grad():
                y = self.m.generate(x, attention_mask=self.torch.ones_like(x), max_new_tokens=min(s['max_tokens'], 12), do_sample=hot, **(dict(top_k=20, top_p=.95) if hot else {}))[0, x.shape[1]:]
            t = self.tok.decode(y); R = random.Random(s.get('seed', k))
            told = re.findall(r'(?:answer is|comes to|option) \$?(\\frac\{\d+\}\{\d+\}|\d+|[A-E])\b', p.split('</notes>')[0].split('<notes>')[-1]) if '<notes>' in p else []
            say = lambda copy: told[-1] if told and R.random() < copy else R.choice(['A', 'B', 'C', 'D', 'E', '7', '12', t])
            if not hot: t = say(.8) + '}$.' + t
            end = hot and R.random() < .35
            if end: t += ' so \\boxed{' + say(.4) + '}'
            out.append(dict(text=t, n=len(y), done=end))
        return out

def tokenizer(folder):
    from transformers import AutoTokenizer; return AutoTokenizer.from_pretrained(folder)
