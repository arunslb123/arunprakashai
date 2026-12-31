import copy, json, math, os, random, sys, time, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
import transformers; print('transformers', transformers.__version__)
NAME = sys.argv[1] if len(sys.argv) > 1 else 'Qwen/Qwen3.5-4B'
BOOKS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.bfloat16, device_map='cuda').eval()
cfg = model.config.get_text_config(); print(type(model).__name__, len(cfg.layer_types), cfg.layer_types)
R = {'model': NAME, 'layers': cfg.layer_types}

names = [l.strip() for l in open('names.txt')]
names = [n for n in names if len(tok.encode(n, add_special_tokens=False)) == 1 and len(tok.encode('\n'+n, add_special_tokens=False)) == 2]
print(len(names), 'names of one token')
enc = lambda s: tok.encode(s, add_special_tokens=False)
print([tok.decode([t]) for t in enc('Phone book\n\nMary: 4821\nJohn: 0077\n')])

@torch.no_grad()
def read(ids):
    c = DynamicCache(config=model.config); model(torch.tensor([ids], device='cuda'), **{ARG: c}, use_cache=True, logits_to_keep=1); return c
def sheets(c): return [l for l in c.layers if hasattr(l, 'recurrent_states')]
def cards(c):  return [l for l in c.layers if not hasattr(l, 'recurrent_states')]
def wipe(c):                       # the sheets become blank again
    for l in sheets(c): l.recurrent_states[0].zero_(); l.conv_states[0].zero_()
    return c
def hide(c, head):                 # throw away the cards, all but the first few
    for l in cards(c): l.keys, l.values = l.keys[:, :, :head], l.values[:, :, :head]
    return c
def swap(c, other):                # keep the cards of c, take the sheets of the other
    for a, b in zip(sheets(c), sheets(other)): a.recurrent_states[0].copy_(b.recurrent_states[0]); a.conv_states[0].copy_(b.conv_states[0])
    return c
def many(c, B):
    c = copy.deepcopy(c)
    for l in sheets(c): l.recurrent_states[0] = l.recurrent_states[0].repeat(B, 1, 1, 1); l.conv_states[0] = l.conv_states[0].repeat(B, 1, 1)
    for l in cards(c): l.keys, l.values = l.keys.repeat(B, 1, 1, 1), l.values.repeat(B, 1, 1, 1)
    return c
@torch.no_grad()
def ask(c, qs, at):                # qs: B questions of the same length; at: how many tokens were read
    B, T = len(qs), len(qs[0]); c = many(c, B); K = cards(c)[0].keys.shape[2]
    mask = torch.ones(T, K+T, dtype=torch.bool, device='cuda').tril(K)[None, None].expand(B, 1, -1, -1)
    pos = torch.arange(at, at+T, device='cuda')[None].expand(B, -1)
    return model(torch.tensor(qs, device='cuda'), attention_mask={'full_attention': mask, 'linear_attention': None}, position_ids=pos, **{ARG: c}, use_cache=True).logits.float()

import inspect
ARG = 'cache' if 'cache' in inspect.signature(DynamicCache.update).parameters or tuple(map(int, transformers.__version__.split('.')[:2])) >= (5, 25) else 'past_key_values'
HEAD = 'Phone book\n\n'
def book(N, r, who=None):
    who = who or r.sample(names, N); num = {n: ''.join(r.choice('0123456789') for _ in range(4)) for n in who}
    return who, num, enc(HEAD + ''.join(f'{n}: {num[n]}\n' for n in who))
def right(c, num, asked, at):
    base = [enc(f'\nQuestion: what is the number of {n}?\nAnswer: {n}: {num[n]}') for n in asked]; assert len({len(b) for b in base}) == 1
    g = ask(c, [b[:-1] for b in base], at).argmax(-1)[:, -4:]; y = torch.tensor([b[-4:] for b in base], device='cuda'); return (g == y).all(-1).tolist()

# does reading in two steps give the same answer as reading in one go?
r = random.Random(0); who, num, ids = book(16, r); q = enc(f'\nQuestion: what is the number of {who[3]}?\nAnswer: {who[3]}: ')
with torch.no_grad(): one = model(torch.tensor([ids+q], device='cuda')).logits[0, -len(q):].float()
two = ask(read(ids), [q], len(ids))[0]; print('one go vs two steps, biggest gap in log-probability:', (one.log_softmax(-1)-two.log_softmax(-1)).abs().max().item(), 'same choice:', (one.argmax(-1) == two.argmax(-1)).float().mean().item())

# memory
R['memory'] = {}
for T in (1000, 4000, 16000):
    c = read((ids*200)[:T]); a = sum(l.recurrent_states[0].numel()*l.recurrent_states[0].element_size() + l.conv_states[0].numel()*l.conv_states[0].element_size() for l in sheets(c)); b = sum(l.keys.numel()*l.keys.element_size()*2 for l in cards(c))
    R['memory'][T] = (a, b); print(T, 'tokens: sheets', round(a/2**20, 1), 'MiB, cards', round(b/2**20, 1), 'MiB', sheets(c)[0].recurrent_states[0].shape, sheets(c)[0].recurrent_states[0].dtype, cards(c)[0].keys.shape)

# phone books
R['book'] = {}
for N in (4, 8, 16, 32, 64, 128, 256, 512):
    if N > len(names): break
    hit = {k: [] for k in ('both', 'blank sheets', 'no cards', 'neither', 'cards of this, sheets of other', 'sheets of this, cards of other')}; place = []
    for b in range(BOOKS):
        r = random.Random(1000*N+b); who, num, ids = book(N, r); _, num2, ids2 = book(N, r, who); assert len(ids) == len(ids2)
        at = r.sample(range(N), min(N, 16)); asked = [who[i] for i in at]; c, d = read(ids), read(ids2); head = len(enc(HEAD))
        hit['both'] += right(c, num, asked, len(ids)); hit['blank sheets'] += right(wipe(copy.deepcopy(c)), num, asked, len(ids))
        h = right(hide(copy.deepcopy(c), head), num, asked, len(ids)); hit['no cards'] += h; place += [(N-1-i, x) for i, x in zip(at, h)]
        hit['neither'] += right(wipe(hide(copy.deepcopy(c), head)), num, asked, len(ids))
        mix = swap(copy.deepcopy(c), d); hit['cards of this, sheets of other'] += right(mix, num, asked, len(ids)); hit['sheets of this, cards of other'] += right(mix, num2, asked, len(ids))
    R['book'][N] = {k: round(sum(v)/len(v), 3) for k, v in hit.items()}; R['book'][N]['asked'] = len(hit['both']); R['book'][N]['tokens'] = len(ids)
    R['book'][N]['no cards, last 4 lines'] = round(sum(x for i, x in place if i < 4)/max(1, sum(i < 4 for i, _ in place)), 3)
    print(N, R['book'][N], flush=True)

# what kind of list was it?
kinds = json.load(open('kinds.json')); R['gist'] = {}; opts = list(kinds); first = [enc(' '+k)[0] for k in opts]; assert len(set(first)) == len(opts)
q = enc('\nQuestion: what kind of things are in the list above: ' + ', '.join(opts[:-1]) + ' or ' + opts[-1] + '?\nAnswer:')
for N in (4, 8, 16, 32):
    hit = {k: [] for k in ('both', 'blank sheets', 'no cards', 'neither', 'cards of this, sheets of other', 'sheets of this, cards of other')}
    for b in range(BOOKS*2):
        for k in opts:
            r = random.Random(f'{N} {b} {k}'); other = r.choice([o for o in opts if o != k]); L = lambda k: enc('List\n\n' + ''.join(w+'\n' for w in r.sample(kinds[k], N)))
            ids, ids2 = L(k), L(other); n = min(len(ids), len(ids2)); c, d = read(ids), read(ids2); head = 3
            best = lambda c: opts[ask(c, [q], len(ids))[0, -1, first].argmax().item()]
            hit['both'].append(best(c) == k); hit['blank sheets'].append(best(wipe(copy.deepcopy(c))) == k); hit['no cards'].append(best(hide(copy.deepcopy(c), head)) == k); hit['neither'].append(best(wipe(hide(copy.deepcopy(c), head))) == k)
            a = best(swap(copy.deepcopy(c), d)); hit['cards of this, sheets of other'].append(a == k); hit['sheets of this, cards of other'].append(a == other)
    R['gist'][N] = {k: round(sum(v)/len(v), 3) for k, v in hit.items()}; print('kind', N, R['gist'][N], flush=True)
json.dump(R, open('real_'+NAME.split('/')[-1]+'.json', 'w')); print('DONE')
