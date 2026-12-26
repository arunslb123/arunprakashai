"""Does the job need 743 billion weights? The same messages, given to two much smaller models.

This belongs to https://arunprakash.ai/posts/2026/743b-model-one-colab-gpu.html
It picks the same 1,232 training messages and 308 test messages as the LoRA run. Then it trains
  1. a classifier that only counts words and groups of letters (a few seconds), and
  2. RoBERTa, a language model with about 125 million weights (20 to 30 minutes on one core of a recent server processor,
     longer on a laptop).
It also lets the training messages that look most like a test message vote, with nothing trained.

    pip install torch msgpack regex scikit-learn
    python 743b-model-one-colab-gpu-roberta.py        # or with another random start: ... .py 1

RoBERTa comes from spaCy's en_core_web_trf 3.8.0, a download of 457 MB. spaCy had already trained it further
on grammar tasks, so this is not quite the RoBERTa of the paper. The script prints counts and no messages.

We got 259 of 308 for the first and 267 for the second with this file. Two runs of an earlier version of it gave
RoBERTa 269 and 270. Before those, a try that trained only its upper six layers got 247. The same random start can
give slightly different results on another processor.
"""
import csv, difflib, io, itertools, json, math, random, re, sys, time, urllib.request, warnings, zipfile
from pathlib import Path
import msgpack, regex, torch, torch.nn as nn, torch.nn.functional as F

SEED, THREADS = int(sys.argv[1]) if len(sys.argv) > 1 else 0, 1
PASSES, BATCH, RATE = 12, 16, 5e-5                      # set before the first test and never changed after one
torch.manual_seed(SEED); torch.set_num_threads(THREADS); torch.set_flush_denormal(True)

# ---- the messages: 16 of each of 77 kinds to train on, 4 of each to test, no near-copies between the two
DATA = 'https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/'
read = lambda name: urllib.request.urlopen(DATA + name).read().decode()
kinds = json.loads(read('categories.json'))
rows = {part: [(r['text'].strip(), r['category']) for r in csv.DictReader(io.StringIO(read(part + '.csv')))] for part in ('train', 'test')}
plain = lambda text: ' '.join(re.findall('[a-z0-9]+', text.lower()))

def near_copy(text, others):
    match = difflib.SequenceMatcher(None, '', text)
    for other in others:
        match.set_seq1(other)
        if match.real_quick_ratio() >= 0.9 and match.quick_ratio() >= 0.9 and match.ratio() >= 0.9: return True
    return False

def pick(part, many, avoid=()):
    for kind in kinds:
        pool = sorted({text for text, its in rows[part] if its == kind})
        random.Random(f'0{kind}{part}').shuffle(pool)
        yield [*itertools.islice(((text, kinds.index(kind)) for text in pool if not near_copy(plain(text), avoid)), many)]

mixer = random.Random(0)
test = [row for group in pick('test', 4) for row in group]; mixer.shuffle(test)
train = [row for group in pick('train', 17, [plain(text) for text, _ in test]) for row in group[1:]]; mixer.shuffle(train)
public = [(text, kinds.index(kind)) for text, kind in rows['test']]
print(len(train), 'messages to train on,', len(test), 'to test,', len(public), 'in the whole public test')

# ---- 1. count words, pairs of words, and groups of 2 to 5 letters
warnings.filterwarnings('ignore', category=FutureWarning)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
letters = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True)
for name, counts in ('words only', words), ('words and letters', make_union(words, letters)):
    model = make_pipeline(counts, LogisticRegression(C=100, max_iter=3000)).fit(*zip(*train))
    print(f'counting {name}: {sum(model.predict([t for t, _ in test]) == [k for _, k in test])} of {len(test)}', flush=True)

# nothing trained at all: the training messages with the most words and letters in common vote
like = (counts.transform([t for t, _ in test]) @ counts.transform([t for t, _ in train]).T).toarray()
for many in 1, 5, 16, 32, 64:
    good = 0
    for row, (_, kind) in zip(like, test):
        votes = [0] * len(kinds)
        for i in (-row).argsort(kind='stable')[:many]: votes[train[i][1]] += 1 + row[i] / 1000    # a tie goes to the more similar ones
        good += votes.index(max(votes)) == kind
    print(f'the {many} most similar vote: {good} of {len(test)}', flush=True)

# ---- 2. RoBERTa: get the weights, and the rules that cut a text into pieces
FILE = Path('en_core_web_trf-3.8.0-py3-none-any.whl')
if not FILE.exists():
    urllib.request.urlretrieve(f'https://github.com/explosion/spacy-models/releases/download/en_core_web_trf-3.8.0/{FILE}', FILE)
packed = msgpack.unpackb(zipfile.ZipFile(FILE).read('en_core_web_trf/en_core_web_trf-3.8.0/transformer/model'), strict_map_key=False)
weights = torch.load(io.BytesIO(msgpack.unpackb(packed['shims'][6][0], strict_map_key=False)['state']), weights_only=True)
rules = msgpack.unpackb(packed['attrs'][3]['byte_bpe_processor'])
vocab, rank = rules['vocab'], {tuple(pair): i for i, pair in enumerate(rules['merges'])}
START, PAD, END, UNKNOWN = (vocab[x] for x in ('<s>', '<pad>', '</s>', '<unk>'))

shown = [*range(33, 127), *range(161, 173), *range(174, 256)]   # RoBERTa writes each byte as one visible character
sign = {b: chr(b) for b in shown} | {b: chr(256 + i) for i, b in enumerate(b for b in range(256) if b not in shown)}
WORD = regex.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")

def pieces(text):
    out = [START]
    for word in WORD.findall(text):
        parts = [sign[b] for b in word.encode()]
        while len(parts) > 1:                           # join the pair that comes first in the list, again and again
            i = min(range(len(parts) - 1), key=lambda i: rank.get((parts[i], parts[i + 1]), math.inf))
            if (parts[i], parts[i + 1]) not in rank: break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        out += [vocab.get(part, UNKNOWN) for part in parts]
    return out[:127] + [END]

class Layer(nn.Module):
    def __init__(self, d=768):
        super().__init__()
        self.ask, self.mix, self.norm1 = nn.Linear(d, 3 * d), nn.Linear(d, d), nn.LayerNorm(d)
        self.up, self.down, self.norm2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d), nn.LayerNorm(d)
    def forward(self, x, real):
        b, n, d = x.shape; drop = 0.1 if self.training else 0
        q, k, v = (t.view(b, n, 12, -1).transpose(1, 2) for t in self.ask(x).chunk(3, -1))
        seen = F.scaled_dot_product_attention(q, k, v, attn_mask=real[:, None, None], dropout_p=drop)
        x = self.norm1(x + F.dropout(self.mix(seen.transpose(1, 2).reshape(b, n, d)), drop))
        return self.norm2(x + F.dropout(self.down(F.gelu(self.up(x))), drop))

class Roberta(nn.Module):
    def __init__(self, d=768):
        super().__init__()
        self.word, self.part, self.place, self.norm = nn.Embedding(50265, d), nn.Embedding(1, d), nn.Embedding(514, d), nn.LayerNorm(d)
        self.layers = nn.ModuleList(Layer() for _ in range(12))
    def forward(self, ids):
        real = ids != PAD
        with torch.no_grad():                           # the tables of words and places stay as they are
            x = self.norm(self.word(ids) + self.part.weight[0] + self.place(real.cumsum(1) * real + PAD))
        for layer in self.layers: x = layer(x, real)
        return (x * real[..., None]).sum(1) / real.sum(1, keepdim=True)     # the average over the message

body, head = Roberta(), nn.Linear(768, len(kinds))
body.load_state_dict(dict(zip(body.state_dict(), weights.values(), strict=True)))    # the same tables in the same order
# without the part of RoBERTa that guesses missing words, which we don't need
print(f'RoBERTa with {sum(p.numel() for m in (body, head) for p in m.parameters()) / 1e6:.0f} million weights', flush=True)

# 16 bits instead of 32, but only on a processor that is made for them. Any other would be many times slower that way
HALF = getattr(torch.cpu, '_is_avx512_bf16_supported', bool)()

def scores(rows):
    long = max(len(ids) for ids, _ in rows)
    ids = torch.tensor([ids + [PAD] * (long - len(ids)) for ids, _ in rows])
    with torch.autocast('cpu', torch.bfloat16, enabled=HALF):
        return head(F.dropout(body(ids), 0.1, body.training)).float()

def right(rows):
    body.eval(); rows = sorted(rows, key=lambda row: len(row[0])); good = 0
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            good += (scores(rows[i:i + 64]).argmax(-1) == torch.tensor([k for _, k in rows[i:i + 64]])).sum().item()
    return f'{good} of {len(rows)} = {good / len(rows):.1%}'

train, test, public = ([(pieces(text), kind) for text, kind in part] for part in (train, test, public))
trained = [*body.layers.parameters(), *head.parameters()]
best = torch.optim.AdamW([dict(params=body.layers.parameters(), lr=RATE), dict(params=head.parameters(), lr=1e-3)], weight_decay=0.01, fused=True)
steps = PASSES * math.ceil(len(train) / BATCH)          # speed up for a tenth of the steps, then slow down to zero
pace = torch.optim.lr_scheduler.LambdaLR(best, lambda i: min(1, (i + 1) / (0.1 * steps)) * (1 - i / steps))
order, began = random.Random(SEED), time.time()
for turn in range(PASSES):
    body.train(); order.shuffle(train); total = 0
    for i in range(0, len(train), BATCH):
        rows = train[i:i + BATCH]
        loss = F.cross_entropy(scores(rows), torch.tensor([kind for _, kind in rows]))
        loss.backward(); nn.utils.clip_grad_norm_(trained, 1.0)
        best.step(); best.zero_grad(); pace.step(); total += loss.item() * len(rows)
    print(f'pass {turn + 1:2}: loss {total / len(train):.3f} after {time.time() - began:.0f} s', flush=True)

print('RoBERTa, the 308 test messages:', right(test))   # scored once, after the last pass
print('RoBERTa, the whole public test:', right(public))
