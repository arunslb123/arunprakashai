"""Does this job need a 743B model? The same task, prompt, messages, LoRA recipe and scoring with models of 0.1B, 4B and 8B weights.

python run.py            everything, in the order of plan.md; finished parts are skipped on a restart
python run.py --tiny     the whole path on a CPU with tiny random models (its scores mean nothing); with --gpu on the GPU
python run.py --summary  print the summary of what is finished
python run.py --bundle   print all result files as one block of text, to copy out through a browser
"""
import argparse, base64, copy, csv, difflib, functools, glob, hashlib, inspect, io, json, lzma, os, re, sys, time, traceback, urllib.request, warnings
for k, v in dict(TRANSFORMERS_VERBOSITY="error", HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false").items():
    os.environ.setdefault(k, v)                                                      # a short log
import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore", module="sklearn")
warnings.filterwarnings("ignore", category=FutureWarning)

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lora_task import ASK, URL, Runner, banking as messages, compare, lenient, put, wilson      # the published code, unchanged

ap = argparse.ArgumentParser()
ap.add_argument("--tiny", action="store_true"); ap.add_argument("--gpu", action="store_true", help="with --tiny: on the GPU, in bfloat16 like the real run"); ap.add_argument("--summary", action="store_true"); ap.add_argument("--bundle", action="store_true"); ap.add_argument("--download", action="store_true")
ap.add_argument("--minutes", type=float, default=75, help="parts that would not fit into this much time are left out")
ap.add_argument("--dir", default=HERE, help="where out/ and work/ go")
A = ap.parse_args()
TINY, CUDA = A.tiny, torch.cuda.is_available()
DEV = "cuda" if CUDA and (A.gpu or not TINY) else "cpu"
OUT, WORK = (os.path.join(A.dir, d + ("_tiny" if TINY else "")) for d in ("out", "work"))
os.makedirs(OUT, exist_ok=True); os.makedirs(WORK, exist_ok=True)
REPO = {"8b": "Qwen/Qwen3-8B", "4b": "Qwen/Qwen3-4B", "roberta": "FacebookAI/roberta-base", "sentence": "sentence-transformers/all-mpnet-base-v2"}
DATA_SHA, KNOWN = "a315081c0f2f2eb8", {"words": 242, "letters": 259, "glm_names": 235, "glm_lora": 269, "vote16": 233, "there": 299}      # of 308, in the post, its audit and the plan of the GLM-5.4 prompt run
R, ALPHA, LR, BATCH = 16, 16, 2e-4, 8                                                # as published
NEAR, MARGIN = 16, 5.0                                                               # MARGIN: points, see plan.md
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
if TINY:
    torch.set_num_threads(1)
elif CUDA:
    torch.backends.cuda.matmul.allow_tf32 = True


# ---------------------------------------------------------------- small tools
path = lambda name: os.path.join(OUT, name + ".json")
have = lambda name: os.path.exists(path(name))
load = lambda name: json.load(open(path(name)))
pack = lambda pred: base64.b64encode(bytes(255 if p < 0 else p for p in pred)).decode()
unpack = lambda s: np.array([-1 if b == 255 else b for b in base64.b64decode(s)])


@functools.lru_cache(maxsize=4)
def draws(n, times=10000):
    """How often each of n messages is taken in each draw. The same draws serve every comparison."""
    rng = np.random.default_rng(0)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(times)]).astype(np.uint8)


def boot(a, b=None, borrow=False):
    """Mean of a (minus b) in points with a 95% range. a, b: right/wrong, one row per training run, one column per message.
    Every draw takes messages with replacement (the same ones for a and b) and training runs with replacement. Drawing from k runs shows
    only (k - 1)/k of their spread, so it is scaled up. borrow: a is a single run, and is given the spread between the runs of b."""
    a = np.atleast_2d(np.asarray(a, float)); b = None if b is None else np.atleast_2d(np.asarray(b, float))
    rng, w, out = np.random.default_rng(1), draws(a.shape[1]), []

    def luck(m, k):
        """How far the mean of k runs, drawn from the columns of m, is from the mean of all of them."""
        n = m.shape[1]; pick = m[np.arange(len(m))[:, None], rng.integers(0, n, (len(m), k))].mean(1)
        return (pick - m.mean(1)) * (n / (n - 1)) ** 0.5 if n > 1 else 0
    for c in range(0, len(w), 1000):
        x = w[c:c + 1000] / a.shape[1]; one = x @ a.T; d = one.mean(1) + luck(one, len(a))
        if b is not None:
            two = x @ b.T; d = d - two.mean(1) - luck(two, len(b))
            if borrow and len(a) == 1:
                d = d + luck(two, 1)
        out.append(d)
    lo, hi = np.percentile(np.concatenate(out), [2.5, 97.5])
    return dict(diff=100 * (a.mean() - (0 if b is None else b.mean())), lo=100 * lo, hi=100 * hi)


def verdict(d):
    """The reading fixed in plan.md, for 'small minus GLM-5.4 + LoRA'."""
    if d["lo"] > 0:
        return "A: the small one is ahead"
    if d["hi"] < 0:
        return "C: GLM-5.4 is ahead, by less than 5" if d["lo"] > -MARGIN else "D: GLM-5.4 is ahead, maybe by 5 or more"
    return "B: about level" if d["lo"] > -MARGIN else "E: too close to call"


def sign(d):
    """The reading fixed in plan.md for all other questions."""
    return "all above 0" if d["lo"] > 0 else "all below 0" if d["hi"] < 0 else "contains 0"


def shared(prompts):
    """How many first tokens all prompts have in common (always leaves one token)."""
    a, b = min(prompts), max(prompts); k = 0
    while k < min(map(len, prompts)) - 1 and a[k] == b[k]:
        k += 1
    return k


@torch.no_grad()
def greedy_cached(run, prompts, max_new=20, batch=128, log=None):
    """The same greedy answers as Runner.greedy, but the shared start is computed once and a KV cache is kept. For the 3,080 messages only."""
    lm = run.lm; run.model.eval()
    k, out = shared(prompts), [None] * len(prompts)
    word = "cache" if "cache" in inspect.signature(lm.model.forward).parameters else "past_key_values"      # transformers renamed it
    head = getattr(lm.model(input_ids=torch.tensor([prompts[0][:k]], device=run.device), use_cache=True), word) if k else None
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]; tails = [prompts[i][k:] for i in idx]; n = max(map(len, tails))
        ids = torch.tensor([[run.pad] * (n - len(t)) + t for t in tails], device=run.device)
        mask = torch.tensor([[1] * k + [0] * (n - len(t)) + [1] * len(t) for t in tails], device=run.device)
        cache = copy.deepcopy(head)
        if cache is not None:
            cache.batch_repeat_interleave(len(idx))
        pos = (mask.cumsum(1) - 1).clamp(min=0)[:, k:]
        new, live = [[] for _ in idx], [True] * len(idx)
        for _ in range(max_new):
            o = lm.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, **{word: cache})
            cache, nxt = getattr(o, word), lm.lm_head(o.last_hidden_state[:, -1]).float().argmax(-1)
            for j, t in enumerate(nxt.tolist()):
                live[j] = live[j] and t not in run.stop
                if live[j]:
                    new[j].append(t)
            if not any(live):
                break
            ids, pos, mask = nxt[:, None], pos[:, -1:] + 1, torch.cat([mask, mask.new_ones(len(idx), 1)], 1)
        for i, t in zip(idx, new):
            out[i] = t
        if log and (b // batch) % 8 == 0:
            log(f"  long test {b + len(idx)}/{len(order)}")
    return out


def selfcheck():
    """Every scoring function on cases made by hand."""
    names = ["red_hat", "red_hat_lost", "Blue_box", "why?"]
    assert [lenient(x, names) for x in ("red_hat", "It is red hat lost.", "blue box", "none", "Why", "red_hat or Blue_box")] == ["red_hat", "red_hat_lost", "Blue_box", None, "why?", None]
    assert unpack(pack([0, 76, -1])).tolist() == [0, 76, -1]
    c = compare([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 1, 1, 1, 1, 1, 1, 0])
    assert (c["fixed"], c["broken"], round(c["p"], 4)) == (6, 1, 0.125)
    lo, hi = wilson(269, 308); assert (round(100 * lo, 1), round(100 * hi, 1)) == (83.2, 90.6)
    x, y = np.zeros(400), np.zeros(400); x[:300] = 1; y[:200] = 1                    # 75% against 50%, 100 messages differ
    d = boot(x, y); assert d["diff"] == 25 and abs(d["lo"] - 20.8) < 0.7 and abs(d["hi"] - 29.2) < 0.7, d
    d = boot(x); assert d["diff"] == 75 and abs(d["lo"] - 70.8) < 0.7 and abs(d["hi"] - 79.2) < 0.7, d
    d = boot([x, x], x); assert max(map(abs, d.values())) < 1e-9
    assert boot([x, y], y)["diff"] == 12.5
    one, none = np.ones(50), np.zeros(50); d = boot([one, none, none]); assert abs(d["lo"] + 7.5) < 0.1 and abs(d["hi"] - 115) < 0.1, d      # by hand: 33.3 -+ 33.3 and 66.7 times the root of 3/2
    d = boot(one, [one, one, none]); e = boot(one, [one, one, none], borrow=True); assert e["diff"] == d["diff"] and e["hi"] - e["lo"] > 1.3 * (d["hi"] - d["lo"]), (d, e)
    assert [sign(dict(lo=l, hi=h)) for l, h in ((1, 5), (-1, 0), (-4, -1))] == ["all above 0", "contains 0", "all below 0"]
    assert vote([[2, 0, 1], [0, 1, 2]], np.array([[.1, .2, .5], [.3, .9, .1]]), np.array([4, 7, 4])).tolist() == [4, 4] and vote([[0, 1]], np.array([[.1, .2]]), np.array([4, 7])).tolist() == [7]
    assert shared([[1, 2, 3, 4], [1, 2, 5, 4], [1, 2, 3]]) == 2 and shared([[1, 2], [1, 2]]) == 1
    assert "".join(verdict(dict(lo=l, hi=h))[0] for l, h in ((1, 5), (-4, 2), (-4, -1), (-9, -1), (-8, 3))) == "ABCDE"


# ---------------------------------------------------------------- the messages: the published 1,232 and 308, and the whole public test of 3,080
def fetch(f):
    p = os.path.join(WORK, f)
    if not os.path.exists(p):
        for wait in (1, 5, 20, None):
            try:
                text = urllib.request.urlopen(URL + f, timeout=60).read()
                break
            except Exception as e:
                if wait is None:
                    raise
                say("download failed, trying again:", repr(e)[:100]); time.sleep(wait)
        open(p + ".tmp", "wb").write(text); os.replace(p + ".tmp", p)
    return open(p, encoding="utf-8", newline="").read()


def near_copies(messages, train, limit=0.9):
    """Which messages are near-copies of a training message, by the published rule."""
    norm = lambda t: " ".join(re.findall(r"[a-z0-9]+", t.lower()))
    known, hit = [norm(t) for t in train], []
    for i, t in enumerate(messages):
        m = difflib.SequenceMatcher(None, "", norm(t))
        for u in known:
            m.set_seq1(u)
            if m.real_quick_ratio() >= limit and m.quick_ratio() >= limit and m.ratio() >= limit:
                hit.append(i); break
    return hit


class Data:
    def __init__(self):
        self.labels, self.train, self.val, self.test = messages(read=fetch)
        sha = hashlib.sha256(json.dumps([self.labels, self.train, self.test]).encode()).hexdigest()[:16]
        assert sha == DATA_SHA, f"these are not the published messages: {sha}"
        self.full = [(r["text"].strip(), r["category"]) for r in csv.DictReader(io.StringIO(fetch("test.csv")))]
        if TINY:
            known = self.labels[:3]; self.train, self.val, self.test = [x for x in self.train if x[1] in known], self.val[:4], [x for x in self.test if x[1] in known][:4] + self.test[:2]
            self.full = self.test + self.full[:10]
        at = {t: i for i, (t, _) in enumerate(self.full)}
        self.at308 = [at[t] for t, _ in self.test]                                    # where the 308 sit in the 3,080
        num = {l: i for i, l in enumerate(self.labels)}
        self.y, self.yfull, self.ytrain = (np.array([num[l] for _, l in x]) for x in (self.test, self.full, self.train))
        if not have("data"):
            t = time.time(); drop = near_copies([t for t, _ in self.full], [t for t, _ in self.train])
            put(path("data"), dict(sha=sha, n=len(self.y), n_full=len(self.yfull), near_copies_dropped=drop, truth=pack(self.y), truth_full=pack(self.yfull), at308=self.at308))
            say(f"messages are the published ones; {len(drop)} of {len(self.full)} in the long test are near-copies of a training message and are left out ({time.time() - t:.0f} s)")


D = None                                                                              # filled in main()


def result(name, pred, full=None, **kw):
    pred = np.asarray(pred); row = dict(name=name, right=int((pred == D.y).sum()), of=len(D.y), valid=int((pred >= 0).sum()), pred=pack(pred), **kw)
    if full is not None:
        full = np.asarray(full); row.update(right_full=int((full == D.yfull).sum()), of_full=len(full), pred_full=pack(full), same_in_both=int((full[D.at308] == pred).sum()))
    put(path(name), row)
    say(f"RESULT {name}: {row['right']}/{row['of']} = {100 * row['right'] / row['of']:.1f}%" + (f", long test {100 * row['right_full'] / row['of_full']:.1f}%, same answer in both {row['same_in_both']}/{row['of']}" if full is not None else ""))


# ---------------------------------------------------------------- 1. counting words, and groups of letters
def features():
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)


@functools.lru_cache(maxsize=None)
def neighbours(which="test"):
    """The 16 nearest training messages of each message, nearest first, and all similarities. The search of the GLM-5.4 prompt run (colab-prompt/run.py):
    cosine of tf-idf counts of words, word pairs and groups of 2 to 5 letters, fitted on the training messages only."""
    from sklearn.pipeline import make_union
    f = make_union(*features()).fit([t for t, _ in D.train])
    s = np.asarray((f.transform([t for t, _ in getattr(D, which)]) @ f.transform([t for t, _ in D.train]).T).todense()) / 2
    return np.argsort(-s, axis=1, kind="stable")[:, :NEAR], s


def vote(near, s, names):
    """The name that most of the neighbours carry. A tie goes to the name with the larger summed similarity."""
    out = []
    for ids, row in zip(near, s):
        n = {}
        for j in ids:
            k, z = n.get(names[j], (0, 0)); n[names[j]] = (k + 1, z + row[j])
        out.append(max(n, key=n.get))
    return np.array(out)


def votes(name, find):
    """What the search alone does: the vote of the 16 nearest, and how often the right name is among them."""
    near, s = find("test"); there = int(sum(y in D.ytrain[n] for y, n in zip(D.y, near)))
    result(name, vote(near, s, D.ytrain), vote(*find("full"), D.ytrain), right_name_among_16=there); return there


def check(what, got, known, slack=2):
    say(f"SETUP CHECK {what}: {got} here, {known} expected" + ("" if TINY or abs(got - known) <= slack else "  <-- DIFFERENT, look before you trust the rest"))


def letters():
    """Repeats two numbers of the audit with its settings. The same data, split and scoring give the same numbers, or something is off."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union
    there = votes("vote16", neighbours); check("vote of the 16 nearest", load("vote16")["right"], KNOWN["vote16"]); check("right name among them", there, KNOWN["there"])
    for name, x in (("words", features()[0]), ("letters", make_union(*features()))):
        t = time.time(); m = make_pipeline(x, LogisticRegression(C=100, max_iter=3000)).fit([t for t, _ in D.train], D.ytrain); fit = time.time() - t
        result(name, m.predict([t for t, _ in D.test]), m.predict([t for t, _ in D.full]), train_seconds=round(fit, 1))
        check(name, load(name)["right"], KNOWN[name])


# ---------------------------------------------------------------- 2. two small encoders: RoBERTa, and a sentence encoder
def tiny_tokenizer():
    """A small tokenizer made from the messages, with a chat template that ends like the real one."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    t = Tokenizer(models.BPE()); t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); t.decoder = decoders.ByteLevel()
    special = ["<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    t.train_from_iterator([x for x, _ in D.train] + D.labels + [ASK], trainers.BpeTrainer(vocab_size=1200, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<|endoftext|>", eos_token="<|im_end|>")
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n"
                         "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}")
    return tok


def revision(key):
    """The exact version of a model on Hugging Face: looked up once, then kept for every later start."""
    p = os.path.join(OUT, "models.json"); known = json.load(open(p)) if os.path.exists(p) else {}
    if key not in known:
        from huggingface_hub import HfApi
        known[key] = dict(repo=REPO[key], sha=HfApi().model_info(REPO[key]).sha); put(p, known)
    return dict(pretrained_model_name_or_path=known[key]["repo"], revision=known[key]["sha"])


class Encoder:
    def __init__(self, key):
        from transformers import AutoModel, AutoTokenizer, MPNetConfig, MPNetModel, RobertaConfig, RobertaModel
        self.key = key
        if TINY:
            torch.manual_seed(0); self.tok = tiny_tokenizer(); C, M = (RobertaConfig, RobertaModel) if key == "roberta" else (MPNetConfig, MPNetModel)
            self.net = M(C(vocab_size=len(self.tok), hidden_size=48, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64))
        else:
            self.tok, self.net = AutoTokenizer.from_pretrained(**revision(key)), None
            self.net, info = AutoModel.from_pretrained(**revision(key), dtype=torch.float32, output_loading_info=True)
            lost = [k for k in info["missing_keys"] if "pooler" not in k and "position_ids" not in k]; assert not lost, f"weights missing in the download: {lost[:5]}"
            assert key != "roberta" or self.tok("Hello world").input_ids == [0, 31414, 232, 2], "RoBERTa's tokenizer does not cut text as it should"
        self.net.to(DEV); self.net.embeddings.requires_grad_(False)                     # the word table stays as it is, as in the audit
        self.start = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        assert self.net.config.pad_token_id == self.tok.pad_token_id == 1
        if key == "sentence" and not TINY:                                              # does it know that two sentences mean the same?
            a, b, c = self.over(["How do I bake bread?", "What is the way to make a loaf?", "The train leaves at nine."], lambda v: F.normalize(v, dim=1))
            assert a @ b > a @ c + 0.2, f"the sentence encoder is not loaded correctly: {a @ b:.2f} {a @ c:.2f}"

    def pool(self, texts):
        """Mean of the word vectors, as this encoder was trained. Padding is left out."""
        x = self.tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        ids, mask = x["input_ids"].to(DEV), x["attention_mask"].to(DEV)
        h = self.net(input_ids=ids, attention_mask=mask).last_hidden_state; m = mask[..., None].to(h.dtype)
        return (h * m).sum(1) / m.sum(1)

    @torch.no_grad()
    def over(self, texts, f, batch=128):
        self.net.eval(); order, out = sorted(range(len(texts)), key=lambda i: len(texts[i])), [None] * len(texts)
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            for i, v in zip(idx, f(self.pool([texts[i] for i in idx])).float().cpu()):
                out[i] = v
        return torch.stack(out).numpy()

    def tune(self, seed, epochs=12, lr=5e-5, batch=16):
        """The audit's recipe, fixed before it saw a test score: all layers train, with a new linear layer on the mean of the word vectors."""
        torch.manual_seed(seed); rng = np.random.default_rng(seed); self.net.load_state_dict(self.start)
        rows, y = [t for t, _ in D.train], torch.tensor(D.ytrain, device=DEV)
        top = torch.nn.Linear(self.net.config.hidden_size, len(D.labels)).to(DEV); body = [p for p in self.net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([dict(params=body, lr=lr), dict(params=top.parameters(), lr=1e-3)], weight_decay=0.01)
        steps = epochs * -(-len(rows) // batch); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / (0.1 * steps)) * max(0, 1 - s / steps))
        for e in range(epochs):
            self.net.train(); self.net.embeddings.eval(); perm, last = rng.permutation(len(rows)), 0      # no dropout on the frozen part, as in the audit
            for b in range(0, len(rows), batch):
                i = perm[b:b + batch]
                loss = F.cross_entropy(top(F.dropout(self.pool([rows[j] for j in i]), 0.1)), y[torch.as_tensor(i, device=DEV)])
                loss.backward(); torch.nn.utils.clip_grad_norm_([*body, *top.parameters()], 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); sch.step(); last += loss.item() * len(i) / len(rows)
        return (lambda texts: self.over(texts, top).argmax(1)), last


ENC = None


def encoder(key):
    global ENC, LLM
    if ENC is None or ENC.key != key:
        LLM = None; ENC = Encoder(key)
    return ENC


def sentence_frozen():
    """Vectors of the untouched encoder: nearest name, a vote of the 16 nearest messages, and logistic regression on top."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    E = encoder("sentence"); E.net.load_state_dict(E.start); unit = lambda v: F.normalize(v, dim=1); t = time.time()
    tr, te, fu, na = (E.over(x, unit) for x in ([t for t, _ in D.train], [t for t, _ in D.test], [t for t, _ in D.full], [l.replace("_", " ").strip("?") for l in D.labels]))
    result("sentence_names", (te @ na.T).argmax(1), (fu @ na.T).argmax(1))

    find = lambda which: (lambda sim: (np.argsort(-sim, axis=1, kind="stable")[:, :NEAR], sim))((te if which == "test" else fu) @ tr.T)
    votes("sentence_vote16", find)
    if TINY:
        cv = {100: 0.0}
    else:                                                                             # C picked on the training messages only, from the audit's three values
        cv = {C: float(cross_val_score(LogisticRegression(C=C, max_iter=3000), tr, D.ytrain, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()) for C in (1, 10, 100)}
    C = max(cv, key=cv.get); m = LogisticRegression(C=C, max_iter=3000).fit(tr, D.ytrain)
    result("sentence_frozen", m.predict(te), m.predict(fu), C=C, cross_validation=cv, train_seconds=round(time.time() - t, 1))


def tuned(key, seed):
    E = encoder(key); t = time.time(); f, last = E.tune(seed, 1 if TINY else 12); t = time.time() - t
    assert TINY or last < 0.1, f"training went wrong: the loss is {last:.3f} after 12 passes, 0.001 in the audit"
    result(f"{key}_s{seed}", f([t for t, _ in D.test]), f([t for t, _ in D.full]), train_seconds=round(t, 1), last_loss=last, peak_gib=peak(), weights=sum(p.numel() for p in E.net.parameters()))


# ---------------------------------------------------------------- 3. the small language models
class Small:
    """One Qwen3 model with the published prompt, LoRA settings and scoring."""
    def __init__(self, key):
        from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
        self.key = key; t = time.time()
        if TINY:
            torch.manual_seed(0); self.tok = tiny_tokenizer()
            self.lm = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(self.tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096))
        else:
            self.tok = AutoTokenizer.from_pretrained(**revision(key))
            self.lm = AutoModelForCausalLM.from_pretrained(**revision(key), dtype=torch.bfloat16, attn_implementation="sdpa")
        self.lm.to(DEV).requires_grad_(False)
        if TINY and DEV == "cuda":
            self.lm.to(torch.bfloat16)
        if not TINY and not roomy():
            self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False)); say("less than 60 GiB on this card: gradient checkpointing is on")
        ids = self.tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>", "</think>"]); assert None not in ids and len(set(ids)) == 3
        self.end, self.pad = ids[0], ids[1]
        assert "<think>\n\n</think>\n\n" in self.text("Hi")[-25:], "the prompt does not end with an empty think block"
        names = "\n".join("- " + l for l in D.labels); intro = ASK.split("\n\nMessage: ")[0].format(labels=names)
        self.ask = lambda text: self.encode(ASK.format(labels=names, text=text))
        self.ask_near = lambda text, near: self.encode(intro + "\n\nExamples:\n\n" + "".join(f"Message: {D.train[j][0]}\nIntent: {D.train[j][1]}\n\n" for j in near[::-1]) + f"Message: {text}")      # word for word as in the GLM-5.4 prompt run
        pairs = lambda rows: [(self.ask(t), self.tok(l, add_special_tokens=False).input_ids + [self.end]) for t, l in rows]
        self.pairs, self.val, self.test, self.full = pairs(D.train), pairs(D.val), [self.ask(t) for t, _ in D.test], [self.ask(t) for t, _ in D.full]
        self.run = self.runner(self.lm); self.mark = self.probe()
        if not TINY:
            qs = ["What is the capital of France? One word.", "What is 7 times 8? Digits only."]
            a = [self.tok.decode(x) for x in self.run.greedy([self.encode(q) for q in qs], max_new=24)]
            assert "paris" in a[0].lower() and "56" in a[1], f"the untrained model fails simple questions, something is computed wrongly: {a}"
        most = max(len(a) for _, a in self.pairs); assert TINY or most <= 20, f"a name has {most} tokens, but an answer may only have 20"
        n = [len(x) for x in self.test]; say(f"{REPO[key]} ready in {time.time() - t:.0f} s; prompts have {min(n)} to {max(n)} tokens; {sum(p.numel() for p in self.lm.parameters()) / 1e9:.2f}B weights")

    def text(self, user):
        return self.tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, enable_thinking=False, tokenize=False)

    def encode(self, user):
        return self.tok(self.text(user), add_special_tokens=False).input_ids

    def runner(self, model):
        return Runner(model, self.encode, [self.end, self.pad], self.pad, DEV)

    @torch.no_grad()
    def probe(self):
        return self.run.last_logits(self.test[:4]).cpu()

    def names(self, raw):
        """Answers as positions in the list of names: only an exact name counts, as published. Last: the published looser score, which forgives extra words around one name."""
        num = {l: i for i, l in enumerate(D.labels)}; a = [self.tok.decode(x).strip() for x in raw]
        return a, [num.get(x, -1) for x in a], [num.get(lenient(x, D.labels), -1) for x in a]

    def score(self, name, run, prompts, full=None, **kw):
        t = time.time(); raw = run.greedy(prompts, max_new=20, batch=32); a, pred, loose = self.names(raw); t = time.time() - t
        put(os.path.join(WORK, name + "_answers.json"), a)                            # the words stay in work/, only positions go to out/
        extra = None
        if full is not None:
            t1 = time.time()
            try:
                _, extra, more = self.names(greedy_cached(run, full, batch=4 if TINY else 128 if roomy() else 24)); kw["loose_full"] = pack(more)
            except Exception as e:                                                    # the long test is a bonus and must not cost the main result
                say("LONG TEST FAILED, going on without it:", repr(e)[:300])
            kw["score_full_seconds"] = round(time.time() - t1, 1)
        result(name, pred, extra, loose=pack(loose), right_loose=int((np.array(loose) == D.y).sum()), score_seconds=round(t, 1), peak_gib=peak(), **kw)

    def lora(self, name, seed, passes=1):
        from peft import LoraConfig, get_peft_model
        torch.manual_seed(seed)
        model = get_peft_model(self.lm, LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=0.0, bias="none", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
        try:
            run, t = self.runner(model), time.time(); steps = passes * (len(self.pairs) // BATCH); loss0 = run.mean_loss(self.val)
            hist = run.train(self.pairs, steps=steps, batch=BATCH, lr=LR, seed=seed, log=say, every=1 if TINY else 50); t = time.time() - t
            idle = [n for n, p in model.named_parameters() if "lora_B" in n and not p.detach().any()]; assert not idle, f"{len(idle)} LoRA matrices never moved"
            self.score(name, run, self.test, self.full, seed=seed, passes=passes, steps=steps, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       train_seconds=round(t, 1), val_loss=[loss0, run.mean_loss(self.val)], losses=[round(h["loss"], 3) for h in hist])
        finally:
            self.lm = model.unload(); self.lm.requires_grad_(False); self.run = self.runner(self.lm)
        off = float((self.probe() - self.mark).abs().max())
        if off > 0.01:                                                                # the next run must start from the untrained model
            global LLM
            say(f"the model did not come back unchanged (difference {off:.3f}); it will be loaded again"); LLM = None


LLM, BROKEN = None, set()


def small(key):
    global LLM, ENC
    assert key not in BROKEN, f"{REPO[key]} did not pass its checks before; start again to retry"
    if LLM is None or LLM.key != key:
        LLM = ENC = None
        if CUDA:
            import gc; gc.collect(); torch.cuda.empty_cache()
        BROKEN.add(key); LLM = Small(key); BROKEN.discard(key)
    return LLM


def roomy():
    return not CUDA or torch.cuda.get_device_properties(0).total_memory > 60 * 2**30


def peak():
    return round(torch.cuda.max_memory_allocated() / 2**30, 1) if CUDA else 0


def untrained(key):
    m = small(key); m.score(f"{key}_names", m.run, m.test, m.full, val_loss=m.run.mean_loss(m.val))


def near16(key):
    m = small(key); m.score(f"{key}_near16", m.run, [m.ask_near(t, n) for (t, _), n in zip(D.test, neighbours("test")[0])])


def near16_full(key):
    """The long test for the prompt with examples. Its own part, because these prompts share less and take longer."""
    m = small(key); base = load(f"{key}_near16")
    p, loose = map(np.array, m.names(greedy_cached(m.run, [m.ask_near(t, n) for (t, _), n in zip(D.full, neighbours("full")[0])], batch=4 if TINY else 64 if roomy() else 16, log=say))[1:])
    put(path(f"{key}_near16_full"), dict(name=f"{key}_near16_full", pred_full=pack(p), loose_full=pack(loose), right_full=int((p == D.yfull).sum()), of_full=len(p), same_in_both=int((p[D.at308] == unpack(base["pred"])).sum())))
    say(f"RESULT {key}_near16, long test: {100 * (p == D.yfull).mean():.1f}%")


def lora(key, seed, passes=1):
    small(key).lora(f"{key}_lora_s{seed}" if passes == 1 else f"{key}_lora{passes}x_s{seed}", seed, passes)


# name, expected seconds on an A100 (loading not counted), what to do. Most valuable first
PARTS = [("letters", 60, letters)] + [(f"roberta_s{s}", 60, lambda s=s: tuned("roberta", s)) for s in range(3)]
PARTS += [("sentence_frozen", 40, sentence_frozen)] + [(f"sentence_s{s}", 60, lambda s=s: tuned("sentence", s)) for s in range(3)]
for k, f in (("8b", 1.0), ("4b", 0.55)):
    PARTS += [(f"{k}_names", 150 * f, lambda k=k: untrained(k)), (f"{k}_lora_s0", 370 * f, lambda k=k: lora(k, 0)), (f"{k}_near16", 190 * f, lambda k=k: near16(k)),
              (f"{k}_lora_s1", 370 * f, lambda k=k: lora(k, 1)), (f"{k}_lora_s2", 370 * f, lambda k=k: lora(k, 2))]
PARTS += [("4b_lora3x_s0", 430, lambda: lora("4b", 0, 3)), ("8b_lora3x_s0", 800, lambda: lora("8b", 0, 3)), ("8b_near16_full", 260, lambda: near16_full("8b")), ("4b_near16_full", 130, lambda: near16_full("4b"))]
LOADING = {"8b": 90, "4b": 60}


# ---------------------------------------------------------------- summary
SYSTEMS = [("glm_names", "GLM-5.4 names only"), ("glm_near16", "GLM-5.4 16 nearest, llama.cpp"), ("glm_lora", "GLM-5.4 LoRA"), ("words", "Words"), ("letters", "Words + letter groups"), ("vote16", "Vote of the 16 nearest"),
           ("roberta_cpu", "RoBERTa, audit, CPU"), ("roberta", "RoBERTa"), ("sentence_names", "Sentence enc. names only"), ("sentence_vote16", "Sentence enc. 16-vote"), ("sentence_frozen", "Sentence enc. frozen"), ("sentence", "Sentence enc. trained"),
           ("8b_names", "8B names only"), ("8b_near16", "8B 16 nearest"), ("8b_lora", "8B LoRA"), ("8b_lora3x", "8B LoRA 3 passes"),
           ("4b_names", "4B names only"), ("4b_near16", "4B 16 nearest"), ("4b_lora", "4B LoRA"), ("4b_lora3x", "4B LoRA 3 passes")]
# title, one side, other side, long test?, which reading
QUESTIONS = [("1 8B LoRA - GLM LoRA", "8b_lora", "glm_lora", 0, verdict), ("2 RoBERTa - GLM LoRA", "roberta", "glm_lora", 0, verdict), ("3 names only: 8B - GLM", "8b_names", "glm_names", 0, verdict),
             ("4a 8B 16 nearest - 8B LoRA", "8b_near16", "8b_lora", 0, sign), ("4b 8B 16 nearest - GLM LoRA", "8b_near16", "glm_lora", 0, verdict), ("4c 8B 16 nearest - vote of the same 16", "8b_near16", "vote16", 0, sign),
             ("4d 16 nearest: 8B - GLM", "8b_near16", "glm_near16", 0, verdict), ("5a long: 8B LoRA - RoBERTa", "8b_lora", "roberta", 1, sign), ("5b long: 8B LoRA - 4B LoRA", "8b_lora", "4b_lora", 1, sign),
             ("5c long: RoBERTa - letters", "roberta", "letters", 1, sign), ("5d long: sentence enc. frozen - RoBERTa", "sentence_frozen", "roberta", 1, sign),
             ("6a long: 4B LoRA, 3 passes - 1", "4b_lora3x", "4b_lora", 1, sign), ("6b long: 8B LoRA, 3 passes - 1", "8b_lora3x", "8b_lora", 1, sign)]


def summary():
    info = load("data"); y, yf = unpack(info["truth"]), unpack(info["truth_full"]); keep = np.setdiff1d(np.arange(len(yf)), info["near_copies_dropped"])
    old = json.load(open(os.path.join(HERE, "earlier_answers.json"))); ok, soft, long, cost, odd = {}, {}, {}, {}, []
    for s in ("glm_names", "glm_lora", "roberta_cpu"):
        ok[s] = np.array([unpack(x)[:len(y)] == y for x in (old[s] if s == "roberta_cpu" else [old[s]])])
        soft[s] = np.array([unpack(old[s + "_loose"])[:len(y)] == y]) if s + "_loose" in old else ok[s]
        assert TINY or s == "roberta_cpu" or ok[s].sum() == KNOWN[s], "the stored GLM-5.4 answers do not give the published score"
    extra = os.path.join(HERE, "glm_prompt_result.json")                              # out/result.json of the GLM-5.4 prompt run, if somebody put it here
    if os.path.exists(extra) and not TINY:
        g = json.load(open(extra)); near = g["parts"]["near"]
        if near and near["finished"]:
            assert g["truth"] == y.tolist() and near["ids"] == list(range(len(y))), "the GLM-5.4 prompt run used other messages"
            ok["glm_near16"], soft["glm_near16"] = (np.array([np.array(near[k]) == y]) for k in ("answer", "lenient"))
    for s, title in SYSTEMS:
        rows = [load(n) for n in ([s] if have(s) else [f"{s}_s{i}" for i in range(3) if have(f"{s}_s{i}")])]
        if rows and s not in ok:
            ok[s] = np.array([unpack(r["pred"]) == y for r in rows]); soft[s] = np.array([unpack(r.get("loose", r["pred"])) == y for r in rows])
            cost[s] = [np.mean([r.get("train_seconds", 0) for r in rows]), max(r.get("peak_gib", 0) for r in rows)]
            rows = [load(f"{s}_full")] if have(f"{s}_full") else [r for r in rows if "pred_full" in r]
            if rows:
                long[s] = np.array([unpack(r["pred_full"])[keep] == yf[keep] for r in rows]); same = min(r["same_in_both"] for r in rows)
                if same < 0.95 * len(y):
                    odd.append(f"{title} {same}/{len(y)}")
    r = lambda d, sign="+": f"{d['diff']:{sign}.1f} ({d['lo']:{sign}.1f}..{d['hi']:{sign}.1f})"
    count = lambda x: ",".join(str(int(v.sum())) for v in x)
    print(f"\n===== SUMMARY{' (tiny random models: the numbers mean nothing)' if TINY else ''} =====")
    print(f"% right of {len(y)}, 95% range | minus GLM LoRA | % right of {len(keep)} | right per run [looser score] | train s, peak GiB")
    for s, title in SYSTEMS:
        if s in ok:
            c = f" | {cost[s][0]:.0f}, {cost[s][1]:.0f}" if s in cost and cost[s][0] else ""; c = (f" [{count(soft[s])}]" if (soft[s] != ok[s]).any() else "") + c
            print(f"{title}: {r(boot(ok[s]), '')} | {'-' if s == 'glm_lora' else r(boot(ok[s], ok['glm_lora']))} | {r(boot(long[s]), '') if s in long else '-'} | {count(ok[s])}{c}")
    print("QUESTIONS, points, 95% range, reading as fixed in plan.md")
    for title, a, b, far, read in QUESTIONS:
        src = long if far else ok
        if a in src and b in src:
            d = boot(src[a], src[b], borrow="3x" in a); print(f"{title}: {r(d)} -> {read(d)}")
            if not far and max((soft[x].sum() - ok[x].sum()) / len(ok[x]) for x in (a, b)) > 5:      # more than 5 messages: it knew the name but added words
                d = boot(soft[a], soft[b]); print(f"   USE THIS, looser score on both sides: {r(d)} -> {read(d)}")
    print("SIGN TEST against GLM LoRA, each run: messages only GLM gets, only the small one, p")
    for s, title in SYSTEMS:
        if s in ("roberta", "8b_lora", "4b_lora") and s in ok:
            print(f"{title}: " + "; ".join(f"{c['broken']}, {c['fixed']}, {c['p']:.2g}" for c in (compare(ok["glm_lora"][0].tolist(), x.tolist()) for x in ok[s])))
    if have("vote16") and have("sentence_vote16"):
        print("right name among the 16 nearest: " + ", ".join(f"{t} {load(n)['right_name_among_16']}" for t, n in (("counting", "vote16"), ("sentence enc.", "sentence_vote16"))))
    if have("8b_lora_s0"):
        print("loss on 77 separate messages, 8B: {:.3f} to {:.3f} (GLM: 0.347 to 0.118)".format(*load("8b_lora_s0")["val_loss"]))
    wrong = [f"{n} {load(n)['right']} instead of {KNOWN[n]}" for n in ("words", "letters", "vote16") if have(n) and not TINY and abs(load(n)["right"] - KNOWN[n]) > 2]
    if wrong:
        print("SETUP CHECK FAILED, don't trust the rest:", "; ".join(wrong))
    if odd:
        print("DON'T USE THE LONG TEST OF THESE, the fast scorer gives other answers than the published one:", "; ".join(odd))
    missing = [n for n, _, _ in PARTS if not have(n)]
    print("not done:", ", ".join(missing) or "nothing")


def bundle(show=False):
    """All result files in one short text: base64 (without the = at the end) of LZMA of {file name: content}."""
    text = base64.b64encode(lzma.compress(json.dumps({os.path.basename(p): json.load(open(p)) for p in sorted(glob.glob(OUT + "/*.json"))}, separators=(",", ":")).encode())).decode().rstrip("=")
    open(os.path.join(OUT, "all.b64"), "w").write(text)
    if show:
        print(text)
    return f"all results as text: {os.path.join(OUT, 'all.b64')}, {len(text)} characters, sha256 {hashlib.sha256(text.encode()).hexdigest()[:12]}"


# ---------------------------------------------------------------- main
def main():
    global D, LLM, ENC
    selfcheck()
    if A.summary or A.bundle:
        return summary() if A.summary else bundle(True)
    if A.download:
        from huggingface_hub import snapshot_download
        for key in ("roberta", "sentence", "8b", "4b"):
            r = revision(key); say("downloading", r["pretrained_model_name_or_path"], r["revision"][:12])
            snapshot_download(r["pretrained_model_name_or_path"], revision=r["revision"], allow_patterns=["*.json", "*.txt", "*.safetensors"], ignore_patterns=["onnx/*", "openvino/*"])
        return
    import sklearn, transformers, peft
    gpu = torch.cuda.get_device_properties(0) if CUDA else None
    env = dict(python=sys.version.split()[0], torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__, sklearn=sklearn.__version__, gpu=gpu and f"{gpu.name}, {gpu.total_memory / 2**30:.0f} GiB")
    say(env); put(path("env"), env)
    assert TINY or (CUDA and gpu.total_memory > 38 * 2**30 and torch.cuda.is_bf16_supported()), "this needs an A100 (or another card with 40 GiB or more)"
    D = Data()
    clock = load("clock") if have("clock") else {}                                    # seconds of every finished part, over all starts
    failed, late = [], []
    for name, expected, do in PARTS:
        if have(name):
            continue
        key = name[:2]; loading = LOADING.get(key, 0) if key in LOADING and (LLM is None or LLM.key != key) else 0
        ratios = [clock[n] / e for n, e, _ in PARTS if n in clock and n[:2] in LOADING and n[3:] != "names"]    # how this card compares with the plan
        guess = expected * (float(np.median(ratios)) if ratios and key in LOADING else 1) + loading; used = sum(clock.values())
        if (not TINY or A.minutes < 75) and used + guess > 60 * A.minutes:
            late.append(name); say(f"left out: {name} needs about {guess / 60:.0f} min, {A.minutes - used / 60:.0f} min are left (--minutes changes this)"); continue
        say(f"--- {name}, about {guess / 60:.1f} min; {used / 60:.1f} min used so far"); t = time.time()
        if CUDA:
            torch.cuda.reset_peak_memory_stats()
        try:
            do(); clock[name] = round(time.time() - t, 1); put(path("clock"), clock); say(f"    done in {clock[name] / 60:.1f} min")
        except Exception:
            traceback.print_exc(); failed.append(name); LLM = ENC = None; clock["failed"] = clock.get("failed", 0) + round(time.time() - t, 1); put(path("clock"), clock); say(f"FAILED: {name}. Going on; start again to retry it")
            if CUDA:
                import gc; gc.collect(); torch.cuda.empty_cache()
            if TINY:
                sys.exit(1)
        bundle()
    summary()
    if late or failed:
        print("left out for time:", late, "| failed:", failed)
    print(f"GPU time in parts: {sum(clock.values()) / 60:.1f} min |", bundle())
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
