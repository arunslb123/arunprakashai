#!/usr/bin/env python3
"""Four like-with-like tests for "Can a 7 MB cache remember 4 million tokens?"

    python run.py            everything, in the order of plan.md, about an hour on an A100
    python run.py --tiny     the whole path on small random models, a minute or two, no download
    python run.py --only 1,3 only these runs (the setup check is always done)
    python run.py --summary  print the summary of what is there
    python run.py --copy     print all results as one block of text that can be copied

Finished parts are in out/*.json and are skipped on a restart. The model code, the texts, the
prompts, the seeds and the scoring come from the published notebook (kv_cache_7mb_test.ipynb).
Lines marked "added" are new.
"""
import argparse, base64, gc, gzip, json, math, os, random, re, subprocess, sys, tempfile, time, traceback, zlib
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

SMALL, BIG = "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B-Instruct-1M"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.bfloat16
METHODS = ["recent", "sinks", "h2o", "sharp", "novel", "cluster"]
LABEL = dict(recent="Recent", sinks="Anchors", h2o="Most attended", sharp="Sharpest look", novel="Surprise", cluster="Blended", full="Full cache")
CFG = dict(slots=256, sinks=4, chunk=256, pool=18_000_000, plant=(1000, 9000),
           marks1=[32768, 65536, 131072], texts1=8, far=[262144, 524288], far_texts=2,
           rows3=64, bs3=32, offs=[0] + list(range(8, 256, 16)), dists=[32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 448, 512, 768, 1024],
           len2=8192, rows2=64, bs2=32, ns2=[1, 2, 4, 8],
           len4=4096, marks4=[4096, 16384, 65536], rows4=32, bs4=16)
TINY_CFG = dict(pool=300_000, plant=(300, 1700), marks1=[2048, 4096, 8192], texts1=2, far=[12288, 16384], far_texts=1,
                rows3=8, bs3=4, offs=[0, 8, 72, 136, 200], len2=2048, rows2=16, bs2=8, len4=2048, marks4=[2048, 4096, 8192], rows4=4, bs4=2)
# what the post printed, for the checks
PUB = dict(full_wiki_24=[17, 7, 0], novel_filler_6=22, novel_wiki_6=0, odd_many=[31, 34, 42, 56], reworded=dict(novel=92, sinks=36, full=123),
           dist_d=[32, 64, 128, 192, 256, 384, 512, 768, 1024],
           dist=dict(recent=[63, 63, 63, 63, 0, 0, 0, 0, 0], sinks=[64, 64, 64, 64, 0, 0, 0, 0, 0], h2o=[64, 64, 64, 64, 0, 0, 0, 0, 0], sharp=[64, 64, 64, 64, 0, 0, 0, 0, 0],
                     novel=[64, 64, 64, 64, 2, 2, 0, 0, 0], cluster=[64, 64, 64, 64, 0, 0, 0, 0, 0], full=[64] * 9))
T0 = time.time()
def say(*a): print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)

# ---------------------------------------------------------------- the model, with a cache we control (from the notebook)
FIN = []
class Cache:
    def __init__(s, e, B, method, S=None, cap=None):
        s.m, s.B, s.n, s.seen, s.S = method, B, 0, 0, S or CFG["slots"]; s.R = s.S // 2 - CFG["sinks"]
        n = cap if method == "full" else s.S
        s.K = torch.zeros(e.L, B, e.G, n, e.d, dtype=DT, device=DEV); s.V = torch.zeros_like(s.K)
        s.sc = torch.zeros(e.L, B, e.G, 0 if method == "full" else n, device=DEV)
        s.pos = torch.full((e.L, B, e.G, 0 if method == "full" else n), -1, dtype=torch.int32, device=DEV)      # added: which token of the text is in each slot
    def mib(s): return (s.K.nbytes + s.V.nbytes) / s.B / 2**20
    def rows(s, a, b):                                # added: the same cache, seen for rows a to b only (questions that differ in length are asked in groups)
        v = Cache.__new__(Cache); v.__dict__ = dict(s.__dict__); v.B, v.K, v.V = b - a, s.K[:, a:b], s.V[:, a:b]; return v

class Engine:
    def __init__(s, hf):
        c = hf.config; s.m, s.head, s.hf = hf.model, hf.lm_head, hf
        s.L, s.H, s.G = c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads
        s.d = c.hidden_size // s.H; s.rep = s.H // s.G
        th = getattr(c, "rope_theta", None) or c.rope_parameters["rope_theta"]
        s.inv = 1 / (th ** (torch.arange(0, s.d, 2, device=DEV).float() / s.d))
    def cs(s, a, b):
        f = torch.arange(a, b, device=DEV).float()[:, None] * s.inv; f = torch.cat([f, f], -1); return f.cos().to(DT), f.sin().to(DT)
    @staticmethod
    def rot(x, cs):
        a, b = x.chunk(2, -1); return x * cs[0] + torch.cat([-b, a], -1) * cs[1]
    @torch.inference_mode()
    def step(s, ids, c, commit=True):
        """Read a chunk. Returns hidden states. With commit=False the cache is left as it was, so questions leave no trace."""
        B, T = ids.shape; n = c.n; full = c.m == "full"; att = commit and c.m in ("h2o", "sharp")
        x = s.m.embed_tokens(ids); csq = s.cs(n, n + T); csk = None if full else s.cs(0, n + T)
        M = torch.ones(T, n + T, dtype=torch.bool, device=DEV).tril(n); Mr = M if s.rep == 1 else M.repeat(s.rep, 1)
        kn, vn, stat = [], [], []
        for l, ly in enumerate(s.m.layers):
            a = ly.self_attn; h = ly.input_layernorm(x)
            q = s.rot(a.q_proj(h).view(B, T, s.H, s.d).transpose(1, 2), csq).reshape(B, s.G, s.rep * T, s.d)
            k = a.k_proj(h).view(B, T, s.G, s.d).transpose(1, 2); v = a.v_proj(h).view(B, T, s.G, s.d).transpose(1, 2)
            if full:                                  # nothing ever moves, so rotated keys can be stored
                c.K[l, :, :, n:n+T] = s.rot(k, csq); c.V[l, :, :, n:n+T] = v; Kr, VV = c.K[l, :, :, :n+T], c.V[l, :, :, :n+T]
            else:                                     # kept tokens close ranks, so positions stay small however long the stream
                Kr = s.rot(torch.cat([c.K[l, :, :, :n], k], 2), csk); VV = torch.cat([c.V[l, :, :, :n], v], 2)
            if att:
                A = (q.float() @ Kr.float().transpose(-1, -2) / math.sqrt(s.d)).masked_fill(~Mr, -torch.inf).softmax(-1); o = (A @ VV.float()).to(DT)
                A = A.view(B, s.G, s.rep, T, n + T); A = A * (1 - F.pad(torch.eye(T, device=DEV), (n, 0)))      # a token looking at itself does not count
                stat.append(A.sum((2, 3)) if c.m == "h2o" else A.amax((2, 3)))
            else: o = F.scaled_dot_product_attention(q, Kr, VV, attn_mask=Mr)
            x = x + a.o_proj(o.reshape(B, s.H, T, s.d).transpose(1, 2).reshape(B, T, -1)); x = x + ly.mlp(ly.post_attention_layernorm(x))
            if commit and not full: kn.append(k); vn.append(v)
        x = s.m.norm(x)
        if commit:
            c.seen += T
            if full: c.n += T
            else: s.keep(c, torch.stack(kn), torch.stack(vn), torch.stack(stat) if att else None, s.nll(x, ids) if c.m == "novel" else None)
        return x
    def nll(s, x, ids):
        out = [F.cross_entropy(s.head(x[i:i+8, :-1]).flatten(0, 1).float(), ids[i:i+8, 1:].flatten(), reduction="none").view(-1, ids.shape[1] - 1) for i in range(0, len(x), 8)]
        return torch.cat(out)                         # surprise of tokens 2..T, given everything visible
    def keep(s, c, kn, vn, stat, nll):
        n, T, S, z = c.n, kn.shape[3], c.S, CFG["sinks"]; N = n + T
        K, V = torch.cat([c.K[..., :n, :], kn], 3), torch.cat([c.V[..., :n, :], vn], 3); sc = F.pad(c.sc[..., :n], (0, T), value=1.0 if c.m == "cluster" else 0.0)
        P = torch.cat([c.pos[..., :n], torch.arange(c.seen - T, c.seen, dtype=torch.int32, device=DEV).expand(*c.pos.shape[:3], T)], 3)      # added
        if c.m == "h2o": sc = sc + stat
        if c.m == "sharp": sc = torch.maximum(sc, stat)
        if c.m == "novel":
            u = F.avg_pool1d(torch.cat([nll[:, :1], nll], 1)[:, None], 13, 1, 6, count_include_pad=False)[:, 0]; sc[..., n:] = u[None, :, None]
        if c.m == "cluster" and N > S:
            m = S - z - c.R                           # 128 running averages, each with a count of how many tokens it holds
            lo, hi = z + m, N - c.R; C, CV, w = K[..., z:lo, :].float(), V[..., z:lo, :].float(), sc[..., z:lo]
            X, XV, xw = K[..., lo:hi, :].float(), V[..., lo:hi, :].float(), torch.ones_like(sc[..., lo:hi])
            who = (F.normalize(X, dim=-1) @ F.normalize(C, dim=-1).transpose(-1, -2)).argmax(-1); ix = who[..., None].expand_as(X)
            w2 = w.scatter_add(3, who, xw); C = (C * w[..., None]).scatter_add(3, ix, X) / w2[..., None]; CV = (CV * w[..., None]).scatter_add(3, ix, XV) / w2[..., None]
            c.K = torch.cat([K[..., :z, :], C.to(DT), K[..., hi:, :]], 3); c.V = torch.cat([V[..., :z, :], CV.to(DT), V[..., hi:, :]], 3)
            c.sc = torch.cat([torch.ones_like(sc[..., :z]), w2, torch.ones_like(sc[..., hi:])], 3); c.n = S
            c.pos = torch.cat([P[..., :z], torch.full_like(P[..., :m], -1), P[..., hi:]], 3); return      # pos: added
        if N <= S: idx = torch.arange(N, device=DEV).expand(*sc.shape[:3], N)
        elif c.m == "recent": idx = torch.arange(N - S, N, device=DEV).expand(*sc.shape[:3], S)
        elif c.m in ("sinks", "cluster"): idx = torch.cat([torch.arange(z, device=DEV), torch.arange(N - S + z, N, device=DEV)]).expand(*sc.shape[:3], S)
        else:
            p = sc.clone(); p[..., :z] = torch.inf; p[..., N - c.R:] = torch.inf; idx = p.topk(S, -1).indices.sort(-1).values
        g = idx[..., None].expand(-1, -1, -1, -1, s.d); c.n = idx.shape[-1]
        c.K[..., :c.n, :] = K.gather(3, g); c.V[..., :c.n, :] = V.gather(3, g); c.sc[..., :c.n] = sc.gather(3, idx); c.pos[..., :c.n] = P.gather(3, idx)      # pos: added
    def read(s, ids, c):
        for i in range(0, ids.shape[1], CFG["chunk"]): s.step(ids[:, i:i+CFG["chunk"]], c)
    def lead(s, c, q, k):
        """q ends with the k answer tokens. How many of them, from the first on, the model would have written. k means all of them: the published score 'exact'."""
        lg = s.head(s.step(q, c, commit=False)[:, -k-1:-1]).float(); FIN.append(bool(lg.isfinite().all())); return (lg.argmax(-1) == q[:, -k:]).int().cumprod(-1).sum(-1).tolist()
    def choose(s, c, q, cand):
        """cand: B × options of single tokens. Index of the option the model finds likeliest."""
        lg = s.head(s.step(q, c, commit=False)[:, -1:]).float()[:, 0]; FIN.append(bool(lg.isfinite().all())); return lg.gather(1, cand).argmax(-1).cpu()

def held(c, where):
    """added. where[b]: positions in the text. For each text and position, the share of the model's layers and heads whose cache still holds that token."""
    w = torch.tensor(where, dtype=torch.int32, device=DEV); p = c.pos[..., :c.n]                    # texts × positions; layers × texts × heads × slots
    return (p[:, :, :, None, :] == w[None, :, None, :, None]).any(-1).float().mean((0, 2)).cpu().numpy()

# ---------------------------------------------------------------- text and planted facts (from the notebook)
one = lambda ws: [w for w in dict.fromkeys(ws) if len(enc(" " + w)) == 1]
NAME_WORDS = "Falcon Tiger Eagle River Mountain Silver Copper Diamond Phoenix Dragon Thunder Shadow Winter Summer Autumn Spring Ocean Forest Desert Island Castle Bridge Tower Garden Mirror Arrow Hammer Anchor Compass Lantern Violet Crimson Amber Jade Pearl Ruby Coral Marble Granite Velvet Cotton Maple Cedar Willow Oak Pine Lotus Orchid Rose Lily Daisy Clover Honey Pepper Ginger Mint Lemon Cherry Apple Orange Banana Mango Peach Olive Walnut Copper Iron Steel Cobalt Nickel Zinc Neptune Saturn Jupiter Mars Venus Mercury Pluto Comet Meteor Galaxy Nova Orbit Rocket Shuttle Panther Leopard Wolf Bear Fox Rabbit Turtle Whale Dolphin Shark Raven Crow Swan Robin Hawk Owl Penguin Camel Zebra Giraffe Elephant Monkey Horse Buffalo Bison Atlas Titan Apollo Athena Zeus Hermes Trident Oracle Delta Sigma Omega Alpha Beta Gamma Lambda Echo Tango Victor Bravo Charlie Hotel India Juliet Kilo Lima Mike November Oscar Papa Quebec Romeo Sierra Uniform Whiskey Yankee Zulu Boston Dallas Denver Austin Houston Phoenix Chicago Seattle Portland Oakland Berlin Paris London Madrid Rome Vienna Prague Dublin Oslo Helsinki Athens Cairo Delhi Tokyo Seoul Beijing Sydney Toronto Montreal".split()
COLOUR_WORDS = "red blue green yellow orange purple black white pink brown".split()
PEOPLE_WORDS = "Maria James Anna Peter Laura David Susan Kevin Alice Brian Helen Frank Julia Simon Nancy Oscar Diana Henry Emma Lucas Sarah Daniel Karen Steven Linda Martin Grace Victor Rachel Thomas".split()
FILLER = " The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
# "country", the kind of question that the published run used for the 7B model
F1, Q1, A1, ITEMS = (" {w} lives in {a}.", "Who lives in {b}?", "The person who lives in {b} is", [("Paris", "France"), ("Tokyo", "Japan"), ("Rome", "Italy"), ("Cairo", "Egypt"), ("Madrid", "Spain"), ("Moscow", "Russia"), ("Berlin", "Germany"), ("Toronto", "Canada"), ("Mumbai", "India"), ("Sydney", "Australia"), ("Beijing", "China"), ("Athens", "Greece")])
# added: the published odd sentence and seven others of about the same length, each with a name and a colour. (what is hidden, question, start of the answer)
ODD = [(" Update: the signal light at Gate {n} is now {w}.", "What colour is the signal light at Gate {n} right now?", "The signal light at Gate {n} is now"),
       (" Notice: the rowing boat called {n} was painted {w}.", "What colour was the rowing boat called {n} painted?", "The rowing boat called {n} was painted"),
       (" Reminder: the key to Cabin {n} has a tag in {w}.", "What colour is the tag on the key to Cabin {n}?", "The key to Cabin {n} has a tag in"),
       (" Warning: the third door in Tunnel {n} is marked {w}.", "In what colour is the third door in Tunnel {n} marked?", "The third door in Tunnel {n} is marked"),
       (" Recipe: the cake for Aunt {n} gets icing in {w}.", "What colour is the icing on the cake for Aunt {n}?", "The cake for Aunt {n} gets icing in"),
       (" Rumour: the parrot of Doctor {n} is bright {w}.", "What colour is the parrot of Doctor {n}?", "The parrot of Doctor {n} is bright"),
       (" Result: the winning kite of Team {n} was all {w}.", "What colour was the winning kite of Team {n}?", "The winning kite of Team {n} was all"),
       (" Lost: the scarf of Captain {n} was knitted in {w}.", "In what colour was the scarf of Captain {n} knitted?", "The scarf of Captain {n} was knitted in")]
def hay(kind, B, N, seed):
    if kind == "filler": return FILL.repeat(N // len(FILL) + 1)[:N].repeat(B, 1).clone()
    assert N < len(WIKI) // 2; g = random.Random(seed); return torch.stack([WIKI[(g.randrange(len(WIKI)) + torch.arange(N)) % len(WIKI)] for i in range(B)])       # the start doesn't depend on N, so a shorter text is the beginning of a longer one
def plant(x, row, at, text): t = torch.tensor(enc(text)); x[row, at:at+len(t)] = t; return at + len(t)
def spots(g, k, lo, hi, gap=40):
    """k random places at least gap tokens apart, in random order"""
    room = hi - lo - gap * k; assert room > 0, "too many facts for this stretch of text"
    p = [lo + v + i * gap for i, v in enumerate(sorted(g.randrange(room) for _ in range(k)))]; return g.sample(p, k)
fact = lambda n, c: f" The access code for Project {n} is {c}."
ask = lambda n, c: f"\n\nQuestion: What is the access code for Project {n}?\nAnswer: The access code for Project {n} is {c}"
code = lambda g: "".join(g.choice("0123456789") for _ in range(6))
T = lambda rows: torch.tensor(rows).to(DEV)

# ---------------------------------------------------------------- loading
E = NOW = None; BACK = {}; SHRINK = 1             # SHRINK: doubled each time the GPU runs out of memory
def tiny_enc(t):
    o = []
    for w in re.findall(r" ?[A-Za-z]+|\d| |\n|[^\w\s]", t): i = zlib.crc32(w.encode()) % 7990 + 5; BACK[i] = w; o.append(i)
    return o
def load_text(work):
    """The tokenizer and the 18 million Wikipedia tokens, made in the same way as in the notebook."""
    global enc, WIKI, FILL, NAMES, COLOURS, PEOPLE, KA, LF
    if TINY: enc = tiny_enc; WIKI = torch.tensor(np.random.default_rng(0).integers(5, 7995, CFG["pool"]))
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(SMALL); enc = lambda t: tok.encode(t, add_special_tokens=False)
        f = work / "wiki.npy"
        if not f.exists():
            from datasets import load_dataset
            say("tokenising Wikipedia (once)"); ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train"); parts, n = [], 0
            for i in range(0, len(ds), 20000):
                a = np.array(enc("".join(ds[i:i+20000]["text"])), dtype=np.int32); parts.append(a); n += len(a)
                if n >= CFG["pool"]: break
            w = np.concatenate(parts)[:CFG["pool"]]; assert len(w) == CFG["pool"], len(w); np.save(work / "tmp.npy", w); (work / "tmp.npy").rename(f)
        WIKI = torch.tensor(np.load(f).astype(np.int64))
    FILL = torch.tensor(enc(FILLER)); NAMES = one(NAME_WORDS); COLOURS = one(COLOUR_WORDS)[:8]; PEOPLE = one(PEOPLE_WORDS)
    KA = len(enc(" 123456")); LF = len(enc(fact(NAMES[0], "123456")))
def tiny_model(name):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0); a, h, g = (192, 6, 2) if name == SMALL else (256, 8, 4)      # large random weights, so that a wrong position changes the answers
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=8000, hidden_size=a, intermediate_size=128, num_hidden_layers=2, num_attention_heads=h, num_key_value_heads=g, initializer_range=.1, rope_theta=1e6))
def cast(hf, dt):
    """Change the precision of the weights and of nothing else. hf.to(dt) would also round the standard model's own table of positions, and our forward pass would then seem wrong."""
    for p in hf.parameters(): p.data = p.data.to(dt)
    return hf
def tidy():
    for k in ("last_traceback", "last_value", "last_type", "last_exc"): setattr(sys, k, None)
    gc.collect(); torch.cuda.empty_cache() if DEV == "cuda" else None
def use(name):
    """Have this model on the GPU, and only this one."""
    global E, NOW
    if NOW == name: return
    E = NOW = None; tidy(); say("loading", name if not TINY else "a small random model")
    from transformers import AutoModelForCausalLM
    with tempfile.TemporaryDirectory() as d:          # the small random model takes the same way: from a file, in 16 bit
        if TINY: tiny_model(name).save_pretrained(d)
        hf = AutoModelForCausalLM.from_pretrained(d if TINY else name, dtype=DT, attn_implementation="sdpa").to(DEV)
    E = Engine(cast(hf, DT).eval().requires_grad_(False)); NOW = name; say("loaded")
def fit(cap, want):
    """How many texts with a full cache of this length fit into the GPU at once."""
    if DEV == "cpu": return want
    tidy(); room = torch.cuda.mem_get_info()[0] / 2**30 - 8; per = cap * E.L * E.G * E.d * 2 * 2 / 2**30; b = max(1, min(want, int(room / per)) // SHRINK)
    if b < want: say(f"{b} texts at a time instead of {want}: {room:.0f} GiB free, {per:.1f} GiB each")
    return b

# ---------------------------------------------------------------- the setup check
def gap(a, b): return round(float((a - b).abs().max()), 4), round(float((a.argmax(-1) == b.argmax(-1)).float().mean()), 4)
def engine_check(full_precision):
    """Our own forward pass against the standard one, in one go and in chunks, and a 1,024-slot Surprise cache that has room for everything."""
    global DT
    was = DT
    if full_precision: DT = torch.float32; cast(E.hf, DT)
    x = hay("wiki", 2, 1024, 1).to(DEV)
    with torch.inference_mode(): ref = E.hf(x).logits.float()
    pieces = lambda c: torch.cat([E.head(E.step(x[:, i:i+256], c)).float() for i in range(0, 1024, 256)], 1)
    r = dict(whole=gap(E.head(E.step(x, Cache(E, 2, "full", cap=1100))).float(), ref), chunks=gap(pieces(Cache(E, 2, "full", cap=1100)), ref), surprise=gap(pieces(Cache(E, 2, "novel", S=1024)), ref))
    DT = was; cast(E.hf, DT); return r
def part_check():
    use(SMALL); r = dict(env=environment(), engine=engine_check(True), engine_as_used=engine_check(False), mib=Cache(E, 1, "sinks").mib())
    say("our forward pass against the standard one (largest gap, same top answer):", r["engine"], "| in 16 bit:", r["engine_as_used"])
    if not all(v[1] > .998 for v in r["engine"].values()): raise SystemExit("STOP: the hand-written model disagrees with the standard one. Nothing after this would mean anything.")
    if not TINY: assert r["mib"] == 7.0
    X, facts = texts_24("wiki", [0], CFG["marks1"][-1]); r["full_wiki_24"] = read_and_ask("full", X, facts, CFG["marks1"], "check, full cache, Wikipedia, 24 codes")
    X, facts = texts_6("both", CFG["marks1"][1]); r["novel_6"] = read_and_ask("novel", X, facts, CFG["marks1"][1:2], "check, Surprise, 4 texts of filler and 4 of Wikipedia")
    now = [total(v)[0] for v in r["full_wiki_24"]["hits"].values()]; nv = next(iter(r["novel_6"]["hits"].values())); a, b = total(nv[:4])[0], total(nv[4:])[0]
    r["now"] = dict(full_wiki_24=now, novel_filler_6=a, novel_wiki_6=b)
    r["same"] = all(abs(x - y) <= 3 for x, y in zip(now + [a, b], PUB["full_wiki_24"] + [PUB["novel_filler_6"], PUB["novel_wiki_6"]]))
    say(f"CHECK full cache, 24 codes, published {PUB['full_wiki_24']} of 24, now {now}. Surprise at 65k, published 22 and 0 of 24, now {a} and {b}.", "Same setup." if r["same"] else "NOT THE SAME (more than 3 apart)" + (", as expected of a random model" if TINY else ": look into this before using the rest"))
    return r
def environment():
    import transformers
    r = dict(torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu", names=len(NAMES), fact_tokens=LF, date=time.strftime("%Y-%m-%d"), wiki=zlib.crc32(WIKI.numpy().astype(np.int32).tobytes()))
    if not TINY:
        try:
            from huggingface_hub import HfApi
            for n, f in ((SMALL, HfApi().model_info), (BIG, HfApi().model_info), ("Salesforce/wikitext", HfApi().dataset_info)): i = f(n); r[n] = [i.sha, str(i.last_modified)[:10]]
        except Exception as e: r["revisions"] = "not known: " + type(e).__name__
    return r

# ---------------------------------------------------------------- run 1: the full cache on easy text and on Wikipedia
def texts_6(kind, N):
    """Six codes per text: the eight sets of facts of the published 4M run, at the published places. There, sets 0 to 3 were in filler and sets 4 to 7 in Wikipedia. Here every set can be in both."""
    g = random.Random(7); B = 8; facts = []; W = hay("wiki", 8, N, 0)[[4, 5, 6, 7, 0, 1, 2, 3]]; Y = hay("filler", 8, N, 0)
    X = dict(filler=Y, wiki=W, both=torch.cat([Y[:4], W[4:]]))[kind]
    for b in range(B):
        ns = g.sample(NAMES, 6); at = spots(g, 6, *CFG["plant"]); fs = [(n, code(g)) for n in ns]; facts.append(fs)
        for f, p in zip(fs, at): plant(X, b, p, fact(*f))
    n = 8 if kind == "both" else CFG["texts1"]
    return X[:n], facts[:n]
def texts_24(kind, which, N, keep=24):
    """24 codes in each text. Text 0 is the published one. With keep=1 only the first code is hidden, in the same text and at the same place."""
    X, facts = [], []
    for t in which:
        sd = 5 + 1000 * t; g = random.Random(sd); x = hay(kind, 1, N, sd); fs = [(n, code(g)) for n in g.sample(NAMES, 24)]
        for f, p in list(zip(fs, spots(g, 24, *CFG["plant"])))[:keep]: plant(x, 0, p, fact(*f))
        X.append(x); facts.append(fs[:keep])
    return torch.cat(X), facts
def read_and_ask(m, X, facts, marks, what):
    """Read on, and at each mark ask for every code. One character per question: how many of the answer's tokens were right from the start. KA = all."""
    B = len(X); bs = fit(marks[-1] + 200, B) if m == "full" else B; out = {str(M): [] for M in marks}; FIN.clear(); t0 = time.time(); secs = []
    for a in range(0, B, bs):
        x, fs = X[a:a+bs], facts[a:a+bs]; b = len(x); c = Cache(E, b, m, cap=marks[-1] + 200); done = 0
        for M in marks:
            E.read(x[:, done:M].to(DEV), c); done = M; r = [E.lead(c, T([enc(ask(*f[j])) for f in fs]), KA) for j in range(len(fs[0]))]
            out[str(M)] += ["".join(str(r[j][i]) for j in range(len(r))) for i in range(b)]; secs.append(round(time.time() - t0, 1))
            say(f"{what}: {M:,} tokens, {sum(v == KA for w in r for v in w)} of {b * len(r)} codes ({secs[-1]:.0f} s)")
        del c; tidy()
    return dict(hits=out, all=KA, finite=all(FIN), secs=secs)
def part_1(m, n, kind, second=False):
    use(SMALL); N = CFG["marks1"][-1]; k = CFG["texts1"]
    X, facts = texts_6(kind, N) if n == 6 else texts_24(kind, range(k, 2 * k) if second else range(k), N, keep=n)
    return read_and_ask(m, X, facts, CFG["marks1"], f"{LABEL[m]}, {kind}, {n} code{'s' * (n > 1)}")
def part_far():
    """Only if easy text did rescue the full cache at 131k: does it still at 262k and 524k?"""
    r = load("r1_full_6_filler"); k, n = total(r["hits"][str(CFG["marks1"][-1])]) if r else (0, 1)
    if k * 2 < n and not TINY: say("not needed: fewer than half of the codes were found at 131k"); return dict(skipped=f"{k} of {n} at {CFG['marks1'][-1]}")
    use(SMALL); X, facts = texts_6("filler", CFG["far"][-1]); q = CFG["far_texts"]; return read_and_ask("full", X[:q], facts[:q], CFG["far"], "Full cache, filler, 6 codes")

# ---------------------------------------------------------------- run 3: how far back, at mixed positions
KEEPS = dict(recent=256, sinks=252, h2o=124, sharp=124, novel=124, cluster=124)
def seen(m, d, o):
    """By arithmetic: is a fact that ended d tokens ago still in the part of the cache that holds the newest tokens? 2 = all of it, 1 = some of it, 0 = nothing."""
    if m == "full": return 2
    back = (2 * CFG["chunk"] + o + d) % CFG["chunk"] + KEEPS[m]; return 2 if d + LF <= back else 1 if d + 1 <= back else 0
def part_3(m):
    """The published test of distance, with the end of the fact moved by o tokens against the steps of 256. o = 0 is the published test itself and only serves as a check. The other 16 are spread evenly over a step. Same 64 texts, names and codes for all."""
    use(SMALL); ds, B = CFG["dists"], CFG["bs3"]; hits = {str(d): "" for d in ds}; hold = {str(d): [0.] * len(CFG["offs"]) for d in ds}; FIN.clear(); t0 = time.time()
    for i, o in enumerate(CFG["offs"]):
        for s in range(0, CFG["rows3"], B):
            g = random.Random(100 + s); X = hay("wiki", B, 512 + max(ds) + 512, 100 + s); fs = [(g.choice(NAMES), code(g)) for _ in range(B)]; end = 512 + o
            for b, f in enumerate(fs): plant(X, b, end - LF, fact(*f))
            X = X.to(DEV); Q = T([enc(ask(*f)) for f in fs]); c = Cache(E, B, m, cap=X.shape[1] + 300); at = 0; digits = [list(range(end - 7, end - 1))] * B
            for d in ds:
                P = end + d; k = P // 256 * 256
                if k > at: E.read(X[:, at:k], c); at = k
                hits[str(d)] += "".join("1" if v == KA else "0" for v in E.lead(c, torch.cat([X[:, at:P], Q], 1), KA))
                if m in ("h2o", "sharp", "novel"): hold[str(d)][i] += float((held(c, digits)[:, :6] + np.array([v >= at for v in digits[0]])).clip(0, 1).mean()) * B / CFG["rows3"]
        if i % 4 == 0: say(f"distance, {LABEL[m]}, fact {o} tokens past a step ({time.time() - t0:.0f} s)")
    return dict(hits={d: format(int(h, 2), f"0{len(h) // 4}x") for d, h in hits.items()}, in_view={d: [round(v, 3) for v in h] for d, h in hold.items()} if m in ("h2o", "sharp", "novel") else None, finite=all(FIN))      # hits: bits in hex, texts within offsets. in_view: mean share of the code's digits that is in the cache or not yet tidied, per offset
def bits3(r, d): h = r["hits"][str(d)]; return np.array([int(v) for v in format(int(h, 16), f"0{len(h) * 4}b")]).reshape(len(CFG["offs"]), CFG["rows3"])

# ---------------------------------------------------------------- run 2: odd sentences, with a control
def part_2(m, different):
    """N odd sentences in 8k tokens of Wikipedia. Texts 0 to 31 with the same wording are the published ones. 'different' puts other wordings at the same places, with the same names and colours."""
    use(SMALL); L, R, B = CFG["len2"], CFG["rows2"], CFG["bs2"]; out = {}; FIN.clear(); per = B // 8
    for N in CFG["ns2"]:
        g = random.Random(6000 + N); X = hay("wiki", R, L, 6000 + N); facts, where = [], []
        kind = lambda b, j: (b % B // per + j) % 8 if different else 0
        for b in range(R):
            fs = [(n, g.choice(COLOURS)) for n in g.sample(NAMES, N)]; sp = spots(g, N, 300, L - 300); facts.append(fs); w_ = []
            for j, ((nm, w), p) in enumerate(zip(fs, sp)):
                t = ODD[kind(b, j)][0].format(n=nm, w=w); e = enc(t); plant(X, b, p, t); w_.append((p + e.index(enc(" " + nm)[0]), p + e.index(enc(" " + w)[0]), p, len(e)))
            where.append(w_)
        pick = [[None] * N for _ in range(R)]; hold = [[0] * N for _ in range(R)]
        for a in range(0, R, B):
            c = Cache(E, B, m, cap=L + 300); E.read(X[a:a+B].to(DEV), c)
            for j in range(N):
                w = B if not different else per
                for i in range(0, B, w):              # rows whose question has the same wording are asked together
                    q = ODD[kind(a + i, j)]; rows = range(a + i, a + i + w)
                    r = E.choose(c.rows(i, i + w), T([enc(f"\n\nQuestion: {q[1]}\nAnswer: {q[2]}".format(n=facts[b][j][0])) for b in rows]), T([[enc(" " + v)[0] for v in COLOURS]] * w))
                    for b, v in zip(rows, r.tolist()): pick[b][j] = v
            if m == "novel":
                for j in range(N):
                    h = held(c, [where[b][j][:2] for b in range(a, a + B)])      # the name and the colour
                    for i in range(B): hold[a + i][j] = int(h[i].min() > .5)
            del c; tidy()
        right = [[COLOURS.index(w) for _, w in f] for f in facts]; S = lambda v: ["".join(map(str, r)) for r in v]
        out[str(N)] = dict(pick=S(pick), right=S(right), held=S(hold) if m == "novel" else None)
        say(f"{LABEL[m]}, {N} odd sentence{'s' * (N > 1)}, {'different' if different else 'same'} wording: {sum(p == r for x, y in zip(pick, right) for p, r in zip(x, y))} of {N * R}" + (f", {sum(map(sum, hold))} still in the cache" if m == "novel" else ""))
    return dict(by_n=out, finite=all(FIN))

# ---------------------------------------------------------------- run 4: reworded facts, further back
def part_4(m, s):
    """The published reworded facts, in the first 4,096 tokens. Asked there (as published), and again after reading on. Same texts for every cache."""
    use(BIG); B, marks = CFG["bs4"], CFG["marks4"]; g = random.Random(5000 + s); X = hay("wiki", B, marks[-1], 5000 + s); sets = []; FIN.clear(); t0 = time.time(); extra = {}
    for b in range(B):
        it, ps = g.sample(ITEMS, 6), g.sample(PEOPLE, 6); at = spots(g, 6, 64, CFG["len4"] - 1024); w_ = []
        for (a, _), w, p in zip(it, ps, at): t = F1.format(w=w, a=a); plant(X, b, p, t); w_.append((p, p + enc(t).index(enc(" " + a)[0])))
        sets.append((it, ps, w_))
    if s == 0 and m == "novel" : extra["engine_7b_as_used"] = engine_check(False); say("7B, our forward pass against the standard one, 16 bit:", extra["engine_7b_as_used"])
    ask_ = lambda c, b, j: E.head(E.step(T([enc(f"\n\nQuestion: {Q1.format(b=sets[b][0][j][1])}\nAnswer: {A1.format(b=sets[b][0][j][1])}")]), c, commit=False)[:, -1:]).float()[0, 0, T([enc(" " + w)[0] for w in sets[b][1]])].log_softmax(-1)
    prior = {(b, j): ask_(Cache(E, 1, "recent"), b, j) for b in range(B) for j in range(6)}       # how much the model likes each name with nothing read
    bs = fit(marks[-1] + 300, min(8, B)) if m == "full" else B; pick = {str(M): [] for M in marks}; hold = {str(M): [] for M in marks}
    for a in range(0, B, bs):
        x = X[a:a+bs]; c = Cache(E, len(x), m, cap=marks[-1] + 300); done = 0
        for M in marks:
            E.read(x[:, done:M].to(DEV), c); done = M; now = []
            for b in range(a, a + len(x)):
                r = []
                for j in range(6): p = ask_(c.rows(b - a, b - a + 1), b, j); FIN.append(bool(p.isfinite().all())); r.append(int((p - prior[b, j]).argmax()))
                now.append("".join(map(str, r)))
            pick[str(M)] += now
            if m == "novel": h = held(c, [[p for w in sets[b][2] for p in w] for b in range(a, a + len(x))]); hold[str(M)] += ["".join(str(int(h[i, 2*j:2*j+2].min() > .5)) for j in range(6)) for i in range(len(x))]
            say(f"7B, {LABEL[m]}, reworded, texts {s + a} to {s + a + len(x) - 1}: {M:,} tokens, {sum(v == str(j) for w in now for j, v in enumerate(w))} of {6 * len(x)} ({time.time() - t0:.0f} s)")
        del c; tidy()
    return dict(pick=pick, held=hold if m == "novel" else None, finite=all(FIN), **extra)      # the right choice for question j is always j

# ---------------------------------------------------------------- ranges
def total(rows, good=None):
    """(right, asked) for a list of strings, one per text."""
    good = str(KA) if good is None else good; return sum(r.count(good) for r in rows), sum(map(len, rows))
def exact_range(k, n):
    """95% range for k of n independent tries (Clopper-Pearson), by halving."""
    lg = math.lgamma; pmf = lambda i, p: math.exp(lg(n + 1) - lg(i + 1) - lg(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p))
    def solve(f):
        a, b = 1e-12, 1 - 1e-12
        for _ in range(60): m = (a + b) / 2; a, b = (m, b) if f(m) else (a, m)
        return a
    lo = 0.0 if k == 0 else solve(lambda p: sum(pmf(i, p) for i in range(k, n + 1)) < .025)
    hi = 1.0 if k == n else solve(lambda p: sum(pmf(i, p) for i in range(0, k + 1)) > .025)
    return lo, hi
def by_text(per, seed=0):
    """95% range of the overall share when whole texts are drawn again. per: list of (right, asked), one per text."""
    a = np.array(per, float); i = np.random.default_rng(seed).integers(0, len(a), (10000, len(a))); s = a[i].sum(1); return tuple(np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5]))
def rng(per):
    """The wider of the two."""
    k, n = (int(sum(v)) for v in zip(*per)); a, b = exact_range(k, n), by_text(per); return min(a[0], b[0]), max(a[1], b[1])
def show(per): k, n = (int(sum(v)) for v in zip(*per)); lo, hi = rng(per); return f"{k}/{n} ({100*lo:.0f}-{100*hi:.0f})"
def paired(a, b, with_p=False, seed=0):
    """Mean difference over the same texts, in points, with a range from drawing the texts again, and p from flipping signs."""
    d = np.array([x[0] / x[1] - y[0] / y[1] for x, y in zip(a, b)]); r = np.random.default_rng(seed); bs = d[r.integers(0, len(d), (10000, len(d)))].mean(1)
    sg = np.array([[1 - 2 * (i >> j & 1) for j in range(len(d))] for i in range(2 ** len(d))]) if len(d) <= 12 else r.choice([-1, 1], (20000, len(d)))
    p = float((np.abs((sg * d).mean(1)) >= abs(d.mean()) - 1e-12).mean()); lo, hi = np.percentile(bs, [2.5, 97.5]); t = f"{100*d.mean():+.0f} ({100*lo:+.0f} to {100*hi:+.0f}"; return t + (f", p={max(p, .0001):.2g})" if with_p else ")")
def marks_right(pick, right): return [(sum(p == r for p, r in zip(x, y)), len(x)) for x, y in zip(pick, right)]

# ---------------------------------------------------------------- the summary
def summary():
    """The short summary goes to summary.txt, and with everything else to tables.txt."""
    global KA, LF
    o, every = [], []; add = o.append; more = every.append; kt = lambda M: f"{int(M) // 1000}k"; name = lambda m: "Full" if m == "full" else LABEL[m]; c = load("check")
    if c: KA = c["full_wiki_24"]["all"]; LF = c["env"]["fact_tokens"]
    add("SUMMARY, " + ("TINY, random models: the numbers mean nothing" if TINY else "right/asked (95% range in %)"))
    if c:
        n = c["now"]; add(f"CHECK of 24, published > now. Full, Wikipedia, 24 codes, 32k 65k 131k: {' '.join(map(str, PUB['full_wiki_24']))} > {' '.join(map(str, n['full_wiki_24']))}. Surprise at 65k, filler, Wikipedia: 22 0 > {n['novel_filler_6']} {n['novel_wiki_6']}. {'Same setup.' if c['same'] else 'NOT THE SAME.'}")
    # run 1
    per = lambda r, M: [(v.count(str(r["all"])), len(v)) for v in r["hits"][str(M)]]; R1 = {}; marks = CFG["marks1"]; last = marks[-1]
    for m, n in (("full", 6), ("full", 1), ("full", 24), ("novel", 6)):
        for k in ("filler", "wiki"):
            r = load(f"r1_{m}_{n}_{k}"); r2 = load(f"r1_{m}_{n}b_{k}") if n == 1 else None
            if r: R1[m, n, k] = {M: per(r, M) + (per(r2, M) if r2 else []) for M in marks}
    if R1: add("RUN 1 codes found after " + ", ".join(map(kt, marks)))
    for (m, n, k), v in R1.items(): add(f" {name(m)}, {n} code{'s' * (n > 1)}, {'Wikipedia' if k == 'wiki' else k}: " + ", ".join(show(v[M]) for M in marks))
    both = [n for n in (6, 1, 24) if ("full", n, "filler") in R1 and ("full", n, "wiki") in R1 and len(R1["full", n, "filler"][last]) == len(R1["full", n, "wiki"][last])]
    if both: add(f" Full, filler minus Wikipedia at {kt(last)}, points: " + ", ".join(f"{n} code{'s' * (n > 1)} {paired(R1['full', n, 'filler'][last], R1['full', n, 'wiki'][last])}" for n in both))
    for M in marks:
        for n in both: more(f"Run 1, full cache, filler minus Wikipedia at {kt(M)}, {n} codes: {paired(R1['full', n, 'filler'][M], R1['full', n, 'wiki'][M], True)} points")
    for k in ("filler", "wiki"):
        a, b = load(f"r1_full_1_{k}"), load(f"r1_full_24_{k}")
        if a and b: (add if k == "wiki" else more)(f" Full, {'Wikipedia' if k == 'wiki' else k}, the same {len(a['hits'][str(last)])} codes alone > among 24: " + ", ".join(f"{kt(M)} {total(a['hits'][str(M)])[0]} > {total([v[0] for v in b['hits'][str(M)]])[0]}" for M in marks))
    r = load("r1x_far_filler")
    if r: add(" Full, 6 codes, filler, further: " + (", ".join(f"{kt(M)} {show(per(r, M))}" for M in CFG["far"]) if "hits" in r else "not run, " + r["skipped"]))
    # run 3. Position 0 is the published one and only a check: the shares are over the others
    R3 = {m: r for m in ["recent", "sinks", "h2o", "sharp", "novel", "cluster", "full"] if (r := load("r3_" + m))}; ds, offs = CFG["dists"], CFG["offs"][1:]
    if R3:
        b3 = {m: {d: bits3(r, d)[1:] for d in ds} for m, r in R3.items()}; tx = lambda b: [(int(v), len(b)) for v in b.sum(0)]; expect = lambda m, d: 100 * np.mean([seen(m, d, x) == 2 for x in offs]); row = lambda v: " ".join(f"{x:.0f}" for x in v)
        wide = max((v := rng(tx(b3[m][d])))[1] - v[0] for m in R3 for d in ds); add(f"RUN 3 code recalled, %, {CFG['rows3']} texts x {len(offs)} positions (no range wider than {100 * wide:.0f} points)"); add(" tokens back: " + row(ds))
        for m in R3: add(f" {name(m)}: " + row(100 * b3[m][d].mean() for d in ds))
        add(" By arithmetic, Recent and Anchors: " + row(expect("sinks", d) for d in ds)); add(" By arithmetic, the other four: " + row(expect("h2o", d) for d in ds)); small = [m for m in R3 if m != "full"]; four = [m for m in small if KEEPS[m] == 124]
        add(f" At 192 back ({expect('h2o', 192):.0f}% by arithmetic): " + ", ".join(f"{name(m)} {show(tx(b3[m][192]))}" for m in four))
        def group(m, cls): sel = [(d, i) for d in ds if d <= 512 for i, x in enumerate(offs) if seen(m, d, x) == cls]; return show(tx(np.array([b3[m][d][i] for d, i in sel]))) if sel else "none"
        add(" Code wholly out of the newest part, to 512 back: " + ", ".join(f"{name(m)} {group(m, 0)}" for m in four)); more("Run 3, code wholly out of the newest part, up to 512 back: " + ", ".join(f"{name(m)} {group(m, 0)}" for m in small)); more("Run 3, code cut by the edge of the newest part: " + ", ".join(f"{name(m)} {group(m, 1)}" for m in small)); more("Run 3, code wholly in the newest part: " + ", ".join(f"{name(m)} {group(m, 2)}" for m in small))
        for m, r in R3.items():
            more(f"Run 3, {name(m)}: " + ", ".join(f"{d}: {show(tx(b3[m][d]))}" for d in ds))
            if r["in_view"]: more(f"Run 3, {name(m)}, mean share of the code's digits in view, over layers and heads: " + ", ".join(f"{d}: {np.mean(r['in_view'][str(d)][1:]):.0%}" for d in ds))
        if not TINY:
            bad = [f"{name(m)} at {d}: {p} > {int(bits3(r, d)[0].sum())}" for m, r in R3.items() for d, p in zip(PUB["dist_d"], PUB["dist"][m]) if abs(p - int(bits3(r, d)[0].sum())) > 2]
            add(" Published position, of 64, published > now: " + ("; ".join(bad[:3]) + (f"; and {len(bad) - 3} more" if len(bad) > 3 else "") if bad else "all within 2"))
    # run 2
    R2 = {(m, w): r["by_n"] for w in ("same", "different") for m in ("novel", "full") if (r := load(f"r2_{m}_{w}"))}; ns = [str(n) for n in CFG["ns2"]]; ok = lambda r, n: marks_right(r[n]["pick"], r[n]["right"]); mix = []
    if R2: add(f"RUN 2 right colour after {kt(CFG['len2'])} with {', '.join(ns)} odd sentences (guessing 12.5%)")
    for (m, w), r in R2.items(): add(f" {w} wording, {name(m)}: " + ", ".join(show(ok(r, n)) for n in ns))
    for m in ("novel", "full"):
        a, b = R2.get((m, "different")), R2.get((m, "same"))
        if a and b: (add if m == "novel" else more)(f" {name(m)}, different minus same wording, points: " + ", ".join(paired(ok(a, n), ok(b, n)) for n in ns))
    for w in ("same", "different"):
        a, b = R2.get(("novel", w)), R2.get(("full", w))
        if a and b: more(f"Run 2, {w}, Surprise minus Full: " + ", ".join(paired(ok(a, n), ok(b, n), True) for n in ns))
        if a:
            z = {"1": [0, 0], "0": [0, 0]}
            for n in ns:
                for p, q, h in zip(*(a[n][k] for k in ("pick", "right", "held"))):
                    for x, y, i in zip(p, q, h): z[i][0] += x == y; z[i][1] += 1
            add(f" {w}, still in Surprise: " + ", ".join(show([(v.count("1"), len(v)) for v in a[n]["held"]]) for n in ns) + f". Right if held {z['1'][0]}/{z['1'][1]}, if not {z['0'][0]}/{z['0'][1]}")
    for (m, w), r in R2.items():
        k = n = 0; e = 0.
        for N in ns[1:]:
            for p, q in zip(r[N]["pick"], r[N]["right"]):
                for x, y in zip(p, q):
                    if x != y: n += 1; oth = set(q) - {y}; k += x in oth; e += len(oth) / 7
        mix.append(f"{w} {name(m)} {k}/{n} ({e:.0f})")
    if mix: add(" Wrong, and it names another hidden colour (by chance): " + ", ".join(mix))
    if ("novel", "same") in R2 and not TINY: add(" The published 32 texts, published > now: " + ", ".join(f"{p} > {sum(v[0] for v in ok(R2['novel', 'same'], n)[:32])}" for p, n in zip(PUB["odd_many"], ns)))
    for (m, w), r in R2.items():
        if w == "different": more(f"Run 2, one sentence, right by wording 1 to 8, of {CFG['rows2'] // 8} each, {name(m)}: " + " ".join(str(sum(r["1"]["pick"][b] == r["1"]["right"][b] for b in range(CFG["rows2"]) if b % CFG["bs2"] // (CFG["bs2"] // 8) == k)) for k in range(8)))
    # run 4
    R4, marks = {}, CFG["marks4"]; got = {m: [r for s in range(0, CFG["rows4"], CFG["bs4"]) if (r := load(f"r4_{m}_{s}"))] for m in ("novel", "sinks", "full")}
    for m, rs in got.items():
        if rs: R4[m] = {M: [(sum(v == str(j) for j, v in enumerate(w)), 6) for r in rs for w in r["pick"][str(M)]] for M in marks}
    if R4: add(f"RUN 4 7B, reworded facts from the first {kt(CFG['len4'])}, asked after " + ", ".join(map(kt, marks)) + " (guessing 17%)")
    for m, r in R4.items(): add(f" {name(m)}: " + ", ".join(show(r[M]) for M in marks))
    for b in ("sinks", "full"):
        if "novel" in R4 and b in R4 and len(R4["novel"][marks[0]]) == len(R4[b][marks[0]]): add(f" Surprise minus {name(b)}: " + ", ".join(paired(R4["novel"][M], R4[b][M]) for M in marks)); more(f"Run 4, Surprise minus {name(b)}: " + ", ".join(paired(R4["novel"][M], R4[b][M], True) for M in marks))
    if "novel" in R4:
        z = {M: [(v == str(j), h == "1") for r in got["novel"] for w, hh in zip(r["pick"][str(M)], r["held"][str(M)]) for j, (v, h) in enumerate(zip(w, hh))] for M in marks}
        add(" name and place still in Surprise: " + ", ".join(show([(w.count("1"), 6) for r in got["novel"] for w in r["held"][str(M)]]) for M in marks)); more("Run 4, Surprise right if held: " + ", ".join(f"{sum(a for a, h in z[M] if h)}/{sum(h for _, h in z[M])}" for M in marks) + "; if not held: " + ", ".join(f"{sum(a for a, h in z[M] if not h)}/{sum(not h for _, h in z[M])}" for M in marks))
    if R4 and not TINY: add(" At 4k, published of 192 > now: " + ", ".join(f"{name(m)} {PUB['reworded'][m]} > {sum(v[0] for v in r[marks[0]])}/{6 * len(r[marks[0]])}" for m, r in R4.items()) + " (Full: half the texts are others)")
    parts = [(k, load(k)) for k, *_ in PARTS]; bad = [k for k, r in parts if r and r.get("finite") is False]
    add(f"{sum(bool(r) for _, r in parts)} of {len(parts)} parts, {sum(r['secs_total'] for _, r in parts if r) / 60:.0f} min." + (f" INVALID NUMBERS in {bad}." if bad else ""))
    s = "\n".join(o); (OUT / "summary.txt").write_text(s + "\n"); (OUT / "tables.txt").write_text(s + "\n\nMORE (p: signs flipped at random over texts)\n" + "\n".join(every) + "\n"); return s


# ---------------------------------------------------------------- the order, the clock, the files
MEMO = {}
def load(k):
    f = OUT / f"{k}.json"
    if k not in MEMO and f.exists(): MEMO[k] = json.loads(f.read_text())
    return MEMO.get(k)
def save(k, r):
    MEMO.pop(k, None); t = OUT / f"{k}.tmp"; t.write_text(json.dumps(r, separators=(",", ":"))); t.rename(OUT / f"{k}.json")
def pack():
    """All results in one small file."""
    b = gzip.compress(json.dumps({f.stem: json.loads(f.read_text()) for f in sorted(OUT.glob("*.json"))}, separators=(",", ":")).encode(), 9, mtime=0); (OUT / "all.json.gz").write_bytes(b); return b
# name, run, minutes expected on an A100, what to do
PARTS = [("check", 0, 2, part_check),
         ("r1_full_6_filler", 1, 2.5, lambda: part_1("full", 6, "filler")), ("r1_full_6_wiki", 1, 2.5, lambda: part_1("full", 6, "wiki")),
         ("r1_novel_6_filler", 1, .6, lambda: part_1("novel", 6, "filler")), ("r1_novel_6_wiki", 1, .6, lambda: part_1("novel", 6, "wiki")),
         ("r1_full_1_filler", 1, 2.5, lambda: part_1("full", 1, "filler")), ("r1_full_1_wiki", 1, 2.5, lambda: part_1("full", 1, "wiki")),
         ("r1_full_24_filler", 1, 2.5, lambda: part_1("full", 24, "filler")), ("r1_full_24_wiki", 1, 2.5, lambda: part_1("full", 24, "wiki"))]
PARTS += [("r3_" + m, 3, 1.4, lambda m=m: part_3(m)) for m in ["sinks", "novel", "h2o", "sharp", "recent", "cluster", "full"]]
PARTS += [(f"r2_{m}_{w}", 2, 1.3, lambda m=m, w=w: part_2(m, w == "different")) for w in ("same", "different") for m in ("novel", "full")]
PARTS += [("r1_full_1b_filler", 1, 2.5, lambda: part_1("full", 1, "filler", True)), ("r1_full_1b_wiki", 1, 2.5, lambda: part_1("full", 1, "wiki", True))]      # texts 9 to 16
def part4_list(): return [(f"r4_{m}_{s}", 4, 4 if m == "full" else 2.3, lambda m=m, s=s: part_4(m, s)) for s in range(0, CFG["rows4"], CFG["bs4"]) for m in ("novel", "sinks", "full")]
LAST = [("r1x_far_filler", 5, 9, part_far)]

def main():
    global TINY, OUT, PARTS, SHRINK
    p = argparse.ArgumentParser(); p.add_argument("--tiny", action="store_true"); p.add_argument("--only", default="1,2,3,4,5"); p.add_argument("--summary", action="store_true"); p.add_argument("--copy", action="store_true")
    p.add_argument("--budget", type=float, default=90, help="minutes for all parts together; 0 = no limit"); p.add_argument("--out"); a = p.parse_args(); TINY = a.tiny
    here = Path(__file__).resolve().parent; OUT = Path(a.out) if a.out else here / ("out_tiny" if TINY else "out"); OUT.mkdir(parents=True, exist_ok=True); work = here / "work"
    if TINY: CFG.update(TINY_CFG)
    PARTS += part4_list() + LAST; torch.manual_seed(0)
    if a.summary or a.copy:
        print(summary())
        if a.copy: print("\nBEGIN\n" + base64.b64encode(pack()).decode() + "\nEND")
        return
    if not TINY:
        if DEV == "cpu": raise SystemExit("No GPU. In Colab: Runtime > Change runtime type > A100. (Or run with --tiny.)")
        work.mkdir(exist_ok=True); say(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30), "GiB, torch", torch.__version__)
        if "4" in a.only and any(not load(k) for k, r, *_ in PARTS if r == 4):       # fetch the 7B while the other runs go on
            subprocess.Popen([sys.executable, "-c", f"from huggingface_hub import snapshot_download as d; d('{BIG}', allow_patterns=['*.json', '*.safetensors', '*.txt'])"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t = time.time(); load_text(work); lost = time.time() - t; say(f"{len(NAMES)} names, {len(COLOURS)} colours, {len(PEOPLE)} people, a fact is {LF} tokens, {len(WIKI):,} tokens of Wikipedia")
    assert len(COLOURS) == 8 and (TINY or LF == 15), "the tokenizer cuts the facts differently from the published run"
    want = {0} | {int(v) for v in a.only.split(",")}; spent = lambda: (lost + sum(r["secs_total"] for k, *_ in PARTS if (r := load(k)))) / 60; failed = []      # lost: loading the text, and parts that failed
    def pace(run):
        """How much slower than expected this run has been so far."""
        done = [(r["secs_total"] / 60, e) for q, u, e, _ in PARTS if u == run and (r := load(q)) and "skipped" not in r]; return min(5, sum(x for x, _ in done) / sum(y for _, y in done)) if done else 1
    for k, run, est, f in PARTS:
        if run not in want or load(k): continue
        if a.budget and not TINY and spent() + est * pace(run) > a.budget: say(f"left out for time: {k} (about {est * pace(run):.0f} min, {spent():.0f} of {a.budget:.0f} used)"); continue
        say(f"--- {k} (about {est * pace(run):.1f} min)"); t = time.time()
        while True:
            fault = ""
            try: r = f()
            except SystemExit: raise
            except Exception as x: fault = type(x).__name__; traceback.print_exc()
            tidy()                                    # here and not in the except block, where the failed part would still hold its memory
            if fault != "OutOfMemoryError" or SHRINK >= 8: break
            SHRINK *= 2; say(f"out of memory in {k}: once more, with 1/{SHRINK} of the texts at a time")
        if fault: failed.append(k); lost += time.time() - t; say(f"FAILED: {k}. Going on with the next part; start again to retry it."); continue
        r["secs_total"] = round(time.time() - t, 1); save(k, r); tidy()
        try: summary(); pack()                        # so that there is a summary whenever you stop; a fault in it must not end the run
        except Exception: traceback.print_exc()
        say(f"saved {k}, {r['secs_total']:.0f} s. Left: about {sum(e * pace(u) for q, u, e, _ in PARTS if u in want and not load(q)):.0f} min")
    print("\n" + summary()); pack(); size = sum(q.stat().st_size for q in OUT.glob("*") if q.is_file()); print(f"\n{len((OUT / 'summary.txt').read_text()):,} characters. Files in {OUT.name}/: {size / 1024:.0f} KB, all.json.gz alone {(OUT / 'all.json.gz').stat().st_size / 1024:.0f} KB" + (f". FAILED: {failed}" if failed else ""))
if __name__ == "__main__": main()
