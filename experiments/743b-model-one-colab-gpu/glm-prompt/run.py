"""How far does the untrained GLM-5.4 get when it sees examples in the prompt, or may think first?

Same 308 messages, same 185 GB file, same llama.cpp and settings as the published check (run2/llama_check.py), without the LoRA.
  names    only the 77 names, thinking off (published: 238 of 308 in llama.cpp, 235 in Unsloth)
  near     names + the 16 most similar of the 1,232 training messages, with their right names, thinking off
  random   names + 16 random training messages, thinking off
  think    only the names, short thinking on
python run.py                everything, in that order; run it again after a stop and it goes on where it was
python run.py --tiny         the whole path on a CPU with a random model of the same kind, 12 messages
python run.py --summary      only print the summary of what is there
It prints scores and times, never a message or a class name."""
import argparse, collections, glob, hashlib, json, os, random, signal, subprocess, sys, time, urllib.request
import numpy as np
from lora_task import ASK, add_batch, banking as messages, compare, done_batches, lenient, wilson

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--tiny", action="store_true"); ap.add_argument("--summary", action="store_true")
ap.add_argument("--minutes", type=float, default=90, help="stop asking after this many minutes of questions, counted over all restarts")
ap.add_argument("--force", action="store_true", help="go on even if the setup check fails")
ap.add_argument("--server", default=os.environ.get("LLAMA_SERVER") or next((p for p in ("/content/llama.cpp-plain/build/bin/llama-server", "/content/llama.cpp/build/bin/llama-server") if os.path.exists(p)), "llama-server"))
ap.add_argument("--model-dir", nargs="+", default=["/content/glm54-uncensored", "/content/glm54"]); ap.add_argument("--port", type=int, default=8098)
a = ap.parse_args()
FILE = "GLM-5.4-Uncensored-GSQ-RCO-IQ1_M-0000%d-of-00005.gguf"      # the file behind all published numbers of this post. The loop test uses another one (GLM-5.4-GSQ-RCO)
signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))         # so that "kill" also stops the server and frees the card
OUT = os.path.join(HERE, "out_tiny" if a.tiny else "out"); RAW = os.path.join(HERE, "raw_tiny" if a.tiny else "raw")   # raw/ holds the answers as text and stays on the machine
os.makedirs(OUT, exist_ok=True); os.makedirs(RAW, exist_ok=True)
K, SEED, GROUP, CAP, MAX_ANSWER = 16, 0, 14, 40 if a.tiny else 1024, 20      # 20 answer tokens, as published
PARTS = ["names", "near", "random", "think"]
say = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)


def save(name, obj):
    f = os.path.join(OUT, name + ".json")
    with open(f + ".tmp", "w") as h: json.dump(obj, h, separators=(",", ":"))
    os.replace(f + ".tmp", f)


def load(name):
    f = os.path.join(OUT, name + ".json"); return json.load(open(f)) if os.path.exists(f) else None


# ---- 1. data, the 16 nearest and the vote: no GPU needed
PUB = json.load(open(os.path.join(HERE, "published.json")))
names, train, _, test = messages()
assert hashlib.sha256(json.dumps([names, train, test]).encode()).hexdigest() == PUB["data_sha256"], "these are not the published 308 and 1,232 messages"
place = {l: i for i, l in enumerate(names)}; truth = [place[l] for _, l in test]; train_y = [place[l] for _, l in train]
N = 12 if a.tiny else len(test)


def nearest():
    """Cosine similarity of tf-idf counts of words, word pairs and groups of 2 to 5 letters, fitted on the 1,232 training messages only."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_union
    f = make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)).fit([t for t, _ in train])
    s = np.asarray((f.transform([t for t, _ in test]) @ f.transform([t for t, _ in train]).T).todense()) / 2
    order = np.argsort(-s, axis=1, kind="stable")[:, :K]
    return order.tolist(), np.take_along_axis(s, order, 1).round(4).tolist()


def vote(ids, sims):
    """The name most of the neighbours carry; a tie goes to the name with the larger summed similarity."""
    n, s = collections.Counter(), collections.Counter()
    for j, x in zip(ids, sims): n[train_y[j]] += 1; s[train_y[j]] += x
    return max(n, key=lambda l: (n[l], s[l]))


near_ids, near_sims = nearest()
votes = [vote(i, s) for i, s in zip(near_ids, near_sims)]
has_name = [t in {train_y[j] for j in ids} for t, ids in zip(truth, near_ids)]
random_ids = [random.Random(f"{SEED}-{i // GROUP}").sample(range(len(train)), K) for i in range(len(test))]   # 22 draws, 14 messages in a row share one
save("neighbours", dict(near=near_ids, similarity=near_sims, random=random_ids[::GROUP], vote=votes, right_name_is_there=[int(x) for x in has_name]))

# ---- 2. prompts. Published order: instruction, names, message. The examples go between the names and the message
RULE = ASK[:ASK.index("Message: {text}")].format(labels="\n".join("- " + l for l in names))
START, END, OPEN = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>", "<|assistant|><think></think>", "<|assistant|><think>"
THINK = [START, OPEN]                                                 # replaced by what the model's own template makes, once the server runs
examples = lambda ids: "Examples:\n\n" + "".join(f"Message: {train[j][0]}\nIntent: {train[j][1]}\n\n" for j in ids)
assert RULE + "Message: " + test[0][0] == ASK.format(labels="\n".join("- " + l for l in names), text=test[0][0])


def prompt(part, i):
    """(the part that stays the same from message to message, the rest)"""
    mine = "Message: " + test[i][0]
    if part == "near": return START + RULE, examples(near_ids[i][::-1]) + mine + END          # most similar one last, next to the message
    if part == "random": return START + RULE + examples(random_ids[i]), mine + END
    if part == "think": return THINK[0] + RULE, mine + THINK[1]
    return START + RULE, mine + END


# ---- 3. the server, with the flags of the published check
def call(path, body=None, timeout=1800):
    r = urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", json.dumps(body).encode() if body is not None else None, {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())


def ask(text, n=MAX_ANSWER, cache=True):
    return call("/completion", dict(prompt=text, n_predict=n, temperature=0, cache_prompt=cache, return_tokens=True))


def start():
    if a.tiny:
        model, flags = os.path.join(HERE, "tiny.gguf"), ["-c", "8192", "-dev", "none", "-ngl", "0", "-fit", "off", "-t", str(min(8, max(1, (os.cpu_count() or 1) // 4))), "--no-repack"]
    else:
        found = [f for d in a.model_dir for f in sorted(glob.glob(f"{d}/**/{FILE % 1}", recursive=True))]
        if not found: sys.exit(f"{FILE % 1} is not in {' or '.join(a.model_dir)}. Run setup.sh. The file of the loop test is another model and can't be used here")
        model = found[0]; size = sum(os.path.getsize(f) for f in (model.replace(FILE % 1, FILE % k) for k in range(1, 6)) if os.path.exists(f))
        if not 184_987_115_584 <= size < 185_500_000_000: sys.exit(f"the 5 files of the model have {size / 1e9:.2f} GB together, not 185. Run setup.sh again")
        used = lambda: int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()[0])
        for _ in range(12):
            if used() < 500: break
            time.sleep(10)
        else: sys.exit(f"{used()} MiB of the card are in use. Stop the other program first:\n" + subprocess.run("nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv", shell=True, capture_output=True, text=True).stdout)
        ram = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 2**20
        if ram < 95: sys.exit(f"only {ram:.0f} GiB of RAM are free, this needs about 90")
        blocks = "|".join(map(str, [*range(3, 26), *range(61, 78)]))
        flags = ["-c", "8192", "-ngl", "999", "-fit", "off", "-t", "24", "-lm", "none", "-ot", rf"blk\.({blocks})\.ffn_(up|down|gate)_exps=CPU"]
    log = os.path.join(RAW, "server.log"); t0 = time.time(); say("loading the model" + ("" if a.tiny else ", about 10 minutes"))
    srv = subprocess.Popen([a.server, "-m", model, "--host", "127.0.0.1", "--port", str(a.port), "-np", "1", "-cram", "0", *flags], stdout=open(log, "w"), stderr=subprocess.STDOUT)
    while True:
        if srv.poll() is not None: sys.exit("the server stopped:\n" + open(log, errors="replace").read()[-1500:])
        try:
            if call("/health", timeout=5).get("status") == "ok": break
        except Exception: pass
        if time.time() - t0 > 2400: srv.kill(); sys.exit("the server did not start in 40 minutes")
        time.sleep(1)
    say(f"loaded in {time.time() - t0:.0f} s" + ("" if a.tiny else f", {used()} MiB on the card")); return srv


# ---- 4. one message
def split_answer(tokens, close):
    """(tokens before the first </think>, tokens after it), or (all tokens, None) if the model never closed its thinking."""
    if close not in tokens: return tokens, None
    k = tokens.index(close); return tokens[:k], tokens[k + 1:]


def one(part, i, cache=True):
    same, rest = prompt(part, i); t0 = time.time(); r = ask(same + rest, CAP if part == "think" else MAX_ANSWER, cache); t = r["timings"]
    rec = dict(read=t["prompt_n"], reused=t.get("cache_n", 0), wrote=t["predicted_n"], text=r["content"])
    if part == "think":
        before, after = split_answer([x for x in r["tokens"] if x not in STOPS], CLOSE); rec["thought"] = len(before)
        if after is not None and r.get("stop_type") == "limit" and len(after) < MAX_ANSWER: after = None      # ran out of room inside the answer
        rec["cut"] = after is None
        if after is None: rec["answer"] = ask([same + rest, *before, CLOSE])["content"]                         # close it and ask for the answer
        else: rec["answer"] = call("/detokenize", dict(tokens=after[:MAX_ANSWER]))["content"]                   # at most 20 tokens count, as in the other conditions
    else: rec["answer"] = r["content"]
    rec["s"] = round(time.time() - t0, 2); return rec


pick = lambda s: place.get(s.strip(), -1)
soft = lambda s: place.get(lenient(s, names), -1)


def finish(part, have):
    rows = [have[i] for i in sorted(have)]; ids = sorted(have)
    save(part, dict(part=part, finished=len(ids) == N, ids=ids, answer=[pick(r["answer"]) for r in rows], lenient=[soft(r["answer"]) for r in rows], read=[r["read"] for r in rows], reused=[r["reused"] for r in rows],
                    wrote=[r["wrote"] for r in rows], seconds=[r["s"] for r in rows], **(dict(thought=[r["thought"] for r in rows], cut=[int(r["cut"]) for r in rows]) if part == "think" else {})))


def answers(part):
    """What raw/ holds, read only, so that --summary is safe while the run is going."""
    f = os.path.join(RAW, part + ".jsonl"); return {i: v for l in open(f) if l.endswith("\n") for i, v in json.loads(l)} if os.path.exists(f) else {}


def run(part, deadline):
    f = os.path.join(RAW, part + ".jsonl"); have = done_batches(f); t0 = time.time(); new = 0
    if time.time() > deadline: return say(f"{part}: no time left")
    check = 6 if a.tiny else 60
    if part == "names" and len(have) >= check: gate({i: have[i] for i in range(check)})     # after a restart
    if part != "think" and not have:                                                      # does reusing the constant part change an answer? (published check: no)
        plain = [one(part, i, cache=False)["answer"] for i in range(3 if a.tiny else 6)]
    else: plain = []
    group = None
    for i in range(N):
        if i in have: continue
        if time.time() > deadline: say(f"{part}: out of time after {len(have)} messages"); break
        same, _ = prompt(part, i)
        if same != group: ask(same, 1); group = same                                       # read the constant part once, so that the server keeps a restore point at its end
        have[i] = one(part, i); add_batch(f, [[i, have[i]]]); new += 1
        if part == "names" and len(have) == check: gate(have)
        if new % (4 if a.tiny else 50) == 0:
            per = (time.time() - t0) / new; say(f"{part}: {len(have)} of {N}, right {sum(pick(have[j]['answer']) == truth[j] for j in have)}, {per:.1f} s each, about {per * (N - len(have)) / 60:.0f} min left")
    if plain and all(i in have for i in range(len(plain))): say(f"{part}: same answer without reuse: {sum(have[i]['answer'] == p for i, p in enumerate(plain))} of {len(plain)}")
    if have: finish(part, have); summary(show=False)                                      # out/result.json is complete after every part


def gate(have):
    """Setup check on the first 60: the same question to the same file must mostly get the same answer as on 24 December."""
    n = len(have); same = sum(pick(have[i]["answer"]) == PUB["untrained_llama"][i] for i in have); say(f"SETUP CHECK: {same} of the first {n} answers are the published llama.cpp ones (need {round(.9 * n)})")
    if same < .9 * n and not (a.tiny or a.force): sys.exit("The setup is not the published one. Look at raw/names.jsonl and raw/server.log, or go on with --force.")


# ---- 5. summary
def line(label, ok, extra=""):
    lo, hi = wilson(sum(ok), len(ok)); return f"{label:<34}{sum(ok):>4} of {len(ok)}  {100 * sum(ok) / len(ok):5.1f}%  ({100 * lo:.0f} to {100 * hi:.0f}){extra}"


def verdict(c, up, same, down):
    """c = compare(old, new). Clearly up, clearly down, or in between."""
    lo, hi = c["diff_ci"]; return up if lo > 0 else down if hi < 0 else same


def summary(show=True):
    for p in PARTS:                                                                       # a stop half-way leaves answers in raw/ only: count them too
        have = answers(p)
        if have: finish(p, have)
    R = {p: load(p) for p in PARTS}; right = lambda xs, ids=range(N): [xs[k] == truth[i] for k, i in enumerate(ids)]; pub = lambda k, ids=range(N): [PUB[k][i] == truth[i] for i in ids]; L = []; res = {}
    L.append("Published, on the same messages"); L += [line("  " + t, pub(k)) for t, k in (("untrained, Unsloth", "untrained_unsloth"), ("untrained, llama.cpp", "untrained_llama"), ("fine-tuned, Unsloth", "tuned_unsloth"), ("fine-tuned, llama.cpp", "tuned_llama"), ("RoBERTa, run 1", "roberta_0"), ("RoBERTa, run 2", "roberta_1"))]
    v = [votes[i] == truth[i] for i in range(N)]; L.append("This run"); L.append(line("  vote of the 16 nearest, no model", v)); L.append(f"  right name among the 16 nearest: {sum(has_name[:N])} of {N}")
    title = dict(names="names only", near="names + 16 nearest", random="names + 16 random", think="names only, short thinking")
    for p in PARTS:
        r = R[p]
        if not r: L.append(f"  {title[p]}: not run"); continue
        ok = right(r["answer"], r["ids"]); med = lambda k: sorted(r[k])[len(r[k]) // 2]
        L.append(line("  " + title[p], ok, f"  lenient {sum(right(r['lenient'], r['ids']))}, {sum(r['seconds']) / len(ok):.1f} s each, read {med('read')} + {med('reused')} reused" + (f", thinking tokens: middle {med('thought')}, most {max(r['thought'])}, cut off {sum(r['cut'])}" if p == "think" else "") + ("" if r["finished"] else ", NOT FINISHED")))
    if R["names"]:
        ids = R["names"]["ids"]; L.append(f"SETUP CHECK, answers the same as published: llama.cpp {sum(x == PUB['untrained_llama'][i] for x, i in zip(R['names']['answer'], ids))} of {len(ids)}, Unsloth {sum(x == PUB['untrained_unsloth'][i] for x, i in zip(R['names']['answer'], ids))} (those two agreed on 298 of 308)")

    def get(k):
        if k in PARTS: return dict(zip(R[k]["ids"], right(R[k]["answer"], R[k]["ids"]))) if R[k] else {}
        return dict(enumerate(v if k == "vote" else pub(k)))

    def pair(new, old):
        x, y = get(new), get(old); ids = [i for i in x if i in y]
        if not ids: return None
        c = compare([y[i] for i in ids], [x[i] for i in ids]); res[f"{new} - {old}"] = c; lo, hi = c["diff_ci"]
        L.append(f"  {new + ' - ' + old:<24}{100 * c['diff']:+6.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})  only {new} right {c['fixed']}, only {old} right {c['broken']}, p {c['p']:.2g}" + ("" if len(ids) == N else f", on {len(ids)} messages")); return c

    L.append("Differences in points, same messages, 95% range")
    gain, tuned, rival = pair("near", "names"), pair("near", "tuned_llama"), pair("near", "vote"); pair("near", "tuned_unsloth"); pair("near", "roberta_0"); close, form = pair("near", "random"), pair("random", "names"); t, tt = pair("think", "names"), pair("think", "tuned_llama"); pair("think", "near")
    if R["near"]:
        x = get("near"); y = get("names")
        for flag, word in ((True, "among"), (False, "not among")):
            ids = [i for i in x if has_name[i] == flag and i in y]
            if ids: L.append(f"  right name {word} the 16 ({len(ids)}): near {sum(x[i] for i in ids)}, names {sum(y[i] for i in ids)}, vote {sum(v[i] for i in ids)}")
    L.append("Outcome by the rules in plan.md")
    if gain:
        d, (lo, hi) = tuned["diff"], tuned["diff_ci"]
        helps = gain["diff_ci"][0] > 0
        code = ("N4 better than training" if lo > 0 else "N1 no difference from training seen" if hi >= 0 and d > -.03 else "N2 part of the way" if hi < 0 else "N5 helps, but can't tell if as much as training") if helps else "N6 it hurts" if gain["diff_ci"][1] < 0 else "N3 no clear help"
        L.append("  16 nearest: " + code + ("" if R["near"]["finished"] else " (NOT FINISHED, so far)") + "; against the vote: " + verdict(rival, "V1 the model adds to it", "V2 can't tell them apart", "V3 the vote is better"))
    if close: L.append("  nearness: " + verdict(close, "R1 it matters", "R2 can't tell", "R3 random is better") + "; random examples against names only: " + verdict(form, "they help too", "can't tell", "they hurt"))
    if t: L.append("  short thinking" + ("" if R["think"]["finished"] else " (NOT FINISHED, so far)") + ": " + verdict(t, "T1 helps", "T2 can't tell", "T3 hurts") + "; against training: " + verdict(tt, "better", "no difference seen" if tt["n"] >= 250 and tt["diff"] > -.03 else "can't tell", "still behind"))
    text = "\n".join(L)
    save("result", dict(settings=dict(k=K, seed=SEED, messages_per_random_draw=GROUP, thinking_cap=CAP, tiny=a.tiny), truth=truth[:N], vote=votes[:N], parts=R, pairs=res, summary=text))
    if show: say("SUMMARY"); print(text, flush=True); print(f"to copy out: {os.path.join(OUT, 'result.json')} and neighbours.json, {sum(os.path.getsize(os.path.join(OUT, f + '.json')) for f in ('result', 'neighbours')) / 1000:.0f} KB together", flush=True)


# ---- 6. go
if a.tiny: say("TINY: a random model and 12 messages, so the scores and the setup check mean nothing")
say(f"data as published; the vote of the 16 nearest gets {sum(x == y for x, y in zip(votes, truth))} of {len(truth)}")
todo = [p for p in PARTS if not (load(p) or {}).get("finished")]
used_s = sum(r["s"] for p in PARTS for r in answers(p).values())
if todo and used_s >= 60 * a.minutes and not a.summary: say(f"{used_s / 60:.0f} minutes of questions are used up. To go on: --minutes {used_s / 60 + 30:.0f}"); todo = []
if todo and not a.summary:
    srv = start()
    try:
        call("/completion", dict(prompt="Hi", n_predict=4))
        close = call("/tokenize", dict(content="</think>", parse_special=True, add_special=False))["tokens"]; assert len(close) == 1, close; CLOSE = close[0]
        STOPS = {x for w in ("<|endoftext|>", "<|user|>", "<|observation|>") for x in call("/tokenize", dict(content=w, parse_special=True, add_special=False))["tokens"]}
        size = [len(call("/tokenize", dict(content="".join(prompt("names", i)), parse_special=True, add_special=False))["tokens"]) for i in range(N)]
        say("prompt lengths as published:", size == PUB["prompt_tokens"][:N])
        assert a.tiny or a.force or size == PUB["prompt_tokens"][:N], "the names-only prompt is not the published one"
        shown = call("/apply-template", dict(messages=[dict(role="user", content="Hi")], chat_template_kwargs=dict(reasoning_effort="low")))["prompt"]
        say("prompt with thinking is the expected one:", shown == START + "Hi" + OPEN)
        if shown != START + "Hi" + OPEN: assert shown.count("Hi") == 1, shown; THINK[:] = shown.split("Hi"); say("so 'think' uses what the model's own template makes:", repr(shown))
        long = max(len(call("/tokenize", dict(content="".join(prompt(p, i)), parse_special=True, add_special=False))["tokens"]) for p in ("near", "random") for i in range(N)); say("longest prompt with examples:", long, "tokens")
        deadline = time.time() + 60 * a.minutes - used_s
        for p in todo: run(p, deadline)
    finally:
        srv.terminate()
        try: srv.wait(120)
        except subprocess.TimeoutExpired: srv.kill()
summary()
