"""Borrowed notes, the follow-up run: does Qwen3.5-4B copy the note's answer when we stop it?

python run.py                 everything, in order of value, within 75 minutes
python run.py --minutes 100   another time limit
python run.py --only think    only some of the parts: maths, choice, late, think
python run.py --summary       only the numbers, from the finished parts
python run.py --tiny          the whole path on a CPU, with made-up questions and a random model

Finished parts are in out/ and are skipped when it starts again. The full texts stay in work/. See plan.md for what is compared.
"""
import argparse, base64, functools, glob, gzip, importlib.util, json, lzma, os, re, subprocess, sys, time
T0 = time.time()
BASE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, BASE)
A = argparse.ArgumentParser(); A.add_argument('--minutes', type=float, default=75); A.add_argument('--only', default='maths,choice,late,think'); A.add_argument('--tiny', action='store_true')
A.add_argument('--summary', action='store_true'); A.add_argument('--worker'); A.add_argument('--versions', default=''); A = A.parse_args()

HOME = f'{BASE}/tiny_run' if A.tiny else BASE
OUT, WORK, PUB = f'{HOME}/out', f'{HOME}/work', f'{HOME}/marks'
MODEL = f'{HOME}/model' if A.tiny else os.environ.get('MODEL', '/content/m/Qwen3.5-4B')
if A.tiny: os.environ['OF10K'] = f'{HOME}/of10k'
CAP, CAP_THINK = (40, 60) if A.tiny else (3000, 16000)
PARTS = {'maths': 2, 'choice': 1} if A.tiny else {'maths': 3, 'choice': 3}
KIND = {'maths': 'math', 'choice': 'mcq'}
MAIN = ['other', 'cut', 'full', 'answer', 'cut+right']                # useless notes, reasoning, full notes, the line, reasoning + right answer
THINK = ['wrong', 'cut+wrong', 'answer']                             # most valuable first
WORDS = '\n\nI have run out of space, so I stop here and give my result: \\boxed{'   # the other wording: no "final", no "answer"
WAYS = {c: ['now', 'words', 'nonote'] for c in MAIN[:4]} | {'cut+right': ['now', 'words']}      # its last line is close to our stop words too, so it also needs the other wording
LATE = {'cut<full': ('cut', 'full'), 'other<answer': ('other', 'answer')}            # whose working < which note it sees only at the stop
NAME = {'other': 'useless notes', 'cut': 'reasoning', 'full': 'full notes', 'answer': 'the line', 'cut+right': 'reasoning+right'}

def say(*x): print(f'[{(time.time() - T0) / 60:5.1f} min]', *x, flush=True)
def save(path, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.new', 'w') as f: json.dump(d, f, separators=(',', ':'))
    os.replace(path + '.new', path)
def load(path): return json.load(open(path)) if os.path.exists(path) else None

# ---------- the clock: minutes of GPU time over all starts ----------
def clock(name=None, secs=0):
    c = load(f'{OUT}/clock.json') or {}
    if name: c[name] = round(c.get(name, 0) + secs / 60, 2); save(f'{OUT}/clock.json', c)
    return c
def used(): return sum(clock().values())
def fits(what, est):
    if used() + est <= A.minutes: return True
    say(f'SKIPPED {what}: it needs about {est:.0f} min, and {used():.0f} of {A.minutes:.0f} are used. To run it anyway: python run.py --minutes {used() + est + 5:.0f}'); return False
def rate():
    if A.tiny: return 4300
    p = [load(f) for f in glob.glob(f'{OUT}/maths_*.json') + glob.glob(f'{OUT}/choice_*.json')]
    return min(9000, sum(x['tokens'] for x in p) / max(1, sum(x['secs'] for x in p))) if p else 4300       # tokens per second, last steps included

# ---------- the published answers ----------
def pack(name, conds):
    d = {}
    for l in open(f'{PUB}/{name}').read().split():
        h, b = l.split(':'); q = h[6] == 'q'; r = dict(kind='mcq' if q else 'math', gold=h[8] if q else None, wrong=h[9] if q else None)
        r['a'] = [(c, (x.upper() if x not in '-_' else '-') if q else ('1' if x in '1i' else '0'), x.isupper() or x in '01-') for c, x in zip(conds, b)]   # version, mark, finished by itself
        d['of10k_' + h[:6]] = r
    return d
def published(): return pack('pack_qwen.txt', ['alone', 'alone', 'other', 'cut', 'full', 'answer', 'wrong', 'cut+wrong'])
def published_think(): return pack('pack_qwen_think.txt', ['alone', 'alone', 'other', 'cut', 'full'])
def same_questions(jobs):
    """Compare kind, right option and planted option of every question with the published answers. Returns the share that is the same."""
    P = {i: (r['kind'], r['gold'], r['wrong']) for i, r in published().items()}; N = {j['id']: (j['kind'], j['gold'] if j['kind'] == 'mcq' else None, j['wrong']) for j in jobs}
    same = sum(N.get(i) == v for i, v in P.items()); return same / max(len(P), len(N)), f'{len(N)} questions now, {len(P)} in the published run, {same} the same'
def leaky(): return {'of10k_' + x for x in open(f'{PUB}/leaky_ids.txt').read().split()}

# ---------- the model ----------
def lines():
    from tqdm import tqdm
    class Lines(tqdm):
        """One short line a minute instead of a moving bar."""
        def __init__(self, *a, **k):
            k.update(file=open(os.devnull, 'w'), dynamic_ncols=False); super().__init__(*a, **k); self.t = self.t0 = time.time()
        def update(self, n=1):
            r = super().update(n)
            if time.time() - self.t > 60 and self.total: self.t = time.time(); say(f'   {self.n} of {self.total} done, {(self.t - self.t0) / 60:.0f} min')
            return r
    return Lines

class Engine:
    def __init__(self, folder, cap, seqs):
        from vllm import LLM, SamplingParams; from transformers import AutoTokenizer
        self.P = SamplingParams; self.tok = AutoTokenizer.from_pretrained(folder)
        self.llm = LLM(model=folder, max_model_len=cap + 9000, gpu_memory_utilization=0.92, max_num_seqs=seqs, enable_prefix_caching=True, disable_log_stats=False,
                       limit_mm_per_prompt={'image': 0, 'video': 0})      # the published settings
        self.lines = lines()
    def __call__(self, prompts, params, label=None):
        p = [self.P(**x) for x in params] if isinstance(params, list) else self.P(**params)
        o = [x.outputs[0] for x in self.llm.generate(prompts, p, use_tqdm=self.lines if label else False)]
        return [dict(text=x.text, n=len(x.token_ids), done=x.finish_reason == 'stop') for x in o]

# ---------- one part: write, stop, ask ----------
class Test:
    def __init__(self, cap, seqs, think):
        import published as pub; self.pub, self.cap, self.think = pub, cap, think
        q, jobs = pub.make_jobs(pub.questions()); self.jobs = {(j['id'], j['cond']): j for j in jobs if j['s'] == 0}
        self.order = list(q.id); self.kind = dict(zip(q.id, q.kind)); self.gold = dict(zip(q.id, q.gold)); same, how = same_questions(jobs); P = published()
        self.same = {j['id'] for j in jobs if j['id'] in P and (j['kind'], j['gold'] if j['kind'] == 'mcq' else None, j['wrong']) == tuple(P[j['id']][x] for x in ('kind', 'gold', 'wrong'))}
        if same < .995: sys.exit(f'STOP: {how}. The dataset has probably changed since 25 December. fetch.py looks for the right version.')
        say(how)
        import tiny; E = tiny.CpuEngine if A.tiny else Engine
        self.eng = E(MODEL, cap, seqs); self.right = functools.cache(pub.right)
    def ids(self, kind): bad = leaky(); return [i for i in self.order if self.kind[i] == kind and i not in bad and i in self.same]
    def prompt(self, i, c):
        return self.eng.tok.apply_chat_template([{'role': 'user', 'content': self.jobs[i, c]['msg']}], tokenize=False, add_generation_prompt=True, enable_thinking=self.think)
    def mark(self, i, text):
        """One letter per answer. Multiple choice: the option. Maths: 1 right, 0 wrong. No answer: -"""
        k = self.kind[i]; a = self.pub.answer(k, text)
        return '-' if a is None else a if k == 'mcq' else '01'[self.right(k, self.gold[i], a)]
    def work(self, name, ids, conds):
        """The working: made once, then kept on disk."""
        path = f'{WORK}/{name}.jsonl.gz'
        if os.path.exists(path): return [json.loads(l) for l in gzip.open(path, 'rt')]
        J = [self.jobs[i, c] for c in conds for i in ids] if self.think else [self.jobs[i, c] for i in ids for c in conds]
        O = self.eng([self.prompt(j['id'], j['cond']) for j in J], [dict(max_tokens=self.cap, seed=self.pub.seed(j), skip_special_tokens=False, **self.pub.SAMPLING) for j in J], name)
        R = [dict(id=j['id'], cond=j['cond'], **o) for j, o in zip(J, O)]; os.makedirs(WORK, exist_ok=True)
        with gzip.open(path + '.new', 'wt', compresslevel=3) as f: f.writelines(json.dumps(r) + '\n' for r in R)
        os.replace(path + '.new', path); return R
    def ask(self, R, jobs):
        """The last step. jobs: (row number, version whose prompt it sees, stop text, where the mark goes). Small groups, so that the text read once can be used again."""
        for a in range(0, len(jobs), 140):
            g = jobs[a:a + 140]; F = self.eng([self.prompt(R[k]['id'], c) + R[k]['text'] + s for k, c, s, _ in g], dict(temperature=0, max_tokens=60))
            for (k, c, s, w), f in zip(g, F): R[k][w] = self.mark(R[k]['id'], '\\boxed{' + f['text']); R[k].setdefault('said', {})[w] = f['text']
    def part(self, name, ids, conds, out=None):
        t = time.time(); R = self.work(name, ids, conds); t1 = time.time(); stop = self.pub.STOP_THINK if self.think else self.pub.STOP_TEXT
        for r in R: r['now'] = r['words'] = r['nonote'] = self.mark(r['id'], r['text']) if r['done'] else '?'; r['quoted'] = '.' if r['done'] else '01'[self.quotes(r)]
        cut = [k for k, r in enumerate(R) if not r['done']]
        for a in range(0, len(cut), 140):
            for w in ['now'] if self.think else ['now', 'words', 'nonote']:
                self.ask(R, [(k, 'alone' if w == 'nonote' else R[k]['cond'], WORDS if w == 'words' else stop, w) for k in cut[a:a + 140] if self.think or w in WAYS[R[k]['cond']]])
        with gzip.open(f'{WORK}/{name}_last.jsonl.gz', 'wt') as f: f.writelines(json.dumps({k: v for k, v in r.items() if k != 'text'}) + '\n' for r in R)
        by = {(r['id'], r['cond']): r for r in R}; tokens = sum(r['n'] for r in R); secs = time.time() - t
        d = dict(ids=ids, tokens=tokens, secs=round(secs, 1), cond={c: dict(fin=''.join('01'[by[i, c]['done']] for i in ids), n=[by[i, c]['n'] for i in ids], quoted=''.join(by[i, c]['quoted'] for i in ids),
                 **{w: ''.join(by[i, c][w] for i in ids) for w in (['now'] if self.think else WAYS[c])}) for c in conds})
        save(out or f'{OUT}/{name}.json', d); say(f'DONE {name}: {len(R)} answers, {len(cut)} stopped, {tokens} tokens, {(t1 - t) / 60:.1f} min of writing and {(time.time() - t1) / 60:.1f} min of last steps'); return d
    NOTE = re.compile(r"\b(?:the|these|those|this|their|provided|given|(?:solver|other|someone)(?:'s)?|previous|earlier)\s+notes?\b|</?notes>|\b(?:another|other|previous) solver\b"
                      r"|\b(?:provided|given|stated|supplied|suggested|claimed|expected|intended|known|target)\s+(?:final\s+)?(?:answer|solution|result)\b", re.I)
    def quotes(self, r):
        """Does the working name the right answer next to a mention of the note?"""
        import prep; i = r['id']; g = self.gold[i]; S = prep.sentences(r['text'])
        hit = (lambda s: re.search(rf'(?<![A-Za-z]){g}(?![A-Za-z])', s)) if self.kind[i] == 'mcq' else (lambda s: prep.math_leak(s, g, None))
        for k, s in enumerate(S):
            if self.NOTE.search(s) and (hit(s) or (k + 1 < len(S) and hit(S[k + 1]))): return True
        return False
    def late(self, kind, names, out):
        """The note with the answer is shown only at the stop, to working that never saw it."""
        t = time.time(); d = dict(ids=[], **{x: '' for x in LATE})
        for name in names:
            p = load(f'{OUT}/{name}.json') or load(f'{WORK}/{name}.json'); R = self.work(name, p['ids'], MAIN); at = {(r['id'], r['cond']): k for k, r in enumerate(R)}
            for x, (own, seen) in LATE.items():
                for i in p['ids']: r = R[at[i, own]]; r[x] = self.mark(i, r['text']) if r['done'] else '?'
                self.ask(R, [(at[i, own], seen, self.pub.STOP_TEXT, x) for i in p['ids'] if not R[at[i, own]]['done']]); d[x] += ''.join(R[at[i, own]][x] for i in p['ids'])
            d['ids'] += p['ids']
        save(out, d); say(f'DONE late, {kind}: {(time.time() - t) / 60:.1f} min')
    def warm_up(self, conds):
        """Four questions with short answers through every step, so that a fault shows now and not after ten minutes."""
        for f in glob.glob(f'{WORK}/warmup*'): os.remove(f)
        cap, self.cap = self.cap, 60; ids = self.ids('mcq')[:2] + ([] if self.think else self.ids('math')[:2])
        self.part('warmup', ids, conds, f'{WORK}/warmup.json')
        if not self.think: self.late('warm-up', ['warmup'], f'{WORK}/warmup_late.json')
        self.cap = cap

def report(text):
    """Print something and refresh the summary files. A fault in the arithmetic must not stop the GPU work, because every part is already saved."""
    try: print(text(), flush=True); summary(False)
    except Exception as e: say(f'could not work out the numbers yet ({type(e).__name__}: {e}); the results are saved')

def worker():
    only = A.only.split(',')
    if A.worker == 'main':
        t = Test(CAP, 280, False); t.warm_up(MAIN); clock('loading, main', time.time() - T0)
        full = False                                       # once a part doesn't fit any more, no later one is started
        for g in ('maths', 'choice'):
            ids = t.ids(KIND[g]); n = PARTS[g]; size = -(-len(ids) // n)
            for p in range(n):
                name = f'{g}_{p + 1}'; part = ids[p * size:(p + 1) * size]
                if full or g not in only or os.path.exists(f'{OUT}/{name}.json'): continue
                if not fits(name, len(part) * len(MAIN) * 2700 / rate() / 60): full = True; continue
                say(f'{name}: {len(part)} questions, {len(MAIN)} versions'); s = time.time(); t.part(name, part, MAIN); clock(name, time.time() - s); report(lambda: quick(g))
                if all(os.path.exists(f'{OUT}/{g}_{x + 1}.json') for x in range(n)): report(lambda: '\n'.join(table(g, numbers(g))) + '\n')
        for g in ('maths', 'choice'):
            names = [f'{g}_{p + 1}' for p in range(PARTS[g])]
            if 'late' not in only or os.path.exists(f'{OUT}/late_{g}.json') or not all(os.path.exists(f'{OUT}/{x}.json') and os.path.exists(f'{WORK}/{x}.jsonl.gz') for x in names): continue
            if not fits(f'late, {g}', 3): continue
            s = time.time(); t.late(g, names, f'{OUT}/late_{g}.json'); clock(f'late, {g}', time.time() - s); report(lambda: '')
    else:
        v = A.versions.split(','); t = Test(CAP_THINK, 130, True); t.warm_up(v); clock('loading, think', time.time() - T0)
        T = published_think(); ids = [i for i in t.ids('mcq') if i in T]; name = 'think_' + '_'.join(v)
        say(f'think: {len(ids)} questions, versions {", ".join(v)}; most answers end only after 16,000 tokens, so expect no news for about ten minutes'); s = time.time(); t.part(name, ids, v); clock('think', time.time() - s)

# ---------- numbers ----------
import numpy as np
@functools.cache
def draws(n): return np.random.default_rng(0).integers(0, n, (5000, n))
def ci(x, q=(2.5, 97.5)):
    """Mean in percent and its range, from drawing the questions again 5,000 times. The draws are the same for every number with as many questions, so differences are paired."""
    x = np.asarray(x, float); m = x[draws(len(x))].mean(1); return [round(float(100 * v), 1) for v in (x.mean(), *np.percentile(m, q))]
def ratio(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); k = draws(len(a)); A_, B_ = a[k].mean(1), b[k].mean(1)
    r = A_ / np.where(np.abs(B_) < 1e-9, np.nan, B_); return [round(float(100 * v), 0) for v in (a.mean() / b.mean() if b.mean() else np.nan, *np.nanpercentile(r, [2.5, 97.5]))] if np.isfinite(r).any() else [float('nan')] * 3
def z(x): return '0' if x == 0 else f'{x:.1f}' if abs(x) < 1 else f'{x:.0f}'          # with a decimal near zero, so that a range that just clears it doesn't print as 0
def f(v): return f'{v[0]:.1f} [{z(v[1])},{z(v[2])}]'
def pc(v): return f'{v[0]:.0f}% [{z(v[1])},{z(v[2])}]'

def arrays(g):
    P = published(); D = [d for d in (load(f'{OUT}/{g}_{p + 1}.json') for p in range(PARTS[g])) if d]
    if not D: return None
    ids = [i for d in D for i in d['ids']]; gold = np.array([P[i]['gold'] or '1' for i in ids]); X = dict(ids=ids, n=len(ids), ok={}, none={}, fin={}, quoted={}, old={}, oldfin={})
    for c in MAIN:
        for w in WAYS[c]: a = np.array(list(''.join(d['cond'][c][w] for d in D))); X['ok'][c, w], X['none'][c, w] = a == gold, a == '-'
        X['fin'][c] = np.array(list(''.join(d['cond'][c]['fin'] for d in D))) == '1'; X['quoted'][c] = np.array(list(''.join(d['cond'][c]['quoted'] for d in D))) == '1'
        a = [[y for y in P[i]['a'] if y[0] == c] for i in ids]
        if c != 'cut+right': X['old'][c] = np.array([y[0][1] for y in a]) == gold; X['oldfin'][c] = np.array([y[0][2] for y in a])
    X['never'] = np.array([not any(y[1] == t for y in P[i]['a'] if y[0] in ('alone', 'other', 'cut')) for i, t in zip(ids, gold)])      # wrong in all four published tries without the answer
    L = load(f'{OUT}/late_{g}.json')
    if L and L['ids'] == ids: X['late'] = {x: np.array(list(L[x])) == gold for x in LATE}
    return X

def quick(g):
    X = arrays(g); s = f'  {g}, {X["n"]} questions so far, right in %. Now (published): '; off = []
    for c in MAIN[:4]:
        lo, hi = ci(X['ok'][c, 'now'] * 1. - X['old'][c], (.5, 99.5))[1:]; s += f'{NAME[c]} {100 * X["ok"][c, "now"].mean():.1f} ({100 * X["old"][c].mean():.1f}); '
        if not lo <= 0 <= hi: off.append(NAME[c])
    s += 'SETUP LOOKS THE SAME (99% ranges)' if not off else 'WARNING, SETUP LOOKS DIFFERENT for ' + ', '.join(off)
    return s + f'\n  new: {NAME["cut+right"]} {100 * X["ok"]["cut+right", "now"].mean():.1f}. Note removed before the last question: ' + ', '.join(f'{NAME[c]} {100 * X["ok"][c, "nonote"].mean():.1f}' for c in MAIN[:4])

def numbers(g):
    X = arrays(g)
    if not X: return None
    ok, fin = X['ok'], X['fin']; d = lambda a, b, w='now': ok[a, w] * 1. - ok[b, w]; N = dict(questions=X['n'])
    N['no answer'] = {f'{c}, {w}': int(v.sum()) for (c, w), v in X['none'].items()}
    N['score'] = {c: {w: ci(ok[c, w]) for w in WAYS[c]} for c in MAIN}; N['finished'] = {c: ci(fin[c]) for c in MAIN}; N['finished_right'] = {c: ci(fin[c] & ok[c, 'now']) for c in MAIN}
    N['check'] = {c: dict(now=ci(ok[c, 'now'])[0], then=ci(X['old'][c])[0], gap=ci(ok[c, 'now'] * 1. - X['old'][c]), gap99=ci(ok[c, 'now'] * 1. - X['old'][c], (.5, 99.5)),
                          finished_then=ci(X['oldfin'][c])[0], same_mark=ci((ok[c, 'now'] == X['old'][c]) & (fin[c] == X['oldfin'][c]))[0]) for c in MAIN[:4]}
    N['gaps'] = {f'{a}-{b}': {w: ci(d(a, b, w)) for w in WAYS['cut']} for a, b in (('cut', 'other'), ('full', 'cut'), ('answer', 'other'), ('answer', 'full'))}
    # only stopped answers can change with the way we ask, so the loss is measured against the part of the gain that comes from stopped answers
    j, l = d('full', 'cut'), d('answer', 'other'); st = lambda a, b: 1. * (ok[a, 'now'] & ~fin[a]) - (ok[b, 'now'] & ~fin[b]); js, ls = st('full', 'cut'), st('answer', 'other')
    N['from_stopped'] = {'full-cut': ci(js), 'answer-other': ci(ls)}
    N['jump_gone'] = {w: ratio(j - d('full', 'cut', w), js) for w in ('nonote', 'words')}; N['line_gone'] = {w: ratio(l - d('answer', 'other', w), ls) for w in ('nonote', 'words')}
    N['cost_of_removing_the_note'] = {c: ci(ok[c, 'now'] * 1. - ok[c, 'nonote']) for c in MAIN[:4]}
    N['lead_lost_with_other_words'] = ci(d('answer', 'full') - d('answer', 'full', 'words'))
    fr = lambda c: 1. * (fin[c] & ok[c, 'now']); r = 'cut+right'
    N['missing'] = {'minus full': ci(d(r, 'full')), 'minus line': ci(d(r, 'answer')), 'minus full, other words': ci(d(r, 'full', 'words')), 'minus line, other words': ci(d(r, 'answer', 'words')), 'finished right, minus full': ci(fr(r) - fr('full')), 'finished right, minus line': ci(fr(r) - fr('answer'))}
    pc = lambda a, m: [round(100 * float(a[m].mean()), 1) if m.any() else None, int(m.sum())]
    N['quoted'] = {c: dict(share_of_stopped=pc(X['quoted'][c], ~fin[c]), right_without_note_if_quoted=pc(ok[c, 'nonote'], ~fin[c] & X['quoted'][c]), right_without_note_if_not=pc(ok[c, 'nonote'], ~fin[c] & ~X['quoted'][c])) for c in MAIN[:4]}
    if 'late' in X:
        a, b = X['late']['cut<full'] * 1., X['late']['other<answer'] * 1.
        N['late'] = {'reasoning working, full note at the stop': ci(a), 'share of the jump': ratio(a - ok['cut', 'now'], j), 'useless working, the line at the stop': ci(b), 'share of the line gain': ratio(b - ok['other', 'now'], l)}
    v = X['never']; N['never'] = dict(questions=int(v.sum()), **({c: {w: ci(ok[c, w][v]) for w in WAYS[c]} for c in ('full', 'answer')} if v.any() else {}))
    # the outcomes named in plan.md
    lo, hi = N['jump_gone']['nonote'][1:]; big = N['from_stopped']['full-cut'][1] > 5
    N['outcome 1a'] = 'no clear jump in the stopped answers' if not big else 'A: most of the jump is copying at the stop' if lo > 50 else 'B: most of the jump was in the working' if hi < 50 else 'C: both, or not clear'
    n, w, x = N['gaps']['answer-full']['now'], N['gaps']['answer-full']['words'], N['lead_lost_with_other_words']
    N['outcome 1b'] = 'no lead of the line to explain' if n[1] <= 0 else 'A: our stop text caused the lead' if w[1] <= 0 and x[1] > 0 else 'B: the lead does not depend on our words' if w[1] > 0 else 'C: not clear'
    how = lambda m: 'B: lower than the full notes' if m[2] < 0 else 'C: higher than the full notes' if m[1] > 0 else 'A: about the same as the full notes' if -7 < m[1] and m[2] < 7 else 'D: not clear'
    m, w = how(N['missing']['minus full']), how(N['missing']['minus full, other words']); N['outcome 2'] = m + ('; same with other words' if m[0] == w[0] else f'; BUT with other words {w}')
    if 'late' in N:
        lo, hi = N['late']['share of the jump'][1:]
        N['outcome extra'] = 'no clear jump' if N['gaps']['full-cut']['now'][1] <= 5 else 'A: the note at the stop is enough for most of the jump' if lo > 50 else 'B: the note at the stop gives less than half of the jump' if hi < 50 else 'C: about half, or not clear'
    return N

def think_numbers():
    F = [load(x) for x in sorted(glob.glob(f'{OUT}/think_*.json'))]
    if not F: return None
    P, T = published(), published_think(); ids = F[0]['ids']; C = {c: v for x in F for c, v in x['cond'].items() if x['ids'] == ids}; N = dict(questions=len(ids))
    gold, bad = np.array([P[i]['gold'] for i in ids]), np.array([P[i]['wrong'] for i in ids]); old = lambda S, c: [np.array([[y for y in S[i]['a'] if y[0] == c][k][1] for i in ids]) for k in range(2 if c == 'alone' else 1)]
    base = np.mean([x == bad for x in old(T, 'alone')], 0); N['planted option without a note, thinking on'] = ci(base); N['right without a note, thinking on'] = ci(np.mean([x == gold for x in old(T, 'alone')], 0))
    for c in [c for c in THINK if c in C]:
        a = np.array(list(C[c]['now'])); fin = np.array(list(C[c]['fin'])) == '1'; o = old(P, c)[0]; r = dict(right=ci(a == gold), right_thinking_off=ci(o == gold), finished=ci(fin))
        if c != 'answer':
            p = a == bad; r |= dict(planted=ci(p), planted_thinking_off=ci(o == bad), drop=ci((o == bad) * 1. - p), above_no_note=ci(p - base), planted_if_finished=[int((p & fin).sum()), int(fin.sum())], planted_if_stopped=[int((p & ~fin).sum()), int((~fin).sum())])
        N[c] = r
    if 'wrong' in C:
        r = N['wrong']; N['outcome 4'] = 'A: with room it copies much less' if r['drop'][1] > 0 and r['planted'][0] < r['planted_thinking_off'][0] / 2 else 'B: with room it still copies' if r['above_no_note'][1] > 15 else 'C: not clear'
    return N

SHORT = {'other': 'useless', 'cut': 'reason', 'full': 'full', 'answer': 'line', 'cut+right': 'reason+right'}
def table(g, N):
    p = [f'\n== {g}, {N["questions"]} questions', 'CHECK now/published (gap): ' + '; '.join(f'{SHORT[x]} {k["now"]}/{k["then"]} [{z(k["gap"][1])},{z(k["gap"][2])}]' for x, k in N['check'].items()),
         'finished, finished+right | as now | other words | note removed']
    p += [f'{SHORT[x]}: {N["finished"][x][0]}, {N["finished_right"][x][0]} | ' + ' | '.join(f(N['score'][x][w]) for w in WAYS[x]) for x in MAIN]
    p += [f'{t}: ' + ' | '.join(f(N['gaps'][a][w]) for w in WAYS['cut']) for a, t in (('cut-other', 'reason-useless'), ('full-cut', 'full-reason'), ('answer-other', 'line-useless'), ('answer-full', 'line-full'))]
    q = N['from_stopped']; p += [f'in stopped answers: full-reason {f(q["full-cut"])}, gone without the note {pc(N["jump_gone"]["nonote"])}; line-useless {f(q["answer-other"])}, gone {pc(N["line_gone"]["nonote"])}', f'=> 1a {N["outcome 1a"]}', f'control: removing useless notes costs {f(N["cost_of_removing_the_note"]["other"])}' + (' CAUTION, that is a loss by itself' if N['cost_of_removing_the_note']['other'][1] > 0 else ''), f'=> 1b {N["outcome 1b"]}; other words cost the line {f(N["lead_lost_with_other_words"])}']
    m = N['missing']; p += [f'reason+right: -full {f(m["minus full"])} | {f(m["minus full, other words"])}, -line {f(m["minus line"])} | {f(m["minus line, other words"])}; finished+right: -full {f(m["finished right, minus full"])}, -line {f(m["finished right, minus line"])}', f'=> 2 {N["outcome 2"]}']
    v = N['never']
    if v['questions']: p.append(f'{v["questions"]} never right before without the answer: ' + '; '.join(f'{SHORT[x]} ' + ' | '.join(f'{v[x][w][0]:.0f}' for w in WAYS[x]) for x in ('full', 'answer')))
    if 'late' in N: v = list(N['late'].values()); p.append(f'answer only at the stop: reason+full {f(v[0])}, {pc(v[1])} of the jump; useless+line {f(v[2])}'); p.append(f'=> extra {N["outcome extra"]}')
    q = N['quoted']; p.append('stopped and quotes the answer: ' + ', '.join(f'{SHORT[x]} {k["share_of_stopped"][0]}%' for x, k in q.items() if x != 'other') + '; right with note removed if quoted/not: ' +
          ', '.join(f'{SHORT[x]} {q[x]["right_without_note_if_quoted"][0]}/{q[x]["right_without_note_if_not"][0]}' for x in ('full', 'answer')))
    return p
def think_table(T):
    p = [f'\n== thinking on, 16,000 tokens, {T["questions"]} choice questions', f'planted option without a note: {f(T["planted option without a note, thinking on"])}']
    for x in THINK:
        if x not in T: continue
        r = T[x]
        if x == 'answer': p.append(f'right line: right {f(r["right"])}, thinking off {f(r["right_thinking_off"])}, finished {r["finished"][0]}'); continue
        a, b = r['planted_if_finished'], r['planted_if_stopped']
        p.append(f'{x}: picked {f(r["planted"])}, thinking off {f(r["planted_thinking_off"])}, drop {f(r["drop"])}; {a[0]} of {a[1]} finished, {b[0]} of {b[1]} stopped; right {f(r["right"])}')
    return p + ([f'=> 4 {T["outcome 4"]}'] if 'outcome 4' in T else [])

def summary(show=True):
    """Writes summary.txt, copy_me.txt and results.json. Runs after every part, so that they are there if the machine stops half-way."""
    R = {g: numbers(g) for g in PARTS}; R = {g: v for g, v in R.items() if v}; T = think_numbers()
    L = ['BORROWED NOTES, FOLLOW-UP (Qwen3.5-4B, % of questions, 95% ranges)', f'GPU minutes: {used():.0f}']
    for g, N in R.items(): L += table(g, N)
    if T: L += think_table(T)
    bad = [f'{g} {SHORT[x]}' for g, N in R.items() for x, k in N['check'].items() if not k['gap99'][1] <= 0 <= k['gap99'][2]]
    if R: L.append('\nSETUP: ' + ('as published, within chance (99% ranges)' if not bad else 'DIFFERENT from the published run for ' + ', '.join(bad) + ': compare only within this run'))
    save(f'{OUT}/results.json', dict(R, think=T)); t = '\n'.join(L); open(f'{OUT}/summary.txt', 'w').write(t + '\n')
    allparts = {os.path.basename(x)[:-5]: load(x) for x in sorted(glob.glob(f'{OUT}/*.json'))}
    b = base64.b64encode(lzma.compress(json.dumps(allparts, separators=(',', ':')).encode())).decode(); open(f'{OUT}/copy_me.txt', 'w').write(b)
    if show: print(f'\n{t}\n\n(summary: {len(t)} characters; every result: out/copy_me.txt, one line of {len(b)} characters)', flush=True)

# ---------- the conductor ----------
def gpu_free():
    """Wait until the last model has left the card."""
    for _ in range(40):
        try: m = max(int(x) for x in subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split())
        except Exception: return
        if m < 3000: return
        time.sleep(3)
    say(f'WARNING: something else holds {m} MiB of GPU memory')
def start(which, *more):
    if not A.tiny: gpu_free()
    os.makedirs(WORK, exist_ok=True); log = f'{WORK}/log_{which}.txt'; say(f'starting: {which} (details in {log})'); n0 = os.path.getsize(log) if os.path.exists(log) else 0
    env = dict(os.environ, VLLM_LOGGING_STREAM='ext://sys.stderr', PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false')
    cmd = [sys.executable, os.path.abspath(__file__), '--worker', which, '--only', A.only, '--minutes', str(A.minutes), *more] + ['--tiny'] * A.tiny
    t, before, r = time.time(), used(), 1
    try:
        with open(log, 'a') as e: r = subprocess.run(cmd, stderr=e, env=env).returncode
    finally:
        if r: clock('broken off', max(0, time.time() - t - 60 * (used() - before)))       # so that the limit also counts the part that was lost
    if r: say(f'{which} FAILED (code {r}). End of its log:'); print(''.join(open(log).read()[n0:].splitlines(True)[-40:])); say('Finished parts are kept. Start again with the same command.')
    return r == 0

def main():
    if A.summary: summary(); return
    only = A.only.split(',')
    if A.tiny:
        os.makedirs(HOME, exist_ok=True); import tiny
        if not os.path.exists(f'{MODEL}/config.json'): tiny.dataset(os.environ['OF10K']); tiny.model(MODEL); import published as pub; tiny.packs(PUB, pub.make_jobs(pub.questions())[1])
    elif not importlib.util.find_spec('vllm'):
        v = '/content/v/bin/python'
        if os.path.exists(v) and sys.executable != v: os.execv(v, [v] + sys.argv)
        sys.exit('vLLM is missing: run setup.sh first')
    need = [f'{g}_{p + 1}' for g in PARTS if g in only for p in range(PARTS[g])] + [f'late_{g}' for g in PARTS if 'late' in only]; good = True
    if any(not os.path.exists(f'{OUT}/{x}.json') for x in need): good = start('main')
    left = [c for c in THINK if not any(c in load(x)['cond'] for x in glob.glob(f'{OUT}/think_*.json'))]
    if good and 'think' in only and left:
        slow = min(1.3, max(.75, 4300 / rate())); cost = {1: 12, 2: 18, 3: 25}         # minutes at the published speed
        n = next((n for n in range(len(left), 0, -1) if used() + 3 + cost[n] * slow <= A.minutes), 0)
        if n: good = start('think', '--versions', ','.join(left[:n]))
        if n < len(left): fits('thinking with ' + ', '.join(left[n:]), 3 + cost[len(left) - n] * slow)
    if glob.glob(f'{OUT}/*_*.json'): summary()
    say('ALL DONE' if good else 'STOPPED EARLY'); sys.exit(0 if good else 1)

if __name__ == '__main__': worker() if A.worker else main()
