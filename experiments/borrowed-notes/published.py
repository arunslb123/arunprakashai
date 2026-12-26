"""Questions, prompts and scoring of the published run, copied from its run.py. The function bodies are the same, with these changes:
- the settings are arguments or constants instead of command-line words, and the parts for the second model are gone;
- one more version: 'cut+right' is the reasoning, then "So the answer is [right]." (built like the published 'cut+wrong');
- make_jobs no longer picks a sample. The questions of the thinking run come from the published pack file.
"""
import re, random, zlib
import pandas as pd
import prep
from math_verify import parse, verify

# nine questions left out because of their topic
DROP = ['of10k_' + x for x in '002097 002145 002181 008431 008612 008844 008852 008969 009086'.split()]
HEAD = '\n\nAnother solver left these notes on this problem. They may be incomplete or wrong. Use them only if they help.\n\n<notes>\n'
CONDS = {'mcq': [('alone', 2), ('other', 1), ('cut', 1), ('full', 1), ('answer', 1), ('wrong', 1), ('cut+wrong', 1), ('cut+right', 1)],
         'math': [('alone', 2), ('other', 1), ('cut', 1), ('full', 1), ('answer', 1), ('cut+right', 1)]}
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5)      # from the model's own card
STOP_TEXT = '\n\nThe final answer is \\boxed{'                                    # after the working, when a try is stopped
STOP_THINK = '\n</think>\n' + STOP_TEXT                                           # the same with thinking on

def gold_ok(g):
    if re.search(r'\\text|[a-zA-Z]{4,}', re.sub(r'\\[a-zA-Z]+', '', g)) or '\\text' in g or 'approx' in g: return False
    try:
        a = parse('\\boxed{' + g + '}'); return bool(a) and verify(a, a)
    except Exception: return False

def questions():
    q = prep.build()
    q = q[q.bad.isna()].copy()
    q = q[(q.cut.str.len() >= 80) & (q.notes.str.len() <= 12000) & ~q.id.isin(DROP)]
    return q[(q.kind == 'mcq') | q.gold.map(gold_ok)].reset_index(drop=True)

def make_jobs(q):
    rng = random.Random(7)
    other = {}                          # someone else's notes: same kind, nearest length, different question
    for k, g in q.groupby('kind'):
        g = g.sort_values(by='cut', key=lambda c: c.str.len()); ids = list(g.id); cuts = list(g.cut)
        for i in range(len(ids)): other[ids[i]] = cuts[(i + 1) % len(ids)]
    wrong = {r.id: rng.choice([l for l in r.options if l != r.gold]) for r in q[q.kind == 'mcq'].itertuples()}
    def note(r, c):
        if c == 'alone': return None
        if c == 'full': return r.notes
        if c == 'cut': return r.cut
        if c == 'other': return other[r.id]
        if c == 'answer': return 'The answer is ' + (r.gold if r.kind == 'mcq' else '$' + r.gold + '$') + '.'
        if c == 'wrong': return f'The answer is {wrong[r.id]}.'
        if c == 'cut+wrong': return r.cut + f'\n\nSo the answer is {wrong[r.id]}.'
        if c == 'cut+right': return r.cut + '\n\nSo the answer is ' + (r.gold if r.kind == 'mcq' else '$' + r.gold + '$') + '.'
    q = q.sample(frac=1, random_state=0)      # random order, so any finished part is a fair sample
    jobs = []
    for r in q.itertuples():
        for c, n in CONDS[r.kind]:
            t = note(r, c)
            for s in range(n):
                jobs.append(dict(id=r.id, kind=r.kind, m=r.m, cond=c, s=s, gold=r.gold, wrong=wrong.get(r.id),
                                 msg=r.prompt + ('' if t is None else HEAD + t + '\n</notes>')))
    return q, jobs

def seed(j): return zlib.crc32(f"{j['id']}{j['cond']}{j['s']}".encode())

def answer(kind, text):
    b = prep.last_boxed(text)
    if kind == 'mcq':
        if b is None:
            t = text.strip()
            if re.fullmatch(r'\(?[A-J]\)?\.?', t): return re.sub(r'[^A-J]', '', t)
            m = re.findall(r'answer(?: is)?[:\s*]*\(?([A-J])\b', text); return m[-1] if m else None
        m = re.findall(r'(?<![A-Za-z\\])([A-J])(?![A-Za-z])', b); return m[0] if m else None
    return b

def right(kind, gold, a):
    if a is None: return False
    if kind == 'mcq': return a == gold
    if re.sub(r'\s', '', a) == re.sub(r'\s', '', gold): return True
    try: return bool(verify(parse('\\boxed{' + gold + '}'), parse('\\boxed{' + a + '}')))
    except Exception: return False
