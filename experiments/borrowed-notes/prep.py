"""Build the question set for the "borrowed notes" test from OpenFrontier-10K.

For each multiple-choice or short-answer maths question we keep:
  q      the question
  gold   the verified answer
  notes  the teacher's thinking text, as shipped
  cut    the same text, stopped before the first sentence that gives the answer away
"""
import os, re, glob, json, random, math
import pandas as pd

ROOT = os.environ.get('OF10K', '/content/of10k')
def load(name):
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{ROOT}/data/{name}/*.parquet'))], ignore_index=True)

# ---------- small text helpers ----------
def last_boxed(s):
    i = s.rfind('\\boxed')
    if i < 0: return None
    j = s.find('{', i)
    if j < 0: return None
    depth = 0
    for k in range(j, len(s)):
        if s[k] == '{': depth += 1
        elif s[k] == '}':
            depth -= 1
            if depth == 0: return s[j+1:k].strip()
    return None

def sentences(t):
    """Split without losing text: ''.join(sentences(t)) == t"""
    parts, start = [], 0
    for m in re.finditer(r'(?<=[.!?:;])\s+|\n+', t):
        parts.append(t[start:m.end()]); start = m.end()
    if start < len(t): parts.append(t[start:])
    return parts

SUP = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺', '0123456789-+')
def unspace(t):
    # SuperGPQA writes some numbers as "3 6. 9 0"
    return re.sub(r'(?<=[\d.])\s+(?=[\d.])', '', t)

def numbers(t):
    """All numbers in a text as floats: 3.6\\times10^{-10}, 9e-11, 1,200, 3/4, \\frac{14}{5}"""
    t = t.translate(SUP).replace('−', '-').replace('–', '-').replace('{,}', ',')
    t = re.sub(r'\\[dt]?frac\s*\{\s*(-?[\d.]+)\s*\}\s*\{\s*([\d.]+)\s*\}', r' \1/\2 ', t)
    t = re.sub(r'\\[dt]?frac\s*(\d)\s*(\d)', r' \1/\2 ', t)
    t = re.sub(r'(?<=\d),(?=\d{3}\b)', '', t)
    out = []
    pat = re.compile(r'(-?\d*\.?\d+)\s*(?:(?:\\times|\\cdot|×|x|\*|·)\s*10\s*\^?\s*\{?\s*([-+]?\s*\d+)\s*\}?|[eE]([-+]?\d+)|/\s*(\d+\.?\d*))?')
    for m in pat.finditer(t):
        try:
            v = float(m.group(1))
            if m.group(2): v *= 10.0 ** int(m.group(2).replace(' ', ''))
            elif m.group(3): v *= 10.0 ** int(m.group(3))
            elif m.group(4) and float(m.group(4)) != 0: v /= float(m.group(4))
            out.append(v)
        except (ValueError, OverflowError):
            pass
    return out

def close(a, b, tol=0.02):
    if a == b: return True
    if a == 0 or b == 0: return False
    return abs(a - b) / max(abs(a), abs(b)) <= tol

STOP = set('the a an of and or in on to is are be by with for from at as it its that this which was were has have not no into than then if can will may'.split())
def words(t):
    t = re.sub(r'\\[a-zA-Z]+', ' ', t.lower())
    return [w for w in re.findall(r'[a-z]{3,}', t) if w not in STOP]

# ---------- multiple choice ----------
OPT = re.compile(r'^([A-J])\.\s', re.M)
def options(prompt):
    ms = list(OPT.finditer(prompt))
    # keep the last run A, B, C ...
    runs, cur = [], []
    for m in ms:
        if m.group(1) == 'A': cur = [m]; runs.append(cur)
        elif cur and ord(m.group(1)) == ord(cur[-1].group(1)) + 1: cur.append(m)
    if not runs: return None, None, None
    run = runs[-1]
    end = prompt.find('\n\nDerive the answer', run[-1].start())
    if end < 0: end = len(prompt)
    o = {}
    for i, m in enumerate(run):
        o[m.group(1)] = prompt[m.end(): run[i+1].start() if i + 1 < len(run) else end].strip()
    return prompt[:run[0].start()].strip(), o, prompt[end:].strip()

LETTER = re.compile(r'(?:\b(?:option|options|choice|choices|answer|answers|letter|select|pick|choose|choosing|picking)\b[^.\n]{0,40}?(?<![A-Za-z])\(?[A-J]\)?(?![A-Za-z\'’]))|(?:\([A-J]\))|(?:\\boxed)|(?:\b(?:with|is|to|matches|match|gives|giving|so|as|points to|confirms|confirming|on)\s+[B-HJ](?=[.,;:]|\s*$))')

def mcq_leak(sent, gold_text, stem_nums, stem_words):
    if LETTER.search(sent): return 'letter'
    gt = unspace(gold_text)
    gn = [v for v in numbers(gt)]
    new = [v for v in gn if not any(close(v, s, 1e-6) for s in stem_nums)]
    if new:
        sn = numbers(sent)
        if any(close(v, s) for v in new[:4] for s in sn): return 'value'
    gw = [w for w in words(gt)]
    if len(gw) >= 1:
        sw = set(words(sent))
        hit = sum(w in sw for w in gw) / len(gw)
        fresh = [w for w in gw if w not in stem_words]
        if hit >= 0.6 and (fresh and any(w in sw for w in fresh)): return 'text'
        if hit >= 0.6 and not fresh and len(gw) >= 2: return 'text'
    # symbolic answers
    a = re.sub(r'[\s$\\{}]|left|right|text|mathrm', '', gt)
    b = re.sub(r'[\s$\\{}]|left|right|text|mathrm', '', sent)
    if len(a) >= 3 and a in b: return 'symbol'
    return None

def math_leak(sent, gold, stem_nums):
    a = re.sub(r'[\s$\\{}]|left|right|text|mathrm|dfrac|tfrac|frac', '', gold)
    b = re.sub(r'[\s$\\{}]|left|right|text|mathrm|dfrac|tfrac|frac', '', sent)
    gn = numbers(gold)
    if re.fullmatch(r'-?\d+(?:\.\d+)?', gold.replace(',', '').replace('{', '').replace('}', '')):
        v = float(gold.replace(',', '').replace('{', '').replace('}', ''))
        if any(close(v, s, 1e-3) for s in numbers(sent)): return 'value'
        W = {0:'zero',1:'one',2:'two',3:'three',4:'four',5:'five',6:'six',7:'seven',8:'eight',9:'nine',10:'ten',12:'twelve'}
        if v in W and re.search(r'\b' + W[v] + r'\b', sent.lower()): return 'value'
        return None
    if len(a) >= 2 and a in b: return 'symbol'
    new = [v for v in gn if abs(v) > 12 or v != int(v)]
    if new and all(any(close(v, s, 1e-3) for s in numbers(sent)) for v in new): return 'value'
    return None

def cut_notes(notes, leak):
    keep, why = [], None
    ss = sentences(notes)
    for s in ss:
        why = leak(s)
        if why: break
        keep.append(s)
    return ''.join(keep).strip(), why, len(keep), len(ss)

# ---------- recall wording ----------
RECALL = re.compile(r"\b(i recall|i remember|recalling|from memory|recall(?:ed)? (?:the|that|its|a|this)|known (?:answer|result|problem|hmmt|aime|imo|putnam|competition|contest|olympiad)|expected answer|answer key|well[- ]known (?:problem|result|answer)|classic (?:problem|one|result)|textbook (?:answer|problem|result|solution)|the original (?:problem|version|question|text|source)|this (?:looks like|is|appears to be|matches) (?:a |an |the )?(?:known|classic|familiar|standard|putnam|aime|imo|hmmt|textbook)|recogni[sz]e|recogni[sz]ing|i believe the (?:answer|source))", re.I)

def build():
    d = load('default')
    d['m'] = d.model.str.split('/').str[-1]
    rows = []
    for r in d.itertuples():
        kind = None
        if 'SuperGPQA' in r.source: kind = 'mcq'
        elif r.domain == 'ml_math' and r.m.startswith('claude'): kind = 'math'
        if not kind: continue
        gold = last_boxed(r.solution)
        rec = dict(id=r.id, kind=kind, source=r.source, m=r.m, out=int(r.output_tokens), prompt=r.prompt,
                   notes=(r.reasoning or '').strip(), solution=r.solution, gold=gold)
        if kind == 'mcq':
            stem, o, tail = options(r.prompt)
            g = re.sub(r'\\text|\\mathrm|\\textbf|[^A-J]', '', gold or '')
            if not o or g not in o: rec['bad'] = 'mcq_parse'; rows.append(rec); continue
            rec.update(gold=g, stem=stem, options=o)
            sn, sw = numbers(stem), set(words(stem))
            f = lambda s: mcq_leak(s, o[g], sn, sw)
        else:
            if not gold or len(gold) > 60: rec['bad'] = 'math_gold'; rows.append(rec); continue
            f = lambda s: math_leak(s, gold, None)
        c, why, k, n = cut_notes(rec['notes'], f)
        rec.update(cut=c, why=why, kept=k, nsent=n, recall=bool(RECALL.search(rec['notes'])))
        rows.append(rec)
    return pd.DataFrame(rows)

if __name__ == '__main__':
    q = build(); q.to_pickle('/content/q.pkl')
    print(q.groupby(['kind', q.bad.fillna('ok')]).size())
