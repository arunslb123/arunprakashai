"""Ask a vision model to grade pictures, and read its answer two ways: the letter it writes and the odds behind it."""
import os
import numpy as np

LET = 'ABCDEFGHIJKLMNOPQRST'; G = len(LET); VAL = 1 - np.arange(G) / (G - 1)      # A = 1, T = 0
CRIT = {
    'match': 'Does it show what was asked for? Every main part should be there, with the right shape and colours, in the right place.',
    'craft': 'Is it drawn well? Shapes should be clean, joined up and in proportion, with nothing missing, stray, cut off or floating.',
    'look': 'Does it look good as a whole? It should be clear, balanced and finished, with colours that go together.'}
WORDS = [('You are a strict art teacher.', 'Grade the drawing'), ('You are an experienced illustrator checking a colleague\'s work.', 'Rate the drawing'),
         ('You are a judge in a drawing contest.', 'Score the drawing'), ('You are an editor choosing pictures for a children\'s book.', 'Give a grade to the drawing')]
SCALE = 'Use one letter from A to T. A is the best, T is the worst, and the letters between are evenly spaced.'
# one entry per kind of work: what it is called, how it is introduced, the three questions and the wordings
TASK = {
    'drawing': dict(noun='drawing', one='The picture was made for this request: "{}".', two='Both pictures were made for this request: "{}". The first picture is drawing 1, the second is drawing 2.', crit=CRIT, words=WORDS),
    'page': dict(noun='page', one='The picture is a screenshot of a web page made for this request: "{}".', two='Both pictures are screenshots of a web page made for this request: "{}". The first picture is page 1, the second is page 2.',
        crit={'match': 'Does it have what a page like this needs? Every main part should be there and in the right place.',
              'craft': 'Is it built well? Text should be easy to read and parts lined up, with nothing missing, overlapping, cut off or out of place.',
              'look': 'Does it look good as a whole? It should be clear, balanced and finished, with colours that go together.'},
        words=[('You are a strict web design teacher.', 'Grade the page'), ('You are an experienced web designer checking a colleague\'s work.', 'Rate the page'), ('You are a judge in a web design contest.', 'Score the page'), ('You are a client choosing a web page.', 'Give a grade to the page')]),
    'story': dict(noun='story', one='The story below was written for this request: "{}".', two='Both stories below were written for this request: "{}".',
        crit={'match': 'Does it tell a whole story? Every step should be there and in the right order.',
              'craft': 'Is it written well? Every sentence should make sense, with nothing missing, misplaced or wrong.',
              'look': 'Is it good to read as a whole? It should be clear, smooth and finished.'},
        words=[('You are a strict writing teacher.', 'Grade the story'), ('You are an experienced editor checking a colleague\'s work.', 'Rate the story'), ('You are a judge in a story contest.', 'Score the story'), ('You are a publisher choosing stories for a children\'s book.', 'Give a grade to the story')])}

def body(t, X):
    return '' if t['noun'] != 'story' else '\n\n' + '\n\n'.join(f'<story{"" if len(X) == 1 else "_" + str(i + 1)}>\n{x}\n</story{"" if len(X) == 1 else "_" + str(i + 1)}>' for i, x in enumerate(X))
def single(req, crit, w=0, task='drawing', X=()):
    t = TASK[task]; who, do = t['words'][w]
    return (f'{who} {t["one"].format(req)}{body(t, X)}\n\n{do} on one point only. {t["crit"][crit]}\n\n{SCALE} Answer in this form: <grade> LETTER </grade>', '<grade>')
def pair(req, crit, w=0, task='drawing', X=()):
    t = TASK[task]; who, do = t['words'][w]
    return (f'{who} {t["two"].format(req)}{body(t, X)}\n\nCompare them on one point only. {t["crit"][crit]}\n\n'
            f'Give each {t["noun"]} a grade. {SCALE} Answer in this form: <grade_1> LETTER </grade_1> <grade_2> LETTER </grade_2>', '<grade_1>')
def choice(req, crit, w=0, task='drawing', X=()):
    t = TASK[task]; who, do = t['words'][w]
    return (f'{who} {t["two"].format(req)}{body(t, X)}\n\nWhich one is better on this point? {t["crit"][crit]}\n\n'
            f'Answer with the number of the better {t["noun"]} in this form: <better>NUMBER</better>', '<better>')

def engine(model, **k):
    """vLLM with the last layer in full precision, so that the odds are not rounded to steps of 1/8"""
    from vllm import LLM
    o = dict(max_model_len=4096, gpu_memory_utilization=float(os.environ.get('VLLM_SHARE', .88)), limit_mm_per_prompt={'image': 2}, max_num_seqs=256, enable_prefix_caching=True, hf_overrides={'head_dtype': 'float32', 'text_config': {'head_dtype': 'float32'}})
    return LLM(model=model, **{**o, **k})

def marks(one):
    """token numbers of the answers, checked to be what the model itself would write after each opening tag"""
    ids, num = [one(' ' + c)[-1] for c in LET], [one(c)[-1] for c in '12']
    for pre in ('<grade>', '<grade_1>', '<grade_1> A </grade_1> <grade_2>'):
        for c, i in zip(LET, ids): assert one(pre + ' ' + c) == one(pre) + [i], (pre, c)
    for c, i in zip('12', num): assert one('<better>' + c) == one('<better>') + [i], c
    assert len(set(ids)) == G; return ids, num

class Grader:
    def __init__(self, llm, tok, think='', task='drawing'):
        from vllm import SamplingParams
        self.llm, self.tok, self.think, self.task = llm, tok, think, task
        one = lambda s: self.tok.encode(s, add_special_tokens=False)
        self.ids, self.num = marks(one)
        self.sp1 = lambda seed: SamplingParams(max_tokens=1, temperature=1.0, logprob_token_ids=self.ids, seed=seed)
        self.spn = lambda seed: SamplingParams(max_tokens=1, temperature=1.0, logprob_token_ids=self.num, seed=seed)
        self.mass = []
    def prompt(self, q, n):
        t, pre = q
        m = [{'role': 'user', 'content': [{'type': 'image'}] * (n if self.task != 'story' else 0) + [{'type': 'text', 'text': t}]}]
        t = self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return t.removeprefix(self.tok.bos_token or '') + self.think + pre                       # vLLM adds the start token itself
    def read(self, out, ids):
        lp = out.outputs[0].logprobs[0]; p = np.exp([lp[i].logprob for i in ids]); self.mass.append(p.sum()); return p / p.sum()
    def run(self, J, ids, sp):
        R = self.llm.generate([p if self.task == 'story' else {'prompt': p, 'multi_modal_data': {'image': im if len(im) > 1 else im[0]}} for p, im in J], [sp(i) for i in range(len(J))], use_tqdm=False)
        return np.array([self.read(r, ids) for r in R])
    def singles(self, items):
        """items: [(request, picture, criterion, wording)] -> odds over the 20 letters"""
        return self.run([(self.prompt(single(r, c, w, self.task, [im]), 1), [im]) for r, im, c, w in items], self.ids, self.sp1)
    def pairs(self, items, rng):
        """items: [(request, picture 1, picture 2, criterion, wording)] -> odds for each. The second grade is read after a first grade drawn from its odds."""
        P = [self.prompt(pair(r, c, w, self.task, [a, b]), 2) for r, a, b, c, w in items]
        p1 = self.run([(p, [x[1], x[2]]) for p, x in zip(P, items)], self.ids, self.sp1)
        pick = np.array([rng.choice(G, p=q) for q in p1])
        p2 = self.run([(p + ' ' + LET[k] + ' </grade_1> <grade_2>', [x[1], x[2]]) for p, k, x in zip(P, pick, items)], self.ids, self.sp1)
        return np.stack([p1, p2], 1), pick
    def choices(self, items):
        """-> chance that picture 1 is called better"""
        return self.run([(self.prompt(choice(r, c, w, self.task, [a, b]), 2), [a, b]) for r, a, b, c, w in items], self.num, self.spn)[:, 0]
