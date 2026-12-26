"""Ask a vision model to grade pictures, and read its answer two ways: the letter it writes and the odds behind it."""
import numpy as np

LET = 'ABCDEFGHIJKLMNOPQRST'; G = len(LET); VAL = 1 - np.arange(G) / (G - 1)      # A = 1, T = 0
CRIT = {
    'match': 'Does it show what was asked for? Every main part should be there, with the right shape and colours, in the right place.',
    'craft': 'Is it drawn well? Shapes should be clean, joined up and in proportion, with nothing missing, stray, cut off or floating.',
    'look': 'Does it look good as a whole? It should be clear, balanced and finished, with colours that go together.'}
WORDS = [('You are a strict art teacher.', 'Grade the drawing'), ('You are an experienced illustrator checking a colleague\'s work.', 'Rate the drawing'),
         ('You are a judge in a drawing contest.', 'Score the drawing'), ('You are an editor choosing pictures for a children\'s book.', 'Give a grade to the drawing')]
SCALE = 'Use one letter from A to T. A is the best, T is the worst, and the letters between are evenly spaced.'

def single(req, crit, w=0):
    who, do = WORDS[w]
    return (f'{who} The picture was made for this request: "{req}".\n\n{do} on one point only. {CRIT[crit]}\n\n{SCALE} Answer in this form: <grade>LETTER</grade>', '<grade>')
def pair(req, crit, w=0):
    who, do = WORDS[w]
    return (f'{who} Both pictures were made for this request: "{req}". The first picture is drawing 1, the second is drawing 2.\n\nCompare them on one point only. {CRIT[crit]}\n\n'
            f'Give each drawing a grade. {SCALE} Answer in this form: <grade_1>LETTER</grade_1> <grade_2>LETTER</grade_2>', '<grade_1>')
def choice(req, crit, w=0):
    who, do = WORDS[w]
    return (f'{who} Both pictures were made for this request: "{req}". The first picture is drawing 1, the second is drawing 2.\n\nWhich one is better on this point? {CRIT[crit]}\n\n'
            'Answer with the number of the better drawing in this form: <better>NUMBER</better>', '<better>')

class Grader:
    def __init__(self, llm, tok, think=''):
        from vllm import SamplingParams
        self.llm, self.tok, self.think = llm, tok, think
        one = lambda s: self.tok.encode(s, add_special_tokens=False)
        self.ids = [one(c)[0] for c in LET]; self.num = [one(c)[0] for c in '12']
        for c, i in zip(LET + '12', self.ids + self.num): assert one('>' + c)[-1] == i and len(one(c)) == 1, c
        self.sp1 = lambda seed: SamplingParams(max_tokens=1, temperature=1.0, logprob_token_ids=self.ids, seed=seed)
        self.spn = lambda seed: SamplingParams(max_tokens=1, temperature=1.0, logprob_token_ids=self.num, seed=seed)
        self.mass = []
    def prompt(self, q, n):
        t, pre = q
        m = [{'role': 'user', 'content': [{'type': 'image'}] * n + [{'type': 'text', 'text': t}]}]
        return self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) + self.think + pre
    def read(self, out, ids):
        lp = out.outputs[0].logprobs[0]; p = np.exp([lp[i].logprob for i in ids]); self.mass.append(p.sum()); return p / p.sum()
    def run(self, J, ids, sp):
        R = self.llm.generate([{'prompt': p, 'multi_modal_data': {'image': im if len(im) > 1 else im[0]}} for p, im in J], [sp(i) for i in range(len(J))], use_tqdm=False)
        return np.array([self.read(r, ids) for r in R])
    def singles(self, items):
        """items: [(request, picture, criterion, wording)] -> odds over the 20 letters"""
        return self.run([(self.prompt(single(r, c, w), 1), [im]) for r, im, c, w in items], self.ids, self.sp1)
    def pairs(self, items, rng):
        """items: [(request, picture 1, picture 2, criterion, wording)] -> odds for each. The second grade is read after a first grade drawn from its odds."""
        P = [self.prompt(pair(r, c, w), 2) for r, a, b, c, w in items]
        p1 = self.run([(p, [x[1], x[2]]) for p, x in zip(P, items)], self.ids, self.sp1)
        pick = np.array([rng.choice(G, p=q) for q in p1])
        p2 = self.run([(p + LET[k] + '</grade_1> <grade_2>', [x[1], x[2]]) for p, k, x in zip(P, pick, items)], self.ids, self.sp1)
        return np.stack([p1, p2], 1), pick
    def choices(self, items):
        """-> chance that picture 1 is called better"""
        return self.run([(self.prompt(choice(r, c, w), 2), [a, b]) for r, a, b, c, w in items], self.num, self.spn)[:, 0]
