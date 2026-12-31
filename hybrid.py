import math, random, sys, json, time, torch, torch.nn as nn, torch.nn.functional as F
device = 'cuda' if torch.cuda.is_available() else 'cpu'
POOL = 128

class Cards(nn.Module):
    "Attention: a card for every token."
    def __init__(self, d, heads=4):
        super().__init__(); self.h = heads; self.qkv, self.o = nn.Linear(d, 3*d, bias=False), nn.Linear(d, d, bias=False)
    def forward(self, x):
        B, T, d = x.shape; q, k, v = self.qkv(x).view(B, T, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        return self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, d))

class Sheet(nn.Module):
    "One sheet of fixed size for each head: fade, look, rub out, write."
    def __init__(self, d, heads=4):
        super().__init__(); self.h = heads; self.qkv, self.o = nn.Linear(d, 3*d, bias=False), nn.Linear(d, d, bias=False)
        self.keep, self.write = nn.Linear(d, heads), nn.Linear(d, heads); nn.init.constant_(self.keep.bias, 4.)
    def parts(self, x):
        B, T, d = x.shape; q, k, v = self.qkv(x).view(B, T, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        return F.normalize(q, dim=-1), F.normalize(k, dim=-1), v, F.logsigmoid(self.keep(x)).transpose(1, 2), self.write(x).sigmoid().transpose(1, 2)
    def forward(self, x):                       # all tokens at once
        B, T, d = x.shape; q, k, v, keep, write = self.parts(x)
        L = keep.cumsum(-1); fade = (L[..., None] - L[..., None, :]).tril().exp().tril()        # what is left at t of what was written at s
        A = write[..., None] * ((k @ k.transpose(-2, -1)) * fade).tril(-1)
        A = A + torch.eye(T, device=x.device)
        u = torch.linalg.solve_triangular(A, write[..., None] * v, upper=False)                 # what each token really writes: the difference
        y = ((q @ k.transpose(-2, -1)) * fade) @ u
        return self.o(y.transpose(1, 2).reshape(B, T, d))
    def slow(self, x):                          # one token at a time, as in the post
        B, T, d = x.shape; q, k, v, keep, write = self.parts(x); M, out = x.new_zeros(B, self.h, d//self.h, d//self.h), []
        for t in range(T):
            M = keep[:, :, t, None, None].exp() * M
            old = (k[:, :, t, None] @ M)[:, :, 0]
            M = M + k[:, :, t, :, None] * (write[:, :, t, None] * (v[:, :, t] - old))[:, :, None]
            out.append((q[:, :, t, None] @ M)[:, :, 0])
        return self.o(torch.stack(out, 1).reshape(B, T, d))

class Block(nn.Module):
    def __init__(self, d, look):
        super().__init__(); self.n1, self.n2, self.look = nn.LayerNorm(d), nn.LayerNorm(d), look(d)
        self.think = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
    def forward(self, x): x = x + self.look(self.n1(x)); return x + self.think(self.n2(x))

class Hunter(nn.Module):
    def __init__(self, plan, d=64):
        super().__init__(); plan, _, loops = plan.partition('x'); self.loops = int(loops or 1)
        self.blocks = nn.ModuleList(Block(d, {'S': Sheet, 'C': Cards}[c]) for c in plan)
        self.here, self.there, self.start = [nn.Embedding(POOL, d) for _ in range(3)]; self.steps = nn.Embedding(8, d)
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, POOL)
    def forward(self, here, there, start, hops):
        x = torch.cat([self.here(here) + self.there(there), self.start(start) + self.steps(hops)], 1)
        for b in list(self.blocks) * self.loops: x = b(x)
        return self.out(self.norm(x)[:, -1])

def clues(B, N, hops=None, most=3):
    names = torch.rand(B, POOL, device=device).argsort(1)[:, :N]; order = torch.rand(B, N, device=device).argsort(1)
    here, there = names.gather(1, order), names.roll(-1, 1).gather(1, order)
    at = torch.randint(0, N, (B, 1), device=device); h = torch.randint(1, most+1, (B, 1), device=device) if hops is None else torch.full((B, 1), hops, device=device)
    return here, there, names.gather(1, at), h, names.gather(1, (at + h) % N)[:, 0]

def train(plan, seed=0, steps=4000, lr=2e-3, bs=128, longest=128, most=3, say=0):
    torch.manual_seed(seed); r = random.Random(seed); m = Hunter(plan).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr); sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps); t = time.time()
    for s in range(steps):
        N = round(math.exp(r.uniform(math.log(4), math.log(longest)))); *q, y = clues(bs, N, most=most); loss = F.cross_entropy(m(*q), y)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sched.step()
        if say and (s+1) % say == 0: print(plan, seed, s+1, round(loss.item(), 3), round(time.time()-t), 's', table(m, tries=1, most=most), flush=True)
    return m

@torch.no_grad()
def table(m, tries=8, most=3):
    return {h: {N: round(sum((m(*q).argmax(-1) == y).float().mean().item() for *q, y in [clues(500, N, h) for _ in range(tries)]) / tries, 3) for N in (8, 16, 32, 64, 128)} for h in range(1, most+1)}

if __name__ == '__main__':
    if sys.argv[1] == 'check':
        torch.manual_seed(0); s = Sheet(64); x = torch.randn(4, 100, 64); print('same:', torch.allclose(s(x), s.slow(x), atol=1e-5), (s(x)-s.slow(x)).abs().max())
        for p in ('SSSS', 'SSSC', 'CCCC'):
            m = Hunter(p); t = time.time(); [F.cross_entropy(m(*q), y).backward() for *q, y in [clues(128, 128)]*3]; print(p, sum(a.numel() for a in m.parameters()), (time.time()-t)/3)
    else:
        plan, seed, steps, most = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); bs = int(sys.argv[5]) if len(sys.argv) > 5 else 256; lr = float(sys.argv[6]) if len(sys.argv) > 6 else 2e-3
        m = train(plan, seed, steps, most=most, say=1000, bs=bs, lr=lr); r = table(m, most=most); print('FINAL', plan, seed, steps, most, bs, lr, r); json.dump(r, open(f'out_{plan}_{seed}_{steps}_{most}_{bs}_{lr}.json', 'w'))
