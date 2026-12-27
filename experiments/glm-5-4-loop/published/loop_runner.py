"""Run GLM-5.4 with its loop changed: other numbers of passes, other gates, other windows, tokens that skip pass 2.

The forward pass below follows GlmLoopTextModel.forward (Transformers PR #52355) step by step. check() compares the
unchanged setting with the model's own forward pass, so a mistake here shows up before anything is measured.
"""
import torch
import torch.nn.functional as F


class Chunked:
    """Give a layer a big batch once (so its weights are copied to the GPU once) and run it a few rows at a time."""

    def __init__(self, layer):
        self.inner, self.tokens = layer.forward, 8192
        layer.forward = self

    def __call__(self, hidden_states, **kw):
        n, t = hidden_states.shape[:2]
        step = max(1, self.tokens // t)
        if n <= step:
            return self.inner(hidden_states, **kw)
        cut = lambda v, a: v[a:a + step] if torch.is_tensor(v) and v.ndim and v.shape[0] == n else tuple(cut(x, a) for x in v) if isinstance(v, tuple) else v
        parts = [self.inner(hidden_states[a:a + step], **{k: cut(v, a) for k, v in kw.items()}) for a in range(0, n, step)]
        cat = lambda xs: tuple(cat(x) for x in zip(*xs)) if isinstance(xs[0], tuple) else torch.cat(xs)
        return cat([tuple(p) for p in parts])


class LoopRunner:
    def __init__(self, causal_lm):
        self.lm, self.m = causal_lm, causal_lm.model
        c = self.cfg = self.m.config
        self.a, self.b, self.n = c.loop_prelude_layers, c.loop_prelude_layers + c.loop_layers, c.num_hidden_layers
        self.w = c.loop_swa_window
        self.chunks = [Chunked(l) for l in self.m.layers]
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- masks (additive, 0 = may look, min = may not)
    def _masks(self, n, t, dtype):
        lo = torch.finfo(dtype).min
        d = torch.arange(t, device=self.dev)[:, None] - torch.arange(t, device=self.dev)[None, :]   # how far back
        full = torch.zeros(t, t, dtype=dtype, device=self.dev).masked_fill_(d < 0, lo)
        win = lambda w: torch.zeros(t, t, dtype=dtype, device=self.dev).masked_fill_((d < 0) | (d >= w), lo)
        grow = lambda m: m[None, None].expand(n, 1, t, t)
        return grow(full), lambda w: grow(win(w)), lo

    def gate(self, k, h, fine=False):
        """The share of pass k's work that gets written, for each token. It only sees the state BEFORE the pass.
        fine=True: the same sum with more digits (the model itself keeps about three), for the numbers we record."""
        g = self.m.loop_damp_gates[min(k, len(self.m.loop_damp_gates) - 1)]
        if fine:
            return torch.sigmoid(F.linear(F.rms_norm(h.float(), (h.shape[-1],)), g.weight.float(), g.bias.float()))
        return torch.sigmoid(g(F.rms_norm(h, (h.shape[-1],)))).float()

    @torch.no_grad()
    def prelude(self, ids):
        h = self.m.embed_tokens(ids)
        n, t = ids.shape
        pos = torch.arange(t, device=self.dev)[None]
        rope = self.m.rotary_emb(h, pos)
        full, win, lo = self._masks(n, t, h.dtype)
        ctx = dict(attention_mask=full, position_embeddings=rope, position_ids=pos)
        topk = None
        for i in range(self.a):
            h, topk, _ = self.m.layers[i](h, prev_topk_indices=topk, loop_cache_idx=i, **ctx)
        return dict(h=h, topk=topk, ctx=ctx, win=win, lo=lo, n=n, t=t, first=None)

    def _pass1(self, s):
        """Pass 1 is the same for every variant, so it runs once per batch."""
        if s["first"] is None:
            h, topk, topks, kvs = s["h"], s["topk"], [], []
            for i in range(self.a, self.b):
                h, topk, kv = self.m.layers[i](h, prev_topk_indices=topk, loop_cache_idx=i, loop_prefix_key_values=None, loop_window_mask=None, **s["ctx"])
                topks.append(topk); kvs.append(tuple(kv))
            s["first"] = dict(h=h, topks=topks, kvs=kvs)
        return s["first"]

    @torch.no_grad()
    def loop(self, s, passes=2, beta1=None, beta2=None, window=None, prefix=True, skip=None, fresh_index=False, info=None, watch=None, size1=False):
        """beta1, beta2: a number (or one number per token) instead of the gate. window: how many recent tokens a later pass sees from itself (0 = none).
        prefix=False: later passes cannot read pass 1. size1=True: keep all of pass 1, then shrink the result to the size it
        normally has. skip: True for tokens that do not take part in later passes."""
        first = self._pass1(s)
        h0 = s["h"]
        fixed = lambda v: v.float() if torch.is_tensor(v) else torch.full((*h0.shape[:2], 1), float(v), device=self.dev)
        b = self.gate(0, h0) if beta1 is None else fixed(beta1)
        h = h0 + (b.to(h0.dtype) * (first["h"] - h0))
        if size1:
            h = (first["h"].float() * (h.float().norm(dim=-1, keepdim=True) / first["h"].float().norm(dim=-1, keepdim=True))).to(h0.dtype)
        if info is not None:
            info.append(dict(beta=(b if beta1 is not None else self.gate(0, h0, True))[..., 0], before=h0, candidate=first["h"], after=h))
        w = self.w if window is None else window
        wmask = s["win"](w) if w else torch.full_like(s["ctx"]["attention_mask"], s["lo"])
        if skip is not None:                       # nobody may read the second-pass notes of a skipped token
            own = torch.eye(s["t"], dtype=torch.bool, device=self.dev)[None, None]
            wmask = wmask.masked_fill(skip[:, None, None, :] & ~own, s["lo"])
        ctx = dict(s["ctx"])
        if not prefix:
            ctx["attention_mask"] = torch.full_like(ctx["attention_mask"], s["lo"])
        for k in range(1, passes):
            start = h
            b = self.gate(k, start) if beta2 is None else fixed(beta2)
            if skip is not None:
                b = b.masked_fill(skip[..., None], 0.0)
            carry = first["topks"][-1]
            for j, i in enumerate(range(self.a, self.b)):
                topk = first["topks"][j]
                if fresh_index:
                    layer = self.m.layers[i]
                    if layer.self_attn.indexer is not None:
                        x = layer.input_layernorm(h); at = layer.self_attn
                        carry = at.indexer(x, at.q_a_layernorm(at.q_a_proj(x)), ctx["position_embeddings"], ctx["attention_mask"][:, 0])
                    topk = carry
                if watch is not None:
                    watch(k, i, h)
                h, _, _ = self.m.layers[i](h, prev_topk_indices=topk, loop_cache_idx=i, loop_prefix_key_values=first["kvs"][j], loop_window_mask=wmask, **ctx)
            cand = h
            h = start + b.to(start.dtype) * (cand - start)
            if info is not None:
                info.append(dict(beta=(b if beta2 is not None else self.gate(k, start, True))[..., 0], before=start, candidate=cand, after=h))
        return h

    @torch.no_grad()
    def coda(self, s, states, drop=None):
        """states: one tensor per variant. drop: {variant number: set of layers it leaves out}. All variants share one weight copy."""
        n, v = s["n"], len(states)
        H = torch.cat(states)
        big = lambda x: x.expand(n, *x.shape[1:]).repeat(v, *[1] * (x.ndim - 1))
        ctx = dict(s["ctx"], attention_mask=s["ctx"]["attention_mask"][:1].expand(n * v, -1, -1, -1))
        topk = big(self._pass1(s)["topks"][-1])
        for i in range(self.b, self.n):
            rows = torch.cat([torch.arange(k * n, k * n + n) for k in range(v) if i not in (drop or {}).get(k, ())]).to(self.dev)
            if len(rows) == n * v:
                H, topk, _ = self.m.layers[i](H, prev_topk_indices=topk, loop_cache_idx=i, **ctx)
            elif len(rows):
                out, tk, _ = self.m.layers[i](H[rows], prev_topk_indices=topk[rows], loop_cache_idx=i, **dict(ctx, attention_mask=ctx["attention_mask"][rows]))
                H = H.index_copy(0, rows, out.to(H.dtype)); topk = topk.index_copy(0, rows, tk)
        return list(self.m.norm(H).split(n))

    @torch.no_grad()
    def check(self, ids):
        """Largest difference between this file and the model's own forward pass, in final hidden states (relative)."""
        own = self.m(input_ids=ids, use_cache=False).last_hidden_state
        s = self.prelude(ids)
        mine = self.coda(s, [self.loop(s)])[0]
        return ((own - mine).float().norm() / own.float().norm()).item(), (self.lm.lm_head(own).argmax(-1) == self.lm.lm_head(mine).argmax(-1)).float().mean().item()


@torch.no_grad()
def compare(lm, finals, ids, ref=0, step=512):
    """For each variant and position: loss on the next token, entropy, top choice, and distance (KL) from variant ref."""
    n, t = ids.shape
    out = [{k: torch.zeros(n, t - 1, dtype=torch.long if k == "top" else torch.float32) for k in ("nll", "ent", "top", "kl")} for _ in finals]
    for r in range(n):
        for a in range(0, t - 1, step):
            at = slice(a, min(a + step, t - 1)); gold = ids[r, a + 1:at.stop + 1, None]
            for v in [ref] + [v for v in range(len(finals)) if v != ref]:
                lp = F.log_softmax(lm.lm_head(finals[v][r:r + 1, at])[0].float(), -1)
                if v == ref:
                    base, basep = lp, lp.exp()
                o = out[v]
                o["nll"][r, at] = -lp.gather(-1, gold)[:, 0].cpu(); o["ent"][r, at] = -(lp.exp() * lp).sum(-1).cpu()
                o["top"][r, at] = lp.argmax(-1).cpu(); o["kl"][r, at] = (basep * (base - lp)).sum(-1).cpu()
    return out
