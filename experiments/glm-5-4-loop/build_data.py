"""Writes data/data.json: the published texts and questions, made by the published make_data.py. python build_data.py

Two things differ from running make_data.py itself. The nine long texts are left out, because no test here reads them. And a changed answer from arXiv
can't change the other texts: all kinds share one random generator, so one abstract more or less would pick other Python files, maths and Chinese articles.
What can't be downloaded after four tries is left out and named under "missing"; run it again to try once more.
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); os.environ.setdefault("LOOP_OUT", HERE + "/data"); sys.path.insert(0, HERE + "/published")
import make_data as M

# a piece of the 25th text of three kinds, from the published results. Maths and Chinese articles are drawn after the Python files, so they follow them
MARKS = {"Encyclopedia": 'Happy Together follows "Jake and Claire, a thirty something couple', "New research abstracts": "This answers a question of Dagan, Daskalakis, Dikkala, and Jayanti",
         "Python code": "along with NINJA-IDE; If not, see <http://www.gnu"}
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
published = lambda T, kind: len(T[kind]) > 24 and MARKS[kind] in T[kind][24]
rows, download = {}, M.hub


def hub(name, split, cfg=None, take=3000):
    """The same rows, downloaded once and tried four times."""
    key = (name, split, cfg, take)
    for wait in (5, 20, 60, 0):
        if key in rows: break
        try: rows[key] = download(name, split, cfg, take)
        except Exception as e: say(name, repr(e)[:200]); time.sleep(wait * (__name__ == "__main__"))
    if key not in rows: raise RuntimeError(f"can't download {name}")
    return rows[key]


def texts():
    """make_data.texts(), with the random generator in the state it had in the published run."""
    abstracts = M.arxiv(["cs.LG", "cs.CL", "astro-ph.GA", "cond-mat.mtrl-sci", "math.CO", "q-bio.NC", "physics.flu-dyn", "cs.RO"], "202612100000", "202612240000", 40); real = M.arxiv
    try:
        M.arxiv = lambda *a: abstracts; T = M.texts()
        if not published(T, "Python code"):
            for n in [*range(58, 0, -1), *range(59, 81)]:          # as many groups of abstracts as there were that day: 58 or a few less
                M.arxiv = lambda *a: ["x" * 9999] * n; other = M.texts()
                if published(other, "Python code"): say(f"arXiv now gives other abstracts; the other texts are drawn as on the day of the published run ({n} groups)"); return dict(other, **{"New research abstracts": T["New research abstracts"]})
        return T
    finally: M.arxiv = real


def build():
    D, missing = dict(texts={}, tasks=M.pointers(120) + M.sums(120)), []
    for name, make in (("texts", texts), ("exam questions", lambda: M.mmlu_pro(110)), ("facts", lambda: M.facts(500))):
        try: got = make()
        except Exception as e: say(name, "left out:", repr(e)[:300]); missing.append(name); continue
        if name == "texts": D["texts"] = got; missing += [k for k, v in got.items() if len(v) < 20]
        else: D["tasks"] += got
        say(name, {k: len(v) for k, v in got.items()} if name == "texts" else len(got))
    D["missing"] = missing; D["published_texts"] = {k: published(D["texts"], k) for k in MARKS if D["texts"]}
    return D


if __name__ == "__main__":
    M.hub = hub; D = build(); path = os.environ["LOOP_OUT"] + "/data.json"
    with open(path + ".tmp", "w") as f: json.dump(D, f, ensure_ascii=False)
    os.replace(path + ".tmp", path); say("saved", os.path.getsize(path) // 1024, "KB; missing:", D["missing"] or "nothing", "| the published texts:", D["published_texts"])
