"""Download the dataset and the model as they were on the day of the published run, and check that the questions and the notes are the same ones."""
import os, sys, datetime as dt
from huggingface_hub import HfApi, snapshot_download
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.argv = ['run.py']
DAY = dt.datetime(2026, 12, 25, 8, tzinfo=dt.timezone.utc)
DATA, MODEL = os.environ.get('OF10K', '/content/of10k'), os.environ.get('MODEL', '/content/m/Qwen3.5-4B')
# The published notebook printed these counts of its notes: rows, the answer is in the notes, in the first sentence, "remembered", empty, median words.
# They depend on the words of the notes, so they show a changed text that the question check would miss.
NOTES = {'math': (1621, 1320, 768, 748, 93, 137.0), 'mcq': (1209, 1033, 213, 223, 119, 86.0)}

def versions(repo, kind):
    """Newest version from before that day first, then the older ones, then the newer ones. If the list can't be read: the current version."""
    try: c = sorted(HfApi().list_repo_commits(repo, repo_type=kind), key=lambda x: x.created_at, reverse=True)
    except Exception as e: print('no list of versions, taking the current one:', type(e).__name__, flush=True); return [None]
    old = [x.commit_id for x in c if x.created_at <= DAY]; new = [x.commit_id for x in c if x.created_at > DAY]
    print(repo, len(old), 'versions before the run,', len(new), 'after it', flush=True); return old + new[::-1]

def notes(q):
    q = q[q.bad.isna()]; g = {k: h for k, h in q.groupby('kind')}
    return {k: (len(h), int(h.why.notna().sum()), int(((h.kept == 0) & h.why.notna()).sum()), int(h.recall.sum()), int((h.notes == '').sum()), float(h.notes[h.notes != ''].str.split().str.len().median())) for k, h in g.items()}

def main():
    v = versions('Qwen/Qwen3.5-4B', 'model')[0]; snapshot_download('Qwen/Qwen3.5-4B', revision=v, local_dir=MODEL); print('model', v, flush=True)
    import run, prep, published as pub
    best, build = (0, False, None, None), prep.build
    for v in versions('aimar00/OpenFrontier-10K', 'dataset')[:8]:
        d = f'{DATA}_{(v or "current")[:8]}'
        try:
            snapshot_download('aimar00/OpenFrontier-10K', repo_type='dataset', revision=v, local_dir=d); prep.ROOT = d
            q = build(); prep.build = lambda: q; n = notes(q); same, how = run.same_questions(pub.make_jobs(pub.questions())[1])
        except Exception as e: same, n, how = 0, None, f'{type(e).__name__}: {e}'
        prep.build = build
        how += '; notes the same' if n == NOTES else f'; NOTES DIFFER: {n}, published {NOTES}'; print('dataset', v, how, flush=True)
        if (same, n == NOTES) > best[:2]: best = (same, n == NOTES, d, how)
        if same == 1 and n == NOTES: break
    if best[0] < .995: sys.exit('STOP: no version of the dataset gives the published questions')
    if os.path.islink(DATA): os.remove(DATA)
    elif os.path.exists(DATA): os.rename(DATA, DATA + '_before')
    os.symlink(best[2], DATA); print('SETUP DONE:' if best[1] else 'SETUP DONE, BUT THE NOTES ARE NOT THE PUBLISHED ONES. Look into it before you run.', best[3])

if __name__ == '__main__': main()
