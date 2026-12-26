"""Runs the notebook cell by cell, saves after every cell, and prints the results as a few lines of text.
   python execute.py            the real run (about 40 minutes on an A100)
   QUICK=1 python execute.py    a test run
   python execute.py --print    prints the results of the last run again"""
import json, os, sys, time, zlib
import nbformat
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)

def trimmed():
    R = json.load(open('results.json'))
    for kind in R.get('moe', {}).values():
        for i, run in enumerate(kind):
            if 'by_lang' in run: run['by_lang'] = [[], run['by_lang'][1]] if i == 0 else []
    return R

def short(x):
    if isinstance(x, float): return float(f'{x:.5g}')
    if isinstance(x, dict): return {k: short(v) for k, v in x.items()}
    return [short(v) for v in x] if isinstance(x, list) else x

def report():
    nb = nbformat.read('done.ipynb', 4); outs = {}
    for i, c in enumerate(nb.cells):
        if c.cell_type != 'code': continue
        text = ''.join(o.get('text', '') if o.output_type == 'stream' else '\n'.join(o.get('traceback', [])) if o.output_type == 'error' else o.get('data', {}).get('text/plain', '') for o in c.outputs)
        if text: outs[i] = text
    data = short(dict(results=trimmed() if os.path.exists('results.json') else {}, outputs=outs))
    raw = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('=', '\\u003d')
    lines = [raw[i:i+700] for i in range(0, len(raw), 700)]
    print(f'BEGIN {len(lines)} lines of JSON, {len(raw)} characters, crc {zlib.crc32(raw.encode()):08x}')
    for i, l in enumerate(lines): print(f'{i:03}:{zlib.crc32(l.encode()) & 0xffff:04x}:{l}')
    print('END')

def main():
    from nbclient import NotebookClient
    nb = nbformat.read('rnn-to-moe.ipynb', 4); t0 = time.time()
    client = NotebookClient(nb, timeout=None, kernel_name='python3', allow_errors=True, resources={'metadata': {'path': HERE}})
    with client.setup_kernel():
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != 'code': continue
            t = time.time(); client.execute_cell(cell, i); nbformat.write(nb, 'done.ipynb')
            bad = [o for o in cell.outputs if o.output_type == 'error']
            last = ''.join(o.get('text', '') for o in cell.outputs if o.output_type == 'stream').strip().split('\n')[-1][:150]
            print(f'cell {i:2}  {time.time()-t:6.0f} s  total {(time.time()-t0)/60:5.1f} min  ' + (f'ERROR {bad[0].ename}: {bad[0].evalue[:200]}' if bad else last), flush=True)

if '--print' not in sys.argv: main()
report()
