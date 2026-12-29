"""Speaks the text of a video with Kokoro, an open speech model (Apache 2.0), and says when each part is spoken.

In: a JSON list of {text, marks} on stdin, where marks are places in the text, counted in letters.
Out: a JSON list of {file, seconds, times}. Finished clips are kept in the folder given first, so only new text takes time.
KOKORO is a folder with kokoro-timed.onnx and voices-v1.0.bin. See README.md for how to get them.
"""
import fcntl, hashlib, json, os, sys
import numpy as np, soundfile as sf

out, VOICE, SPEED = sys.argv[1], os.environ.get('VOICE', 'af_heart'), float(os.environ.get('SPEED', '0.95'))
os.makedirs(out, exist_ok=True); model = None

def speak(text, marks):
    global model
    name = hashlib.sha256(json.dumps([text, marks, VOICE, SPEED, 2]).encode()).hexdigest()[:20]; wav, info = f'{out}/{name}.wav', f'{out}/{name}.json'
    if os.path.exists(info) and os.path.exists(wav): return json.load(open(info))
    if model is None:
        lock = open(f'{out}/.lock', 'w'); fcntl.flock(lock, fcntl.LOCK_EX)       # one at a time: each uses all processors
        globals()['lock'] = lock
        from kokoro_onnx import Kokoro
        model = Kokoro(f"{os.environ['KOKORO']}/kokoro-timed.onnx", f"{os.environ['KOKORO']}/voices-v1.0.bin")
    lang = 'en-gb' if VOICE[0] == 'b' else 'en-us'; said = model.tokenizer.phonemize(text, lang)
    audio, rate, spoken = model.create_timed(text, voice=VOICE, speed=SPEED, lang=lang, sentence_pause=0.35, clause_pause=0.12)
    # A mark falls between two words: count the sounds of the text before it, and take the nearest gap.
    gaps = [0] + [i + 1 for i, c in enumerate(said) if c == ' ']; times = []
    for mark in marks:
        before = len(model.tokenizer.phonemize(text[:mark], lang)) + 1 if text[:mark].strip() else 0
        gap = min(gaps, key=lambda g: abs(g - before)); times.append(round(spoken[min(gap, len(spoken) - 1)].start, 3))
    sf.write(wav, audio.astype(np.float32), rate); result = dict(file=wav, seconds=round(len(audio) / rate, 3), times=times)
    json.dump(result, open(info, 'w')); return result

json.dump([speak(item['text'], item['marks']) for item in json.load(sys.stdin)], sys.stdout)
