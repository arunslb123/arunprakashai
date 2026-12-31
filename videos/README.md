# The videos of the posts

Short narrated films that show a piece of code at work: the code on the left with its working lines marked, a drawing of what they do on the right, and the spoken sentence under both. They are made from text files, so a wrong word or number is repaired by editing the file and rendering again.

- `kit/`: the tools. `sheet.mjs` draws, `time.mjs` knows when each word is spoken, `frame.mjs` lays out one picture, `tts.py` speaks, `render.mjs` makes the films.
- `<post>/<name>.mjs`: one scene, with its code, what is said and what is drawn. `videos/rnn-to-moe-code/rnn.mjs` is the example to copy.
- `<post>/<name>.json`: the steps and their times, written by `render.mjs`. The page makes the step buttons and the text version from it.
- `public/videos/<post>/`: the films, each in two shapes: `<name>.mp4` for a computer and `<name>-tall.mp4` for a phone.

## Make a scene

```js
export default {
  title: 'The RNN: one note, written again',
  alt: 'What a person who can’t see the video should know.',
  code: `note = torch.zeros(220)…`,           // at most 13 lines of 43 letters, better 11, so that it can be read on a phone
  steps: [
    // "|" is a cue. `lines` marks lines of the code: one list for the step, or one list for each cue.
    { name: 'Read the 4', lines: [[3], [4]], say: 'The loop takes the first token, the 4. | One machine turns it into a list of numbers.' },
  ],
  poster: [0, 1],                               // the picture before it plays: step 0, cue 1
  stage(s, T) {                                 // 560 wide, 440 high
    s.token(40, 40, '4', { fill: 'amber' });
    s.list(40, 120, [-0.89, 0.35, 0.41, -1.74], { most: 4, o: T.on(0, 1) });  // appears at step 0, cue 1
  },
};
```

`{en~E N}` in `say` shows “en” and says “E N”.

```
node videos/kit/render.mjs <post>/<name> --stills    # one picture for each cue, in videos/.work, and a list of what to repair
node videos/kit/render.mjs <post>/<name>             # both films, about a minute and a half
```

In a post, `<figure class="figure video" id="video-rnn" data-video="<post>/<name>"><figcaption>…</figcaption></figure>` shows it, and `[](#video-rnn)` becomes “Video 8”.

## The voice

[Kokoro](https://github.com/hexgrad/kokoro), an open speech model (Apache 2.0), runs on the computer's own processor. It needs Python with `kokoro-onnx`, `soundfile` and `onnx`, FFmpeg, and Playwright with its Chromium.

1. Get `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the [releases of kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) into one folder.
2. The model works out how long each sound lasts but doesn't give that out. `python videos/kit/timed.py <folder>` writes `kokoro-timed.onnx`, which does. That is how a drawing appears on the word it belongs to.
3. `export KOKORO=<folder> PYTHON=<python with the packages>`, and `NODE_PATH=$(npm root -g)` if Playwright is installed globally.
