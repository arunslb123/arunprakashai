import type { Drawing, Fill } from './kit.ts';

// The drawings of the two posts on Steven Bartlett's Diary of a CEO podcast.
// Violet is the transcript, amber is Claude, green is what comes back.

const count = (value: number) => value.toLocaleString('en-US');

/** One square per episode, coloured by what its summary says about books: b other people's, o only the guest's own, n "none", . none of these. */
const shelf = (title: string, episodes: string): Drawing => {
  const fills: Record<string, Fill> = { b: 'green', o: 'blue', n: 'grey', '.': 'white' };
  const of = (kind: string) => [...episodes].filter(e => e === kind).length;
  return {
    alt: `${title}, one square each. ${of('b')} summaries name books by other people, ${of('o')} name only the guest's own books, ${of('n')} say that there are none, and ${of('.')} do none of these.`,
    draw(s) {
      const wide = episodes.length === 126 ? 21 : 20, cols = s.pick(wide, 14), rows = Math.ceil(episodes.length / cols), gap = s.pick(4, 3);
      const w = (s.W - (cols - 1) * gap) / cols, h = s.pick(20, w), top = 26;
      s.text(0, 8, title, { anchor: 'start', weight: 600 });
      s.cells(0, top, cols, rows, [w, h], (col, row) => fills[episodes[row * cols + col]] ?? false, gap);
      const y = top + rows * (h + gap) + 18;
      const names: [string, string][] = [['b', 'name books by other people'], ['o', 'name only the guest’s own books'], ['n', 'say there are none'], ['.', 'do none of these']];
      names.forEach(([kind, name], i) => {
        const x = s.pick((i % 2) * 300, 0), row = s.pick(Math.floor(i / 2), i);
        s.box(x, y + row * 24 - 7, 14, 14, { fill: fills[kind], radius: 1 });
        s.text(x + 48, y + row * 24, String(of(kind)), { anchor: 'end', weight: 600 });
        s.text(x + 56, y + row * 24, name, { anchor: 'start', size: 13 });
      });
      return y + s.pick(1, 3) * 24 + 10;
    },
  };
};

export const shelf23 = shelf('126 episodes, January 2023 to April 2024', 'o..b.n..o.n........n....nb....b.o..nbno.o.n.nb...bn..b.............n.b.......bb....o.b.ob....obbo...o..no.oo......o.....n...o.');
export const shelf21 = shelf('140 episodes from 2021 and 2022', '...o..n..n.n.n..n...n.........o..nn.nonnnn....n.bb..on.b.bbn...nno..b.ono....b......n..obb.o..n...........nbnn....n..b.nbn........n.n......n');

/** From a YouTube playlist to a file of summaries. */
const pipeline = (episodes: number, years: string, tokens: number): Drawing => ({
  alt: `Once for the whole playlist: pytube lists 278 videos, get_transcript() fetches the words of each, 276 text files land in podcast_ceo, and ${episodes} of them are from ${years}. Then, for each of those files: the transcript goes into a prompt with six steps, Claude 3 Opus answers in about ${tokens} tokens, the reply is stored, and the next file starts.`,
  draw(s) {
    const h = 50;
    const first: [Fill, string, string][] = [['white', 'YouTube playlist', '278 videos'], ['white', 'get_transcript()', 'one call per video'], ['violet', 'podcast_ceo/', '276 text files'], ['violet', years, `${episodes} text files`]];
    const then: [Fill, string, string][] = [['violet', 'prompt', 'transcript + 6 steps'], ['amber', 'Claude 3 Opus', 'about 40 seconds'], ['green', 'summary', `about ${tokens} tokens`], ['white', 'results', 'saved as a CSV']];
    const next = `Then, for each of the ${episodes} files`;
    s.text(0, 8, 'Once, for the whole playlist', { anchor: 'start', weight: 600 });
    if (s.narrow) {
      const w = 200, x = (s.W - w) / 2, mid = s.W / 2, step = 78;
      const stack = (rows: typeof first, top: number, names: string[] = []) => rows.map(([fill, label, sub], i) => {
        const y = top + i * step;
        if (i) s.arrow([[mid, y - step + h + 5], [mid, y - 6]], names[i] ? { label: names[i] } : {});
        return s.box(x, y, w, h, { fill, label, sub });
      });
      stack(first, 28, ['', 'pytube lists them']);
      const title = 28 + 3 * step + h + 38;
      s.text(0, title, next, { anchor: 'start', weight: 600 });
      const [ask, , , kept] = stack(then, title + 20);
      s.arrow([[x - 5, kept.left[1]], [x - 26, kept.left[1]], [x - 26, ask.left[1]], [x - 6, ask.left[1]]]);
      s.text(x - 38, (ask.y + kept.y + h) / 2, 'next file', { size: 13, turn: true });
      return kept.y + h + 2;
    }
    const w = 132, gap = (s.W - 4 * w) / 3;
    const row = (rows: typeof first, y: number, names: string[] = []) => rows.map(([fill, label, sub], i) => {
      const x = i * (w + gap);
      if (i) s.arrow([[x - gap + 5, y + h / 2], [x - 6, y + h / 2]], names[i] ? { label: names[i], size: 12 } : {});
      return s.box(x, y, w, h, { fill, label, sub });
    });
    row(first, 28, ['', 'pytube']);
    const title = 28 + h + 40;
    s.text(0, title, next, { anchor: 'start', weight: 600 });
    const [ask, , , kept] = row(then, title + 20), low = kept.y + h + 26;
    s.arrow([[kept.bottom[0], kept.y + h + 5], [kept.bottom[0], low], [ask.bottom[0], low], [ask.bottom[0], ask.y + h + 6]], { label: 'next file', labelAt: [s.W / 2, low - 13] });
    return low + 4;
  },
});
export const pipeline23 = pipeline(126, '2023 and 2024', 475);
export const pipeline21 = pipeline(140, '2021 and 2022', 471);

export const names: Drawing = {
  alt: 'The file for one episode has two parts. Its name holds the title with the guest’s name, Dacher Keltner. The script uses the name as a key and never sends it. The words in the file go into the prompt, and Claude writes the name as it stands in the transcript: Decker Keltner.',
  draw(s) {
    const w = s.pick(270, 262), h = 52, x2 = s.pick(330, 25);
    s.text(0, 8, 'One episode’s file', { anchor: 'start', weight: 600 });
    if (s.narrow) {
      const x = 25, mid = s.W / 2;
      const name = s.box(x, 28, w, h, { label: '“… Dacher Keltner | E219.txt”', sub: 'the file’s name, from the video title', size: 13.5 });
      s.arrow([[mid, name.y + h + 5], [mid, name.y + h + 28]]);
      const key = s.box(x, name.y + h + 34, w, h, { dash: true, label: 'a label in the results', sub: 'Claude never sees it' });
      s.rule(key.y + h + 24);
      const words = s.box(x, key.y + h + 48, w, h, { fill: 'violet', label: 'what was said, line by line', sub: 'the file’s text' });
      s.arrow([[mid, words.y + h + 5], [mid, words.y + h + 28]]);
      const model = s.box(x, words.y + h + 34, w, h, { fill: 'amber', label: 'Claude 3 Opus', sub: 'gets the text and the six steps' });
      s.arrow([[mid, model.y + h + 5], [mid, model.y + h + 28]]);
      s.box(x, model.y + h + 34, w, h, { fill: 'green', label: '“Dr. Decker Keltner is a …”', sub: 'the first name comes out wrong', size: 13.5 });
      return model.y + 2 * h + 36;
    }
    const name = s.box(0, 28, w, h, { label: '“… Dacher Keltner | E219.txt”', sub: 'the file’s name, from the video title', size: 13.5 });
    const words = s.box(0, 28 + h + 22, w, h, { fill: 'violet', label: 'what was said, line by line', sub: 'the file’s text' });
    s.arrow([[name.right[0] + 6, name.right[1]], [x2 - 6, name.right[1]]]);
    s.box(x2, name.y, s.W - x2, h, { dash: true, label: 'a label in the results', sub: 'Claude never sees it' });
    const model = s.box(x2, words.y, 132, h, { fill: 'amber', label: 'Claude 3 Opus' });
    s.arrow([[words.right[0] + 6, words.right[1]], [x2 - 6, words.right[1]]]);
    const out = s.box(x2 + 132 + 32, words.y, s.W - x2 - 164, h, { fill: 'green', label: '“Dr. Decker\nKeltner …”', size: 13.5 });
    s.arrow([[model.right[0] + 5, model.right[1]], [out.left[0] - 6, out.left[1]]]);
    return words.y + h + 2;
  },
};

/** Two bars of the same width: where the tokens are, and where the money goes. */
export const bill = (read: number, written: number): Drawing => {
  const cost = [read * 15 / 1e6, written * 75 / 1e6], paid = cost[0] + cost[1], all = read + written, part = [written / all, cost[1] / paid];
  const percent = (value: number) => `${Math.round(value * 100)}%`, dollars = (value: number) => `$${value.toFixed(2)}`;
  return {
    alt: `Claude read ${count(read)} tokens and wrote ${count(written)}, which is ${percent(part[0])} of all tokens. Reading cost ${dollars(cost[0])} at $15 per million, and writing cost ${dollars(cost[1])} at $75 per million, which is ${percent(part[1])} of the ${dollars(paid)}.`,
    draw(s) {
      const h = 42, W = s.W, one = s.pick(28, 48), two = one + h + 44;
      const cut = part.map(share => W * (1 - share));
      s.text(0, 8, `Tokens: ${count(all)}`, { anchor: 'start', weight: 600 });
      s.text(W, s.pick(8, 32), `written: ${count(written)}, at $75 per million`, { anchor: 'end', size: 13 });
      s.box(0, one, cut[0], h, { fill: 'violet', label: `read: ${count(read)}, at $15 per million`, size: s.pick(14, 13) });
      s.box(cut[0], one, W - cut[0], h, { fill: 'green' });
      // the same two parts, stretched by their prices
      s.line([[0, one + h + 6], [0, two - 6]], { dash: true });
      s.line([[cut[0], one + h + 6], [cut[1], two - 6]], { dash: true });
      s.line([[W, one + h + 6], [W, two - 6]], { dash: true });
      s.box(0, two, cut[1], h, { fill: 'violet', label: `${dollars(cost[0])} to read`, size: s.pick(14, 13) });
      s.box(cut[1], two, W - cut[1], h, { fill: 'green' });
      s.text(0, two + h + 20, `Cost: ${dollars(paid)}`, { anchor: 'start', weight: 600 });
      s.text(W, two + h + 20, `${dollars(cost[1])} to write`, { anchor: 'end', size: 13 });
      return two + h + 29;
    },
  };
};
export const bill23 = bill(2969198, 59825);

export const playlist: Drawing = {
  alt: 'The playlist held 278 videos. Two had their transcripts turned off and 10 were from before 2021. Of the rest, 140 are from 2021 and 2022 and are in this post, and 126 are from 2023 and 2024 and are in Part 1.',
  draw(s) {
    const rows = 14, h = s.pick(12, 9), gap = s.pick(26, 14), top = 30;
    const parts: [number, Fill, string, string][] = [[2, 'coral', '2', s.pick('transcript\nturned off', 'no\ntext')], [10, 'grey', '10', s.pick('before\n2021', 'before\n2021')], [140, 'violet', '140', '2021 and 2022,\nthis post'], [126, 'blue', '126', '2023 and 2024,\nPart 1']];
    const cols = parts.map(([many]) => Math.ceil(many / rows)), free = s.pick([64, 48], [30, 42]);
    const w = (s.W - free[0] - free[1] - 3 * gap) / (cols[2] + cols[3]);
    s.text(0, 8, 'The playlist: 278 videos', { anchor: 'start', weight: 600 });
    let x = 0;
    parts.forEach(([many, fill, number, name], i) => {
      const wide = i < 2 ? free[i] : cols[i] * w, left = i < 2 ? x + wide / 2 - w / 2 : x, mid = x + wide / 2;
      s.cells(left, top, cols[i], rows, [w, h], (col, row) => col * rows + row < many && fill);
      s.text(mid, top + rows * h + 20, number, { size: 16, weight: 600 });
      s.text(mid, top + rows * h + 40, name, { size: s.pick(13, 12) });
      x += wide + gap;
    });
    return top + rows * h + 40 + 13 * 1.3 + 10;
  },
};

/** Transcripts drawn to scale in a 200K-token window. */
export const windowOf = (rows: [name: string, tokens: number][], all: [episodes: number, tokens: number]): Drawing => ({
  alt: `Claude 3 Opus can take in 200,000 tokens at once. ${rows.map(([name, tokens]) => `${name}: ${count(tokens)} tokens, ${Math.round(tokens / 2000)}% of that`).join('. ')}. All ${all[0]} together have ${count(all[1])} tokens, ${(all[1] / 200000).toFixed(1)} times what fits.`,
  draw(s) {
    const h = 26, W = s.W, step = 58;
    s.text(0, 8, 'One window: 200,000 tokens', { anchor: 'start', weight: 600 });
    rows.forEach(([name, tokens], i) => {
      const y = 52 + i * step, w = W * tokens / 200000;
      s.text(0, y - 13, name, { anchor: 'start', size: 13 });
      s.text(W, y - 13, `${count(tokens)} tokens, ${Math.round(tokens / 2000)}%`, { anchor: 'end', size: 13, tone: 'soft' });
      s.box(0, y, W, h);
      s.box(0, y, w, h, { fill: 'violet' });
    });
    const full = all[1] / 200000, y = 52 + rows.length * step + 34, unit = (W - Math.floor(full) * 4) / Math.ceil(full);
    s.text(0, y - 15, `All ${all[0]} transcripts: ${full.toFixed(1)} windows`, { anchor: 'start', weight: 600 });
    for (let i = 0; i < Math.ceil(full); i++) {
      s.box(i * (unit + 4), y, unit, h);
      s.box(i * (unit + 4), y, unit * Math.min(1, full - i), h, { fill: 'violet' });
    }
    return y + h + 2;
  },
});
export const window21 = windowOf([['The shortest transcript', 7125], ['The average one', 22342], ['The longest', 31636]], [140, 3127877]);

export const episode: Drawing = {
  alt: 'An average episode: 22,342 tokens go in and 471 come out. At $15 and $75 per million tokens, that is 33.5 cents for reading and 3.5 cents for writing, 37 cents in all.',
  draw(s) {
    const cell = s.pick(11, 9), pay = s.pick(20, 18), left = 0, x2 = s.pick(400, 0), h1 = 34;
    s.text(left, 8, 'Tokens in an average episode', { anchor: 'start', weight: 600 });
    s.text(left, 28, 'one square: 100 tokens', { anchor: 'start', size: 13, tone: 'soft' });
    s.cells(left, h1 + 14, 28, 8, cell, col => (col < 28 ? 'violet' : false));
    s.text(left, h1 + 14 + 8 * cell + 18, '22,342 tokens read', { anchor: 'start', size: 13 });
    const out = h1 + 14 + 8 * cell + 44;
    s.cells(left, out, 5, 1, cell, 'green');
    s.text(left + 5 * cell + 10, out + cell / 2, '471 tokens written', { anchor: 'start', size: 13 });
    let y = s.pick(8, out + 52);
    s.text(x2, y, 'What they cost', { anchor: 'start', weight: 600 });
    s.text(x2, y + 20, 'one square: 1 cent', { anchor: 'start', size: 13, tone: 'soft' });
    y += 40;
    const cents = (at: number, many: number, fill: Fill) => {
      for (let i = 0; i < many; i++) s.box(x2 + (i % 12) * (pay + 2), at + Math.floor(i / 12) * (pay + 2), pay * Math.min(1, many - i), pay, { fill, radius: 1 });
      return at + Math.ceil(many / 12) * (pay + 2);
    };
    y = cents(y, 33.5, 'violet');
    s.text(x2, y + 14, '33.5 cents, at $15 per million', { anchor: 'start', size: 13 });
    y = cents(y + 32, 3.5, 'green');
    s.text(x2, y + 14, '3.5 cents, at $75 per million', { anchor: 'start', size: 13 });
    return y + 26;
  },
};
