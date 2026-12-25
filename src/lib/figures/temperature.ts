import type { Drawing, Fill, Sheet } from './kit.ts';

// The drawings of "Understanding OpenAI ChatCompletion Model Parameters". The numbers come from the post's own
// code and output, and all arithmetic is done here.

/** The odds of the 20 example words, as in the post's code. */
const ODDS = [0.19, 0.12, 0.1, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.03, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01];
const share = (list: number[]) => { const all = list.reduce((a, b) => a + b); return list.map(p => p / all); };
const heat = (odds: number[], t: number) => share(odds.map(p => p ** (1 / t)));
/** How many words top_p keeps: from the likeliest down, until together they reach it. */
const kept = (odds: number[], p: number) => { let sum = 0; return odds.findIndex(o => (sum += o) >= p - 1e-9) + 1; };
const percent = (p: number) => (p > 0.0095 ? `${Math.round(p * 100)}%` : `${(p * 100).toFixed(2)}%`);

/** Bars that stand on a line. A width of 0 between them is fine: each has its own edge. */
function bars(s: Sheet, x: number, floor: number, w: number, gap: number, heights: number[], fill: (i: number) => Fill) {
  s.raw(heights.map((h, i) => (h === 0 ? '' : `<rect x="${(x + i * (w + gap)).toFixed(2)}" y="${(floor - Math.max(h, 0.8)).toFixed(2)}" width="${w}" height="${Math.max(h, 0.8).toFixed(2)}" class="f-${fill(i)}"/>`)).join(''));
  s.line([[x - 2, floor], [x + heights.length * (w + gap) - gap + 2, floor]]);
}

export const pick: Drawing = {
  alt: 'The text so far, Machine learning is, goes into GPT-3.5 Turbo, which gives odds for every possible next token. The penalties lower tokens that were already used, temperature makes the odds flatter or steeper, top_p drops the tail, and one token is picked, here like. It joins the text and the next round starts.',
  draw(s) {
    const first = ODDS.slice(0, 8), used = 1;
    const fined = share(first.map((p, i) => (i === used ? p * Math.exp(-1) : p))), flat = heat(fined, 1.9);
    const order = [...flat].sort((a, b) => b - a), least = order[kept(order, 0.6) - 1];
    const stages: [string, string, number[], (i: number) => Fill][] = [
      ['GPT-3.5\nTurbo', 'odds for\nevery token', share(first), () => 'violet'],
      ['penalties', 'lower a\nused token', fined, i => (i === used ? 'coral' : 'violet')],
      ['temperature', 'flatter or\nsteeper', flat, () => 'violet'],
      ['top_p', 'the least\nlikely go', flat.map(p => (p >= least ? p : 0)), () => 'violet'],
    ];
    // When the odds reach a step. There they stand for a moment as they came, and then the step changes them.
    const reach = (i: number) => 0.6 + i * 1.4, picked = reach(4), joined = picked + 1.8;
    const change = (i: number, bar: (odds: number[], fill: (i: number) => Fill) => void) => {
      if (i) s.only(reach(i), reach(i) + 0.9, () => bar(stages[i - 1][2], () => 'violet'));
      s.at(reach(i) + (i ? 0.55 : 0.4), () => bar(stages[i][2], stages[i][3]));
    };
    if (s.narrow) {
      const x = 22, w = 128, h = 46, step = 70, right = x + w + 26;
      s.lit(s.box(x, 0, w, h, { label: 'Machine\nlearning is', size: 14 }), joined, joined + 0.6);
      s.text(right, h / 2, 'the text so far', { size: 13, tone: 'soft', anchor: 'start' });
      stages.forEach(([name, note], i) => {
        const y = (i + 1) * step;
        s.arrow([[x + w / 2, y - step + h + 4], [x + w / 2, y - 6]]);
        s.move([[x + w / 2, y - step + h], [x + w / 2, y]], { at: reach(i) - 0.5, seconds: 0.5 });
        s.lit(s.box(x, y, w, h, { fill: i ? 'white' : 'amber', label: name }), reach(i), reach(i) + 0.9);
        change(i, (odds, fill) => bars(s, right, y + h - 2, 5.5, 1.5, odds.map(p => p * 150), fill));
        s.text(right + 62, y + h / 2 - 8, note, { size: 12.5, tone: 'soft', anchor: 'start' });
      });
      const y = 5 * step;
      s.arrow([[x + w / 2, y - step + h + 4], [x + w / 2, y - 6]]);
      s.move([[x + w / 2, y - step + h], [x + w / 2, y]], { at: picked - 0.5, seconds: 0.5 });
      s.at(picked, () => s.box(x, y, w, 34, { fill: 'green', label: 'like' }), { faint: true });
      s.text(right, y + 17, 'the pick joins the text', { size: 13, tone: 'soft', anchor: 'start' });
      const back: [number, number][] = [[x - 4, y + 17], [4, y + 17], [4, h / 2], [x - 6, h / 2]];
      s.arrow(back);
      s.move(back, { at: picked + 0.7, seconds: 1.1 });
      return y + 38;
    }
    const w = 94, gap = 21.6, h = 48, at = (i: number) => i * (w + gap);
    s.lit(s.box(0, 0, w, h, { label: 'Machine\nlearning is' }), joined, joined + 0.6);
    s.text(w / 2, h + 20, 'the text\nso far', { size: 12.5, tone: 'soft' });
    stages.forEach(([name, note], i) => {
      const x = at(i + 1);
      s.arrow([[x - gap + 4, h / 2], [x - 6, h / 2]]);
      s.move([[x - gap, h / 2], [x, h / 2]], { at: reach(i) - 0.5, seconds: 0.5 });
      s.lit(s.box(x, 0, w, h, { fill: i ? 'white' : 'amber', label: name }), reach(i), reach(i) + 0.9);
      s.text(x + w / 2, h + 20, note, { size: 12.5, tone: 'soft' });
      change(i, (odds, fill) => bars(s, x + 7, 152, 8, 2.3, odds.map(p => p * 170), fill));
    });
    s.arrow([[at(5) - gap + 4, h / 2], [at(5) - 6, h / 2]]);
    s.move([[at(5) - gap, h / 2], [at(5), h / 2]], { at: picked - 0.5, seconds: 0.5 });
    s.at(picked, () => s.box(at(5), 0, w, h, { fill: 'green', label: 'like' }), { faint: true });
    s.text(at(5) + w / 2, h + 20, 'one token,\npicked', { size: 12.5, tone: 'soft' });
    const low = 180, back: [number, number][] = [[at(5) + w / 2, 106], [at(5) + w / 2, low], [w / 2, low], [w / 2, 106]];
    s.arrow(back);
    s.move(back, { at: picked + 0.7, seconds: 1.1 });
    s.text(s.W / 2, low + 16, 'the pick joins the text, and the next round starts', { size: 13 });
    return low + 26;
  },
};

/** The first five tokens of the answer at temperature 0, with their log probabilities, from the post's output. */
const TOKENS: [string, number][] = [['Machine', -0.001537835], ['learning', -0.00058532227], ['is', -0.00044044392], ['like', -0.31134152], ['having', -1.0659788]];

export const shade: Drawing = {
  alt: 'The first five tokens of an answer with their log probabilities and probabilities: Machine −0.0015 or 99.85%, learning −0.0006 or 99.94%, is −0.0004 or 99.96%, like −0.3113 or 73%, having −1.0660 or 34%. The likelier the token, the darker its green.',
  draw(s) {
    const rows = TOKENS.map(([word, log]) => ({ word, log: `−${Math.abs(log).toFixed(4)}`, p: Math.exp(log) }));
    const said = (p: number) => `${(p * 100).toFixed(p > 0.9 ? 2 : 0)}%`;
    const green = (x: number, y: number, w: number, h: number, p: number) => {
      s.box(x, y, w, h);
      s.raw(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="2" fill="var(--green)" fill-opacity="${(p * 0.6).toFixed(2)}"/>`);
    };
    if (s.narrow) {
      const w = 92, h = 34, step = 42, a = 164, b = 268;
      s.text(w / 2, 8, 'token', { size: 13, tone: 'soft' });
      s.text(a, 8, 'logprob', { size: 13, tone: 'soft' });
      s.text(b, 8, 'probability', { size: 13, tone: 'soft' });
      rows.forEach(({ word, log, p }, i) => {
        const y = 24 + i * step;
        green(0, y, w, h, p);
        s.text(w / 2, y + h / 2, word, { weight: 500 });
        s.text(a, y + h / 2, log, { size: 13, mono: true });
        s.arrow([[a + 34, y + h / 2], [b - 34, y + h / 2]]);
        s.text(b, y + h / 2, said(p), { weight: 600 });
      });
      return 24 + 5 * step - 6;
    }
    const from = 132, w = 100, gap = 10, h = 38;
    [['the token', 19], ['logprob', 64], ['probability', 114]].forEach(([name, y]) => s.text(0, y as number, name as string, { size: 13, tone: 'soft', anchor: 'start' }));
    rows.forEach(({ word, log, p }, i) => {
      const x = from + i * (w + gap), c = x + w / 2;
      green(x, 0, w, h, p);
      s.text(c, h / 2, word, { weight: 500 });
      s.text(c, 64, log, { size: 13, mono: true });
      s.arrow([[c, 77], [c, 100]]);
      s.text(c, 114, said(p), { weight: 600 });
    });
    s.text(0, 89, 'eˣ', { size: 13, tone: 'soft', anchor: 'start' });
    return 124;
  },
};

/** The scores of the two candidates for the fourth token, from the outputs at temperature 0 and at top_p 1. */
const LIKE = -0.31134152, WHEN = -1.7854097;
const minus = (value: number, digits = 2) => `−${Math.abs(value).toFixed(digits)}`;

export const worked: Drawing = {
  alt: `The scores of two tokens, like at −0.31 and when at −1.79, divided by three temperatures and turned into shares. ${[0.2, 1, 1.6].map(t => { const [a, b] = share([Math.exp(LIKE / t), Math.exp(WHEN / t)]); return `At ${t}, like gets ${a > 0.99 ? (a * 100).toFixed(1) + '%' : percent(a)} and when ${percent(b)}`; }).join('. ')}.`,
  draw(s) {
    const temps = [0.2, 1, 1.6];
    const lines = temps.map(t => {
      const powers = [LIKE, WHEN].map(score => Math.exp(score / t)), parts = share(powers);
      return { t, rows: [LIKE, WHEN].map((score, i) => ({ word: i ? 'when' : 'like', sum: `${minus(score)} ÷ ${t} = ${minus(score / t)}`, power: powers[i] < 0.01 ? powers[i].toFixed(4) : powers[i].toFixed(2), part: parts[i], said: parts[i] > 0.99 ? `${(parts[i] * 100).toFixed(1)}%` : percent(parts[i]), fill: (i ? 'blue' : 'violet') as Fill })) };
    });
    if (s.narrow) {
      let y = 8;
      lines.forEach(({ t, rows }, i) => {
        if (i) { s.rule(y); y += 24; }
        s.text(0, y, `Temperature ${t}`, { size: 13.5, weight: 600, anchor: 'start' });
        y += 28;
        for (const { word, sum, power, part, said, fill } of rows) {
          s.text(0, y, word, { anchor: 'start', weight: 500 });
          s.text(50, y, sum, { anchor: 'start', size: 12.5, mono: true });
          s.text(s.W, y, `eˣ = ${power}`, { anchor: 'end', size: 12.5, tone: 'soft' });
          s.box(50, y + 13, Math.max(1.5, part * 200), 13, { fill, radius: 1 });
          s.text(50 + Math.max(1.5, part * 200) + 8, y + 19.5, said, { anchor: 'start', size: 13, weight: 600 });
          y += 48;
        }
        y -= 4;
      });
      return y - 10;
    }
    const a = 122, b = 172, c = 398, d = 472, wide = 150;
    const head = { size: 13, tone: 'soft' as const, anchor: 'start' as const };
    s.text(b, 8, 'score ÷ temperature', head);
    s.text(c, 8, 'eˣ', { ...head, anchor: 'end' });
    s.text(d, 8, 'share of the two', head);
    lines.forEach(({ t, rows }, i) => {
      const top = 30 + i * 78;
      s.rule(top);
      s.text(0, top + 39, `Temperature ${t}`, { size: 13.5, weight: 600, anchor: 'start' });
      rows.forEach(({ word, sum, power, part, said, fill }, k) => {
        const y = top + 25 + k * 28;
        s.text(a, y, word, { anchor: 'start', weight: 500 });
        s.text(b, y, sum, { anchor: 'start', size: 13, mono: true });
        s.text(c, y, power, { anchor: 'end', size: 13, mono: true });
        s.arrow([[c + 16, y], [d - 14, y]]);
        s.box(d, y - 8, Math.max(1.5, part * wide), 16, { fill, radius: 1 });
        s.text(d + Math.max(1.5, part * wide) + 8, y, said, { anchor: 'start', size: 13, weight: 600 });
      });
    });
    return 30 + 3 * 78 - 8;
  },
};

export const spread: Drawing = {
  alt: `The odds of 20 words at three temperatures. ${[0.4, 1, 1.9].map(t => { const now = heat(ODDS, t); return `At ${t} the first word has ${percent(now[0])} and the last ${percent(now[19])}`; }).join('. ')}.`,
  draw(s) {
    const temps = [0.4, 1, 1.9], names = ['Temperature 0.4', 'Temperature 1', 'Temperature 1.9'], notes = ['steeper', 'unchanged', 'flatter'];
    const w = s.pick(208, 312), tall = s.pick(270, 200), slot = w / 20, bar = slot - s.pick(2, 3), most = heat(ODDS, 0.4)[0] * tall;
    let top = 0;
    temps.forEach((t, i) => {
      const now = heat(ODDS, t), x = s.pick(i * (w + 24), 0), floor = top + 44 + s.pick(most, now[0] * tall);
      s.text(x, top + 8, names[i], { size: 13.5, weight: 600, anchor: 'start' });
      s.text(x + w, top + 8, notes[i], { size: 12.5, tone: 'soft', anchor: 'end' });
      bars(s, x + 1, floor, bar, slot - bar, now.map(p => p * tall), k => (k ? 'violet' : 'deep'));
      s.text(x, floor - now[0] * tall - 11, percent(now[0]), { size: 13, weight: 600, anchor: 'start' });
      s.text(x + w, floor - now[19] * tall - 11, percent(now[19]), { size: 13, weight: 600, anchor: 'end' });
      s.text(x, floor + 14, 'word0', { size: 12.5, tone: 'soft', anchor: 'start' });
      s.text(x + w, floor + 14, 'word19', { size: 12.5, tone: 'soft', anchor: 'end' });
      if (s.narrow) top = floor + 44;
    });
    return s.pick(44 + most + 22, top - 22);
  },
};

export const cut: Drawing = {
  alt: `The same 20 words with two settings of top_p. ${[0.8, 0.2].map(p => { const n = kept(ODDS, p), now = share(ODDS.slice(0, n)); return `At ${p} the ${n} likeliest stay, and word0 goes from 19% to ${percent(now[0])}`; }).join('. ')}.`,
  draw(s) {
    const w = 312, slot = w / 20, bar = slot - 3, tall = 480, count = ['', '', 'two words', '', '', '', '', '', '', 'nine words'];
    [0.8, 0.2].forEach((p, i) => {
      const n = kept(ODDS, p), now = share(ODDS.slice(0, n)), x = s.pick(i * (s.W - w), 0), top = s.pick(0, i * 196), floor = top + 124;
      const upTo = (k: number) => ODDS.slice(0, k).reduce((a, b) => a + b, 0), sum = upTo(n);
      // The odds are added up from the likeliest word down. When they reach p, the rest is dropped.
      const added = (k: number) => 0.4 + i * 6.1 + Math.min(k, 2) * 0.8 + Math.max(k - 2, 0) * 0.5, end = added(n) + 0.2;
      const rects = (from: number, to: number, look: string) => s.raw(ODDS.slice(from, to).map((o, k) => `<rect x="${(x + 1 + (from + k) * slot).toFixed(2)}" y="${(floor - o * tall).toFixed(2)}" width="${bar}" height="${(o * tall).toFixed(2)}" class="f-${look}"/>`).join(''));
      s.text(x, top + 8, `top_p ${p}`, { size: 13.5, weight: 600, anchor: 'start' });
      s.only(-1, end + 0.35, () => rects(0, 20, 'grey'));
      for (let k = 0; k < n; k++) {
        s.at(added(k), () => rects(k, k + 1, 'violet'));
        s.only(added(k), k < n - 1 ? added(k + 1) : end, () => s.text(x + k * slot, floor + 15, percent(upTo(k + 1)), { size: 13, anchor: 'start', weight: 600 }));
      }
      const note = (text: string) => s.text(x + bar + 9, floor - ODDS[0] * tall + 8, text, { size: 13, anchor: 'start' });
      s.only(-1, end, () => note('word0: 19%'));
      s.at(end, () => rects(n, 20, 'white dash'));
      s.line([[x - 1, floor], [x + w, floor]]);
      s.at(end, () => {
        note(`word0: 19%, now ${percent(now[0])}`);
        const edge = x + n * slot - 1;
        s.line([[x, floor + 7], [x, floor + 12], [edge, floor + 12], [edge, floor + 7]]);
        s.line([[edge + 4, floor + 7], [edge + 4, floor + 12], [x + w, floor + 12], [x + w, floor + 7]]);
        const said = `${count[n]}, ${Math.round(sum * 100)}%`;
        if (n > 5) s.text((x + edge) / 2, floor + 26, `kept: ${said}`, { size: 13 });
        else s.text(x, floor + 26, `kept: ${said}`, { size: 13, anchor: 'start' });
        s.text(n > 5 ? (edge + 4 + x + w) / 2 : (x + 130 + x + w) / 2, floor + 26, 'never picked', { size: 13, tone: 'soft' });
      });
    });
    return s.pick(160, 196 + 160);
  },
};

/** Where the answers part, from the outputs. `runs` are the settings that led to an answer: temperature and top_p. */
type Fork = { said: string; at: string; fill: Fill; runs?: [number, number][]; next?: Fork[] };
const TREE: Fork = {
  said: 'Machine learning is', at: '', fill: 'white', next: [
    { said: 'like', at: 'word 4, odds 73%', fill: 'violet', next: [
      { said: 'Just like how', at: 'from word 18', fill: 'violet', next: [
        { said: 'the computer', at: 'from word 81', fill: 'violet', runs: [[0, 1], [1, 0.2], [1.5, 0.2]] },
        { said: 'a computer', at: 'from word 81', fill: 'violet', runs: [[0.2, 0.2]] },
      ] },
      { said: 'It’s like when', at: 'from word 18', fill: 'violet', runs: [[0.2, 1]] },
    ] },
    { said: 'when', at: 'word 4, odds 17%', fill: 'blue', next: [
      { said: 'computers', at: 'word 5, odds 78%', fill: 'blue', runs: [[1, 1]] },
      { said: 'computer', at: 'word 5, under 1%', fill: 'blue', next: [
        { said: 'That’s how', at: 'from word 56', fill: 'blue', runs: [[1.6, 1]] },
        { said: 'Machine learning', at: 'from word 56', fill: 'blue', runs: [[1.6, 1]] },
      ] },
    ] },
  ],
};

export const paths: Drawing = {
  alt: 'A tree of the answers. After “Machine learning is”, the runs with a low temperature or a low top_p take “like”, and the runs with a temperature of 1 or 1.6 take “when”. Temperature 0, top_p 0.2 and top_p 0.2 with temperature 1.5 give the same answer to the last word. The two runs at temperature 1.6 part after 55 words.',
  draw(s) {
    if (s.narrow) {
      let y = 0;
      const row = (fork: Fork, level: number): number => {
        const x = level * 18, w = s.W - x, h = 32 + (fork.runs?.length ?? 0) * 17, top = y;
        s.box(x, top, w, h, { fill: fork.fill });
        s.text(x + 10, top + 16, fork.said, { anchor: 'start', weight: 500 });
        if (fork.at) s.text(s.W - 10, top + 16, fork.at, { anchor: 'end', size: 12.5, tone: 'soft' });
        fork.runs?.forEach(([t, p], i) => s.text(x + 10, top + 34 + i * 17, `temperature ${t}, top_p ${p}`, { anchor: 'start', size: 12.5 }));
        y += h + 8;
        const ends = fork.next?.map(next => row(next, level + 1)) ?? [];
        if (ends.length) for (const end of ends) s.line([[x + 7, top + h + 1], [x + 7, end], [x + 15, end]]);
        return top + 16;
      };
      row(TREE, 0);
      return y - 6;
    }
    const cols = [[0, 92], [122, 116], [268, 116], [412, 126]], h = 42, gap = 14, line = 19;
    s.text(588, 8, 'temperature', { size: 13, tone: 'soft' });
    s.text(652, 8, 'top_p', { size: 13, tone: 'soft' });
    let y = 28;
    const place = (fork: Fork, level: number): number => {
      const [x, w] = cols[level];
      let middle: number;
      if (fork.runs) {
        const tall = Math.max(h, fork.runs.length * line + 6);
        middle = y + tall / 2;
        const start = middle - ((fork.runs.length - 1) * line) / 2;
        fork.runs.forEach(([t, p], i) => { s.text(588, start + i * line, String(t), { size: 13.5 }); s.text(652, start + i * line, String(p), { size: 13.5 }); });
        if (level < 3) s.line([[x + w + 8, middle], [530, middle]], { dash: true });
        y += tall + gap;
      } else {
        const ends = fork.next!.map(next => place(next, level + 1)), to = cols[level + 1][0];
        middle = (ends[0] + ends.at(-1)!) / 2;
        for (const end of ends) s.arrow([[x + w + 4, middle], [(x + w + to) / 2, middle], [(x + w + to) / 2, end], [to - 5, end]]);
      }
      s.box(x, middle - h / 2, w, h, { fill: fork.fill, label: level ? fork.said : fork.said.replace(' ', '\n'), sub: fork.at || undefined });
      return middle;
    };
    place(TREE, 0);
    return y - gap + 2;
  },
};

/** Which of the ten slogans say ChatGPT, from the outputs with a frequency penalty of 2 and a presence penalty of 1.5. */
const SAYS = { frequency: [1, 1, 1, 1, 1, 1, 0, 0, 0, 0], presence: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1] };

export const penalty: Drawing = {
  alt: 'What the two penalties take off the score of ChatGPT before each of ten slogans. A frequency penalty of 2 takes off 0, 2, 4, 6, 8, 10 and then 12 points, and the last four slogans no longer say ChatGPT. A presence penalty of 1.5 takes off 1.5 points once, and all ten slogans say it.',
  draw(s) {
    const w = 312, gap = 4, cell = (w - 9 * gap) / 10, unit = 7;
    // The slogans are written one by one, first with the one penalty and then with the other. Points come off, and then the slogan is there.
    const when = (i: number, k: number) => 0.2 + i * 4.9 + Math.min(k, 2) * 0.9 + Math.max(k - 2, 0) * (i ? 0.2 : 0.36);
    ([['frequency_penalty=2', 'frequency', 2], ['presence_penalty=1.5', 'presence', 1.5]] as const).forEach(([title, kind, size], i) => {
      const x = s.pick(i * (s.W - w), 0), top = s.pick(0, i * 192), floor = top + (s.narrow && i ? 62 : 130);
      s.text(x, top + 8, title, { size: 13.5, weight: 600, anchor: 'start' });
      let used = 0;
      SAYS[kind].forEach((says, k) => {
        const off = kind === 'frequency' ? used * size : used ? size : 0, left = x + k * (cell + gap);
        s.at(when(i, k), () => {
          if (off) s.box(left, floor - off * unit, cell, off * unit, { fill: 'coral', radius: 0 });
          s.text(left + cell / 2, floor - off * unit - 10, off ? `−${off}` : '0', { size: 12.5 });
        });
        s.at(when(i, k) + (k < 2 ? 0.45 : 0.15), () => s.box(left, floor + 8, cell, 26, { fill: says ? 'violet' : 'white', dash: !says, label: undefined }));
        s.text(left + cell / 2, floor + 21, String(k + 1), { size: 13, weight: 500, tone: says ? 'ink' : 'soft' });
        used += says;
      });
      s.line([[x, floor], [x + w, floor]]);
    });
    const y = s.pick(188, 192 + 120);
    return y + s.key(0, y, [['coral', 'points off its score'], ['violet', 'slogan says ChatGPT'], ['white', 'slogan doesn’t']], { gap: 18 }) - 4;
  },
};
