import type { Drawing, Sheet } from './kit.ts';

// The drawings of "Enhancing Claude 3.5 Sonnet with External Reasoning Capabilities".
// Violet is the thinking that is carried over, amber a model that is called, green the right answer.

/** Words in the saved outputs of the post, rounded. */
const WORDS = { deepseek: 670, gemini: 240, claude: 97 };

export const relay: Drawing = {
  alt: 'The question “9.11 and 9.8, which is greater?” goes to DeepSeek Reasoner and to Gemini 2.0 Flash Thinking. Each returns its thinking and an answer. The two answers are left out. The two texts of thinking go to Claude 3.5 Sonnet together with the question, and Claude answers “9.8 is greater than 9.11”.',
  draw(s) {
    // Three calls: DeepSeek, then Gemini, then Claude, who gets the question and the two texts at the same time.
    const call = (i: number) => i * 2.5, left = 5.3, third = 5.7;
    /** The models' answers arrive with the thinking and are then left out. */
    const unused = (x: number, y: number, w: number, i: number) => {
      s.box(x, y, w, 32, { fill: 'white', dash: true, faint: true });
      s.only(call(i) + 2, left, () => s.box(x, y, w, 32, { fill: 'green', label: 'answer', size: 13, weight: 400 }));
      s.at(left, () => s.text(x + w / 2, y + 16, 'answer, left out', { size: 13, tone: 'soft' }));
    };
    const question = '9.11 and 9.8,\nwhich is\ngreater?', names = ['DeepSeek\nReasoner', 'Gemini 2.0\nFlash Thinking'], words = [WORDS.deepseek, WORDS.gemini];
    if (s.narrow) {
      const w = 146, right = s.W - w;
      s.box(0, 0, s.W, 36, { label: '9.11 and 9.8, which is greater?' });
      names.forEach((name, i) => {
        const x = i * right, c = x + w / 2;
        s.arrow([[c, 42], [c, 62]]);
        s.move([[c, 36], [c, 68]], { at: call(i), seconds: 0.7 });
        s.lit(s.box(x, 68, w, 48, { fill: 'amber', label: name }), call(i) + 0.7, call(i) + 1.5);
        s.arrow([[c, 122], [c, 142]]);
        s.move([[c, 116], [c, 148]], { at: call(i) + 1.5, seconds: 0.6 });
        unused(x, 148, w, i);
        s.at(call(i) + 2, () => s.box(x, 180, w, 48, { fill: 'violet', label: 'thinking', sub: `about ${words[i]} words` }), { faint: true });
        s.arrow([[c, 234], [c, 254]]);
        s.move([[c, 234], [c, 260]], { at: third, seconds: 0.8 });
      });
      s.move([[s.W / 2, 36], [s.W / 2, 260]], { at: third, seconds: 0.8 });
      s.lit(s.box(0, 260, s.W, 50, { fill: 'amber', label: 'Claude 3.5 Sonnet', sub: 'reads the question and both texts' }), third + 0.8, third + 2);
      s.arrow([[s.W / 2, 316], [s.W / 2, 336]]);
      s.move([[s.W / 2, 310], [s.W / 2, 342]], { at: third + 2, seconds: 0.6 });
      s.at(third + 2.5, () => s.box(0, 342, s.W, 36, { fill: 'green', label: '9.8 is greater than 9.11.' }), { faint: true });
      return 380;
    }
    const gap = 30, w = [108, 118, 128, 112, 86], x = w.map((_, i) => w.slice(0, i).reduce((sum, one) => sum + one + gap, 0));
    const row = 84, step = row + 24, low = step + row, middle = low / 2;
    s.box(x[0], middle - 38, w[0], 76, { label: question });
    names.forEach((name, i) => {
      const y = i * step, c = y + row / 2, thinking = i ? y + 32 : y;
      const turn = x[0] + w[0] / 2, end = i ? middle + 44 : middle - 44;
      s.arrow([[turn, end], [turn, c], [x[1] - 6, c]]);
      s.move([[turn, end], [turn, c], [x[1], c]], { at: call(i), seconds: 0.7 });
      s.lit(s.box(x[1], c - 26, w[1], 52, { fill: 'amber', label: name }), call(i) + 0.7, call(i) + 1.5);
      s.arrow([[x[1] + w[1] + 6, c], [x[2] - 6, c]]);
      s.move([[x[1] + w[1], c], [x[2], c]], { at: call(i) + 1.5, seconds: 0.6 });
      s.at(call(i) + 2, () => s.box(x[2], thinking, w[2], 52, { fill: 'violet', label: 'thinking', sub: `about ${words[i]} words` }), { faint: true });
      unused(x[2], i ? y : y + 52, w[2], i);
      s.arrow([[x[2] + w[2] + 6, thinking + 26], [x[3] - 6, thinking + 26]]);
      s.move([[x[2] + w[2] + 6, thinking + 26], [x[3], thinking + 26]], { at: third, seconds: 0.8 });
    });
    s.move([[x[0] + w[0], middle], [x[3], middle]], { at: third, seconds: 0.8 });
    s.lit(s.box(x[3], 0, w[3], low, { fill: 'amber', label: 'Claude 3.5\nSonnet', sub: 'reads the\nquestion and\nboth texts' }), third + 0.8, third + 2);
    s.arrow([[x[3] + w[3] + 6, middle], [x[4] - 6, middle]]);
    s.move([[x[3] + w[3], middle], [x[4], middle]], { at: third + 2, seconds: 0.6 });
    s.at(third + 2.5, () => s.box(x[4], middle - 38, w[4], 76, { fill: 'green', label: '9.8 is\ngreater\nthan 9.11.' }), { faint: true });
    return low + 2;
  },
};

export const trap: Drawing = {
  alt: 'Two readings of 9.8 and 9.11. On a number line from 9 to 10, 9.8 lies far to the right of 9.11, so 9.8 is greater. In a row of Bible verses, 9:11 comes three places after 9:8, so 9.11 seems greater.',
  draw(s) {
    const from = s.pick(166, 14), to = s.pick(660, 298), long = to - from;
    const title = (y: number, name: string, sub: string) => {
      s.text(0, y, name, { size: 13.5, weight: 600, anchor: 'start' });
      s.text(0, y + 18, sub, { size: 12.5, tone: 'soft', anchor: 'start' });
    };
    title(s.pick(22, 8), 'As numbers', '9.8 is greater');
    const y = s.pick(38, 74), at = (value: number) => from + (value - 9) * long;
    s.line([[from, y], [to, y]]);
    for (let i = 0; i <= 10; i++) s.raw(`<path d="M${at(9 + i / 10).toFixed(1)} ${y - 4}v8" class="l-soft"/>`);
    s.text(at(9), y + 20, '9', { size: 13, tone: 'soft' });
    s.text(at(10), y + 20, '10', { size: 13, tone: 'soft' });
    s.dot(at(9.11), y, 7, 'white');
    s.dot(at(9.8), y, 7, 'green');
    s.text(at(9.11), y - 20, '9.11', { weight: 500 });
    s.text(at(9.8), y - 20, '9.8', { weight: 500 });
    const low = s.pick(84, 118);
    s.rule(low);
    title(low + s.pick(32, 26), 'As verses', '9:11 comes later');
    const first = s.pick(1, 7), count = 13 - first, w = (s.pick(672, 312) - s.pick(from - 14, 0)) / count, left = s.pick(from - 14, 0), top = low + s.pick(24, 60);
    for (let verse = first; verse <= 12; verse++) {
      const fill = verse === 11 ? 'coral' : verse === 8 ? 'white' : 'none', known = verse === 11 || verse === 8;
      s.box(left + (verse - first) * w, top, w, 34, { fill, radius: 0 });
      s.text(left + (verse - first + 0.5) * w, top + 17, `9:${verse}`, { size: 13, weight: known ? 600 : 400, tone: known ? 'ink' : 'soft' });
    }
    return top + 36;
  },
};

/** One response: the path to it, and its two texts, with the first words of the post's own output. */
function answer(s: Sheet, x: number, y: number, w: number, name: string, path: string, parts: [key: string, says: string][]) {
  s.text(x, y + 8, name, { size: 13.5, weight: 600, anchor: 'start' });
  s.box(x, y + 24, w, 158, { fill: 'white' });
  s.text(x + 12, y + 42, path, { size: 12, mono: true, anchor: 'start' });
  parts.forEach(([key, says], i) => {
    const top = y + 60 + i * 58;
    s.box(x + 12, top, w - 24, 50, { fill: i ? 'none' : 'violet' });
    s.text(x + 24, top + 16, key, { size: 12.5, mono: true, weight: 500, anchor: 'start' });
    s.text(x + w - 24, top + 16, i ? 'the answer' : 'the thinking', { size: 12.5, anchor: 'end' });
    s.text(x + 24, top + 34, says, { size: 12.5, tone: 'soft', anchor: 'start' });
  });
  return y + 182;
}

export const fields: Drawing = {
  alt: 'Where the thinking is in each response. DeepSeek: response.choices[0].message has reasoning_content, which starts “Okay, so I need to figure out”, and content, which starts “To determine whether 9.11 or 9.8”. Gemini: response.candidates[0].content.parts is a list. The part with thought set to True starts “1. Understand the question”. The part without it starts “To determine which number”.',
  draw(s) {
    const w = s.pick(324, 312);
    const end = answer(s, 0, 0, w, 'DeepSeek Reasoner', 'response.choices[0].message', [['reasoning_content', '“Okay, so I need to figure out…”'], ['content', '“To determine whether 9.11 or 9.8…”']]);
    return answer(s, s.W - w, s.pick(0, end + 24), w, 'Gemini 2.0 Flash Thinking', 'response.candidates[0].content.parts', [['thought: True', '“1. Understand the question: …”'], ['no thought flag', '“To determine which number…”']]) + 2;
  },
};

export const message: Drawing = {
  alt: 'The request to Claude. The system prompt says “You are an advanced reasoning model that utilizes thinking steps from multiple AI models”. The user message has three parts: the question, DeepSeek’s reasoning of about 670 words, and Gemini’s reasoning of about 240 words. Claude 3.5 Sonnet replies “9.8 is greater than 9.11” and explains it in 97 words.',
  draw(s) {
    const w = s.pick(412, 312), scale = 0.16, pad = 14;
    s.text(0, 8, 'system', { size: 13.5, weight: 600, anchor: 'start' });
    s.box(0, 24, w, 62);
    s.text(pad, 45, s.pick('“You are an advanced reasoning model that utilizes thinking\nsteps from multiple AI models to provide accurate answers. …”', '“You are an advanced reasoning model\nthat utilizes thinking steps from…”'), { size: 13, anchor: 'start' });
    s.text(0, 110, 'user message', { size: 13.5, weight: 600, anchor: 'start' });
    let y = 126;
    const top = y, tall = [WORDS.deepseek * scale, WORDS.gemini * scale];
    const end = top + 44 + 28 + tall[0] + 34 + tall[1] + pad;
    s.box(0, top, w, end - top);
    s.text(pad, y + 22, s.pick('Question: Which number is greater between 9.11 and 9.8:', 'Question: Which number is greater…'), { size: 13, anchor: 'start' });
    y += 44;
    ([['DeepSeek’s reasoning:', '{reasoning_content_deepseek}', WORDS.deepseek], ['Gemini’s reasoning:', '{reasoning_content_gemini}', WORDS.gemini]] as const).forEach(([title, name, words], i) => {
      s.text(pad, y + 8, title, { size: 13, anchor: 'start' });
      s.box(pad, y + 22, w - 2 * pad, tall[i], { fill: 'violet' });
      const c = y + 22 + tall[i] / 2;
      if (s.narrow) s.text(w - pad, y + 8, `${words} words`, { size: 12.5, tone: 'soft', anchor: 'end' });
      else s.text(w - pad - 12, c, `about ${words} words`, { size: 12.5, tone: 'soft', anchor: 'end' });
      s.text(pad + 12, c, name, { size: 12.5, mono: true, anchor: 'start' });
      y += 22 + tall[i] + 12;
    });
    if (s.narrow) {
      s.arrow([[w / 2, end + 6], [w / 2, end + 26]]);
      s.box(0, end + 32, w, 36, { fill: 'amber', label: 'Claude 3.5 Sonnet' });
      s.arrow([[w / 2, end + 74], [w / 2, end + 94]]);
      s.box(0, end + 100, w, 50, { fill: 'green', label: '9.8 is greater than 9.11.', sub: `and why, in ${WORDS.claude} words` });
      return end + 152;
    }
    const x = w + 44, wide = s.W - x, c = (24 + end) / 2;
    s.brace(24, end, w + 10);
    s.arrow([[w + 14, c - 56], [x - 6, c - 56]]);
    s.box(x, c - 84, wide, 56, { fill: 'amber', label: 'Claude 3.5 Sonnet' });
    s.arrow([[x + wide / 2, c - 22], [x + wide / 2, c + 10]]);
    s.box(x, c + 16, wide, 56, { fill: 'green', label: '9.8 is greater than 9.11.', sub: `and why, in ${WORDS.claude} words` });
    return end + 2;
  },
};

/** Which text of the post uses which check: DeepSeek's thinking, Gemini's thinking, Claude's answer. */
const CHECKS: [name: string, narrow: string, uses: [boolean, boolean, boolean]][] = [
  ['Compare the tenths: 1 and 8', 'Compare the tenths:\n1 and 8', [true, true, true]],
  ['Write 9.8 as 9.80, then compare', 'Write 9.8 as 9.80,\nthen compare', [true, true, true]],
  ['Use fractions: 11/100 and 80/100', 'Use fractions:\n11/100 and 80/100', [true, false, false]],
  ['Subtract: 9.80 − 9.11 = 0.69', 'Subtract:\n9.80 − 9.11 = 0.69', [true, false, false]],
  ['Picture a number line', 'Picture a\nnumber line', [false, true, false]],
];

export const checks: Drawing = {
  alt: 'Five checks and who used them. Comparing the tenths and writing 9.8 as 9.80 are in DeepSeek’s thinking, in Gemini’s thinking and in Claude’s answer. Fractions and the subtraction are only in DeepSeek’s thinking. The number line is only in Gemini’s thinking.',
  draw(s) {
    const w = s.pick(116, 56), gap = s.pick(10, 6), from = s.W - 3 * w - 2 * gap, top = s.pick(42, 26), h = s.pick(30, 38), step = h + 10;
    [['DeepSeek’s\nthinking', 'DeepSeek'], ['Gemini’s\nthinking', 'Gemini'], ['Claude’s\nanswer', 'Claude']].forEach(([wide, narrow], i) => {
      const x = from + i * (w + gap) + w / 2;
      s.text(x, 8, s.pick(wide, narrow), { size: s.pick(13.5, 12.5), weight: 600 });
    });
    CHECKS.forEach(([name, small, uses], row) => {
      const y = top + row * step;
      s.text(0, y + h / 2 - s.pick(0, 8), s.pick(name, small), { size: 13, anchor: 'start', weight: uses[2] ? 500 : 400 });
      uses.forEach((used, i) => s.box(from + i * (w + gap), y, w, h, { fill: used ? (i === 2 ? 'green' : 'violet') : 'none', faint: !used }));
    });
    return top + CHECKS.length * step - 8;
  },
};
