import type { Drawing, Fill } from './kit.ts';

// The drawings of "Morning with Jarvis: an AI news briefing from your social media feeds".
// Violet is our own Python, amber a model at OpenAI, blue the code interpreter and green what reaches the phone.

const SITES: [string, number][] = [['Twitter search', 5], ['Reddit, r/OpenAI', 5], ['OpenAI forum', 3], ['GitHub trending', 3], ['Hacker News', 1]];

export const pipeline: Drawing = {
  alt: 'Seventeen screenshots of five sites go through pytesseract, which reads the text, to gpt-4-1106-preview, which writes one article with ten stories. export_audio turns the article into news.mp3. get_ddg_news_urls finds a link for each story and the code interpreter writes news.docx. Two functions send both files to Telegram.',
  draw(s) {
    const pitch = s.pick(26, 24), at = s.pick(130, 126), cell: [number, number] = [22, 15];
    s.text(0, 8, '17 screenshots, taken by Selenium', { anchor: 'start', weight: 600, size: 13.5 });
    SITES.forEach(([name, count], i) => {
      s.text(0, 38 + i * pitch, name, { anchor: 'start', size: 13.5 });
      s.cells(at, 30.5 + i * pitch, count, 1, cell, 'grey', 5);
    });
    const key: [Fill, string][] = [['violet', 'our code'], ['amber', 'a model at OpenAI'], ['blue', 'a sandbox at OpenAI'], ['green', 'what we get']];
    if (s.narrow) {
      const W = s.W, w = 148, right = W - w, mid = W / 2, down = (x: number, y: number) => s.arrow([[x, y + 5], [x, y + 21]]);
      let y = 150;
      down(mid, y); y += 27;
      s.box(0, y, W, 44, { fill: 'violet', label: 'pytesseract', sub: 'reads the text in the pictures' }); y += 44;
      down(mid, y); y += 27;
      s.box(0, y, W, 44, { fill: 'amber', label: 'gpt-4-1106-preview', sub: 'writes the news' }); y += 44;
      down(mid, y); y += 27;
      s.box(0, y, W, 44, { label: 'news_content', sub: 'one article with ten stories' }); y += 44;
      down(w / 2, y); down(right + w / 2, y); y += 27;
      s.box(0, y, w, 44, { fill: 'violet', label: 'export_audio', sub: 'reads it aloud' });
      s.box(right, y, w, 44, { fill: 'violet', label: 'get_ddg_news_urls', sub: 'one link per story' }); y += 44;
      s.arrow([[w / 2, y + 5], [w / 2, y + 92]]);
      down(right + w / 2, y); y += 27;
      s.box(right, y, w, 44, { fill: 'blue', label: 'code interpreter', sub: 'writes a document' }); y += 44;
      down(right + w / 2, y); y += 27;
      s.box(0, y, w, 36, { fill: 'green', label: 'news.mp3' });
      s.box(right, y, w, 36, { fill: 'green', label: 'news.docx' }); y += 36;
      down(w / 2, y); down(right + w / 2, y); y += 27;
      s.box(0, y, W, 50, { fill: 'violet', label: 'send_telegram_audio\nsend_telegram_document' }); y += 50;
      down(mid, y); y += 27;
      s.box(0, y, W, 36, { fill: 'green', label: 'Telegram, on the phone' }); y += 60;
      return y + s.key(0, y, key) - 4;
    }
    const w = 208, gap = 24, x = (i: number) => i * (w + gap), level = 30.5 + 2 * pitch + 7.5, mid = (i: number) => x(i) + w / 2;
    s.brace(30, 30 + 4 * pitch + 16, 276);
    s.arrow([[282, level], [304, level]]);
    s.box(310, level - 24, 140, 48, { fill: 'violet', label: 'pytesseract', sub: 'reads the text' });
    s.arrow([[456, level], [478, level]]);
    s.box(484, level - 24, 188, 48, { fill: 'amber', label: 'gpt-4-1106-preview', sub: 'writes the news' });
    s.arrow([[578, level + 30], [578, 178]]);
    s.box(0, 184, s.W, 46, { label: 'news_content', sub: 'one article with ten stories' });
    s.arrow([[mid(0), 236], [mid(0), 254]]);
    s.arrow([[mid(1), 236], [mid(1), 254]]);
    s.box(x(0), 260, w, 46, { fill: 'violet', label: 'export_audio', sub: 'reads the article aloud' });
    s.box(x(1), 260, w, 46, { fill: 'violet', label: 'get_ddg_news_urls', sub: 'finds one link per story' });
    s.arrow([[x(1) + w + 5, 283], [x(2) - 6, 283]]);
    s.box(x(2), 260, w, 46, { fill: 'blue', label: 'code interpreter', sub: 'writes the document' });
    s.arrow([[mid(0), 312], [mid(0), 330]]);
    s.arrow([[mid(2), 312], [mid(2), 330]]);
    s.box(x(0), 336, w, 50, { fill: 'green', label: 'news.mp3' });
    s.box(x(1), 336, w, 50, { fill: 'violet', label: 'send_telegram_audio\nsend_telegram_document' });
    s.box(x(2), 336, w, 50, { fill: 'green', label: 'news.docx' });
    s.arrow([[x(0) + w + 5, 361], [x(1) - 6, 361]]);
    s.arrow([[x(2) - 5, 361], [x(1) + w + 6, 361]]);
    s.arrow([[mid(1), 392], [mid(1), 410]]);
    s.box(x(1), 416, w, 36, { fill: 'green', label: 'Telegram, on the phone' });
    return 480 + s.key(0, 480, key) - 4;
  },
};

// Four of the forum's topics, as they stand in the screenshot: title, replies, views, age.
const TOPICS = [['Any tools out there…', '20', '7.6k', '2h'], ['Builder Profile…', '4', '148', '2h'], ['Builders with the…', '2', '110', '2h'], ['Generating Traffic…', '14', '613', '3h']];

export const ocr: Drawing = {
  alt: 'On the forum page each topic is a row: Any tools out there, 20 replies, 7.6k views, 2 hours. Tesseract returns the page column by column: first the menu, then all titles, then the replies, of which only 20 and 14 are found, then the views, then the ages. The numbers no longer stand beside their topic.',
  draw(s) {
    const fills: Fill[] = ['grey', 'violet', 'amber', 'blue', 'green'], widths = s.pick([74, 150, 46, 50, 42], [56, 138, 34, 42, 30]), gap = 3;
    const top = 58, row = 34, h = TOPICS.length * row, menu = ['Topics', 'More', 'API', 'chatgpt'];
    s.text(0, 8, 'The screenshot', { anchor: 'start', weight: 600, size: 13.5 });
    // Tesseract reads one column and writes its words, then the next one.
    const read = (col: number) => col * 1.2;
    let x = 0;
    widths.forEach((w, col) => {
      s.text(x + w / 2, top - 16, String(col + 1), { size: 13, weight: 600 });
      s.lit(s.box(x, top, w, h, { fill: fills[col] }), read(col), read(col) + 1.15);
      TOPICS.forEach((topic, i) => {
        const label = col ? topic[col - 1] : menu[i];
        s.text(col === 1 ? x + 8 : x + w / 2, top + (i + 0.5) * row, label, { size: 12.5, weight: i === 0 && col ? 600 : 400, anchor: col === 1 ? 'start' : 'middle' });
      });
      x += w + gap;
    });
    const left = s.pick(432, 0), high = s.pick(8, top + h + 40), start = high + 20, w = s.W - left, space = 6;
    s.text(left, high, 'The text we get', { anchor: 'start', weight: 600, size: 13.5 });
    const said: string[] = ['Topics, More, RESOURCES…', 'Any tools… Builder Profile…', '20, 14', '27, 7.6k, 148, 10, 613…', '2h, 2h, 2h, 2h, 3h, 3h…'];
    const tall = s.narrow ? 28 : (top + h - start - 4 * space) / 5;
    said.forEach((text, i) => {
      const y = start + i * (tall + space);
      s.text(left + 5, y + tall / 2, String(i + 1), { size: 13, weight: 600 });
      s.only(-1, read(i) + 1, () => s.box(left + 20, y, w - 20, tall, { fill: 'none', dash: true, faint: true }));
      s.wipe(read(i) + 0.3, 0.7, { x: left + 20, y, w: w - 20, h: tall }, () => {
        s.box(left + 20, y, w - 20, tall, { fill: fills[i] });
        s.text(left + 30, y + tall / 2, text, { size: 13, anchor: 'start' });
      });
    });
    if (s.narrow) s.arrow([[s.W / 2, top + h + 6], [s.W / 2, top + h + 24]]);
    else s.arrow([[392, top + h / 2], [418, top + h / 2]]);
    return s.pick(top + h, start + 5 * tall + 4 * space) + 2;
  },
};

// Where each story of the article starts, in characters, and where the article ends.
const STARTS = [568, 1099, 1557, 1894, 2282, 2658, 3013, 3314, 3614, 3895, 4214], END = 4766, LIMIT = 4096;
const STORIES = ['Whisper', 'GPT Store', 'hardware', 'copyright', 'OpenAI’s team', 'usage caps', 'RAG', 'store selection', 'GPT Auth', 'ChatGPT or API'];

export const audio: Drawing = {
  alt: 'The article to scale, 4,766 characters long: an opening, ten stories and a conclusion. The audio holds the first 4,096 characters. It ends inside story 10 and leaves out the conclusion.',
  draw(s) {
    const parts = ['opening', ...STORIES, 'conclusion'].map((name, i) => ({ name, from: i ? STARTS[i - 1] : 0, to: STARTS[i] ?? END }));
    if (s.narrow) {
      // On a phone the article stands upright, with the name of each story beside it.
      const unit = 340 / END, x = 0, w = 44, at = (n: number) => 1 + n * unit;
      parts.forEach(({ name, from, to }, i) => {
        if (from < LIMIT && to > LIMIT) {
          s.cells(x, at(from), 1, 1, [w, (LIMIT - from) * unit], 'green');
          s.cells(x, at(LIMIT), 1, 1, [w, (to - LIMIT) * unit], 'coral');
        } else s.box(x, at(from), w, (to - from) * unit, { fill: to <= LIMIT ? 'green' : 'coral' });
        const middle = at((from + to) / 2);
        if (i > 0 && i < 11) s.text(x + w / 2, i < 10 ? middle : at((from + LIMIT) / 2) + 1, String(i), { size: 12.5 });
        s.text(x + w + 10, middle, name, { size: 13, anchor: 'start' });
      });
      s.brace(at(0), at(LIMIT) - 3, 192, 'in the audio:\n4,096\ncharacters');
      s.brace(at(LIMIT) + 3, at(END), 192, 'left out:\n670');
      return at(END) + 2;
    }
    const unit = s.W / END, h = 44, y = 40, at = (n: number) => n * unit;
    parts.forEach(({ name, from, to }, i) => {
      const label = i > 0 && i < 11 ? String(i) : i ? name : 'opening';
      if (from < LIMIT && to > LIMIT) {
        s.cells(at(from), y, 1, 1, [at(LIMIT - from), h], 'green');
        s.cells(at(LIMIT), y, 1, 1, [at(to - LIMIT), h], 'coral');
        s.text(at((from + LIMIT) / 2), y + h / 2, label, { size: 13 });
      } else s.box(at(from), y, at(to - from), h, { fill: to <= LIMIT ? 'green' : 'coral', label, size: 13, weight: 400 });
    });
    s.bracket(0, at(LIMIT) - 3, y - 10, 'in the audio: the first 4,096 characters');
    s.bracket(at(LIMIT) + 3, s.W, y + h + 10, 'left out: 670', { below: true });
    return y + h + 34;
  },
};

export const thread: Drawing = {
  alt: 'One thread with three requests and three replies. Request one, a link for each story, goes to the News Curator, which calls get_ddg_news_urls ten times. Request two, a Word document, goes to the document assistant, which uses the code interpreter and returns news.docx. Request three, send both files, goes back to the News Curator, which calls send_telegram_audio and send_telegram_document.',
  draw(s) {
    const turns: { ask: string; who: string; reply: string; tools: [string, Fill][] }[] = [
      { ask: 'Find a link for each story', who: 'News Curator', reply: 'Ten links', tools: [['10 × get_ddg_news_urls', 'violet']] },
      { ask: 'Create a Word document', who: 'Document assistant', reply: 'news.docx', tools: [['code interpreter', 'blue']] },
      { ask: 'Send both files to Telegram', who: 'News Curator', reply: 'Both are sent', tools: [['send_telegram_audio', 'violet'], ['send_telegram_document', 'violet']] },
    ];
    const key: [Fill, string][] = [['violet', 'our functions, run on our computer'], ['blue', 'run in a sandbox at OpenAI']];
    // In each turn a message joins the thread, an assistant reads the whole thread, uses its tools and adds its reply.
    const turn = 2.9, thread: ReturnType<typeof s.box>[] = [];
    const say = (at: number, draw: () => ReturnType<typeof s.box>) => { if (at) s.at(at, () => thread.push(draw()), { faint: true }); else thread.push(draw()); };
    let y = 28;
    s.text(0, 8, 'One thread', { anchor: 'start', weight: 600, size: 13.5 });
    if (s.narrow) {
      const mid = s.W / 2, link = (from: number) => s.arrow([[mid, from + 5], [mid, from + 21]]);
      turns.forEach(({ ask, who, reply, tools }, i) => {
        const at = i * turn;
        say(at, () => s.box(0, y, s.W, 32, { label: `${i + 1}. ${ask}` })); y += 32;
        for (const part of thread) s.lit(part, at + 0.25, at + 0.85);
        link(y); s.move([[mid, y + 5], [mid, y + 27]], { at: at + 0.8, seconds: 0.5 }); y += 27;
        s.lit(s.box(0, y, s.W, 34, { fill: 'amber', label: who }), at + 1.2, at + 2.1); y += 40;
        tools.forEach(([name, fill]) => { s.lit(s.box(0, y, s.W, 28, { fill, label: name, size: 13, weight: 400 }), at + 1.5, at + 2.05); y += 34; });
        y -= 6; link(y); s.move([[mid, y + 5], [mid, y + 27]], { at: at + 2.05, seconds: 0.45 }); y += 27;
        say(at + 2.4, () => s.box(0, y, s.W, 32, { fill: 'green', label: reply })); y += 32 + 26;
      });
      return y + s.key(0, y, key) - 4;
    }
    const a = 212, b = 268, c = 156, d = 472, h = 34, gap = 10, group = 2 * h + gap;
    s.text(b, 8, 'Who answers', { anchor: 'start', weight: 600, size: 13.5 });
    s.text(d, 8, 'What it uses', { anchor: 'start', weight: 600, size: 13.5 });
    turns.forEach(({ ask, who, reply, tools }, i) => {
      const at = i * turn;
      say(at, () => s.box(0, y, a, h, { label: `${i + 1}. ${ask}` }));
      for (const part of thread) s.lit(part, at + 0.25, at + 0.85);
      say(at + 2.4, () => s.box(0, y + h + gap, a, h, { fill: 'green', label: reply }));
      s.lit(s.box(b, y, c, group, { fill: 'amber', label: who }), at + 1.2, at + 2.1);
      s.move([[a, y + h / 2], [b, y + h / 2]], { at: at + 0.8, seconds: 0.5 });
      s.move([[b + c + 6, y + group / 2], [d - 6, y + group / 2], [b + c + 6, y + group / 2]], { at: at + 1.35, seconds: 0.7 });
      s.move([[b, y + h + gap + h / 2], [a, y + h + gap + h / 2]], { at: at + 2.05, seconds: 0.45 });
      s.arrow([[a + 6, y + h / 2], [b - 6, y + h / 2]]);
      s.arrow([[b - 6, y + h + gap + h / 2], [a + 6, y + h + gap + h / 2]]);
      s.arrow([[b + c + 6, y + group / 2], [d - 6, y + group / 2]], { head: 'both' });
      const each = tools.length > 1 ? h : group;
      tools.forEach(([name, fill], n) => s.lit(s.box(d, y + n * (h + gap), s.W - d, each, { fill, label: name, size: 13.5 }), at + 1.5, at + 2.05));
      y += group + 22;
    });
    return y + 6 + s.key(0, y + 6, key) - 4;
  },
};
