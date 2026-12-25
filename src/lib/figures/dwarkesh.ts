import type { Drawing, Fill } from './kit.ts';
import { bill, windowOf } from './diary.ts';

// The drawings of the post on Dwarkesh Patel's podcast.
// Violet is the transcript, amber is Claude, green is what comes back: the summaries and the books in them.

export const shared: Drawing = {
  alt: 'Five books that are in the summaries of more than one guest. The Power Broker: Kenneth T. Jackson, Edward Glaeser and Byrne Hobart. Where Is My Flying Car?: Brian Potter and Byrne Hobart. How Asia Works: Sarah Paine and Byrne Hobart. The Decadent Society: Caleb Watney and Charles Murray. The Myth of the Rational Voter: Garett Jones and Michael Huemer. Its author, Bryan Caplan, is a guest too.',
  draw(s) {
    const books: [title: string, author: string, left: string[], right: string][] = [
      ['The Power Broker', 'Robert Caro', ['Kenneth T. Jackson', 'Edward Glaeser'], 'Byrne Hobart'],
      ['Where Is My Flying Car?', 'J. Storrs Hall', ['Brian Potter'], 'Byrne Hobart'],
      ['How Asia Works', 'Joe Studwell', ['Sarah Paine'], 'Byrne Hobart'],
      ['The Decadent Society', 'Ross Douthat', ['Caleb Watney'], 'Charles Murray'],
      ['The Myth of the\nRational Voter', 'Bryan Caplan, a guest too', ['Garett Jones'], 'Michael Huemer'],
    ];
    if (s.narrow) {
      let y = 2;
      for (const [title, author, left, right] of books) {
        const h = title.includes('\n') ? 68 : 52, w = 178, names = [...left, right], mid = y + h / 2;
        s.box(0, y, w, h, { fill: 'green', label: title, sub: author, size: 13.5 });
        names.forEach((name, i) => {
          const at = mid + (i - (names.length - 1) / 2) * 20;
          s.line([[w + 5, mid], [w + 14, at], [w + 19, at]]);
          s.text(w + 23, at, name, { anchor: 'start', size: 12 });
        });
        y += h + 14;
      }
      return y - 12;
    }
    const w = 206, side = 146, gap = 14, x = (s.W - w) / 2, tall = 66, high = books.map(([title,, left]) => (left.length > 1 || title.includes('\n') ? tall : 50));
    const top = high.map((_, i) => 26 + high.slice(0, i).reduce((sum, h) => sum + h + gap, 0));
    s.text(side / 2, 8, 'episode with', { weight: 600 });
    s.text(s.W / 2, 8, 'the book', { weight: 600 });
    s.text(s.W - side / 2, 8, 'episode with', { weight: 600 });
    books.forEach(([title, author, left, right], i) => {
      const mid = top[i] + high[i] / 2;
      s.box(x, top[i], w, high[i], { fill: 'green', label: title, sub: author });
      left.forEach((name, j) => {
        const at = mid + (j - (left.length - 1) / 2) * 35;
        s.box(0, at - 15.5, side, 31, { label: name });
        s.line([[side + 6, at], [x - 6, at]]);
      });
      if (i > 2) s.box(s.W - side, mid - 15.5, side, 31, { label: right });
      s.line([[x + w + 6, mid], [s.W - side - 6, mid]]);
    });
    s.box(s.W - side, top[0], side, top[2] + high[2] - top[0], { label: 'Byrne Hobart', sub: 'in two episodes' });
    return top[4] + high[4] + 2;
  },
};

/** 63 squares, one per episode, with the one we follow filled in. */
const COLS = 9, ROWS = 7, FOLLOW = { playlist: 54, folder: 49 };

export const stages: Drawing = {
  alt: 'The YouTube playlist has 63 videos. get_transcript() turns them into 63 text files in the folder podcast. Claude 3 Opus reads one file at a time and returns 63 summaries. One episode, with Scott Young, is marked in all three.',
  draw(s) {
    const cell = s.pick(9, 10), gap = 2, w = COLS * cell + (COLS - 1) * gap, h = ROWS * cell + (ROWS - 1) * gap;
    const grid = (x: number, y: number, fill: Fill, at: number, name: string, sub: string) => {
      s.cells(x, y, COLS, ROWS, cell, (col, row) => (row * COLS + col === at ? 'deep' : fill), gap);
      return { x, y, w, h, name, sub };
    };
    const parts: [Fill, number, string, string][] = [['white', FOLLOW.playlist, 'the playlist', '63 videos'], ['violet', FOLLOW.folder, 'podcast/', '63 text files'], ['green', FOLLOW.folder, 'results', '63 summaries']];
    const steps: [Fill, string, string][] = [['white', 'get_transcript()', 'one call per video'], ['amber', 'Claude 3 Opus', 'one call per file']];
    if (s.narrow) {
      let y = 2;
      parts.forEach(([fill, at, name, sub], i) => {
        grid(24, y, fill, at, name, sub);
        s.text(24 + w + 22, y + h / 2 - 10, name, { anchor: 'start', weight: 600 });
        s.text(24 + w + 22, y + h / 2 + 10, sub, { anchor: 'start', size: 13, tone: 'soft' });
        y += h;
        if (i < 2) {
          const [colour, label, note] = steps[i], mid = 24 + w / 2;
          s.arrow([[mid, y + 5], [mid, y + 22]]);
          s.box(mid - 74, y + 28, 148, 46, { fill: colour, label, sub: note });
          s.arrow([[mid, y + 79], [mid, y + 96]]);
          y += 102;
        }
      });
      return y + 2;
    }
    const wide = 128, free = (s.W - 3 * w - 2 * wide) / 4, mid = 2 + h / 2;
    let x = 0;
    parts.forEach(([fill, at, name, sub], i) => {
      grid(x, 2, fill, at, name, sub);
      s.text(x + w / 2, h + 22, name, { weight: 600 });
      s.text(x + w / 2, h + 42, sub, { size: 13, tone: 'soft' });
      x += w;
      if (i < 2) {
        const [colour, label, note] = steps[i];
        s.arrow([[x + 6, mid], [x + free - 6, mid]]);
        s.box(x + free, mid - 25, wide, 50, { fill: colour, label, sub: note });
        s.arrow([[x + free + wide + 6, mid], [x + 2 * free + wide - 6, mid]]);
        x += 2 * free + wide;
      }
    });
    return h + 52;
  },
};

export const steps: Drawing = {
  alt: 'One call to Claude, for the episode with Scott Young. The transcript goes in with five steps. A short bio: author of Ultralearning, finished the MIT challenge. Books suggested: The Invention of Science, How to Become a Straight-A Student, Ultralearning. Unique interesting ideas: the failed simulation effect, and what speedrunners learn from video proof. Career advice: take on ambitious projects while young. How they learn: more on understanding than on memorization.',
  draw(s) {
    const rows: [step: string, ask: string, reply: string][] = [
      ['1', 'a short bio', 'author of Ultralearning,\nfinished the MIT challenge'],
      ['2', 'books suggested', 'The Invention of Science,\nHow to Become a Straight-A Student, …'],
      ['3', 'unique, interesting ideas', 'the “failed simulation effect”,\nhow speedrunners learn from video, …'],
      ['4', 'start and career advice', 'take on ambitious projects\nwhile you are young'],
      ['5', 'how they learn', 'more on understanding\nthan on memorization'],
    ];
    if (s.narrow) {
      const h = 46;
      s.box(0, 2, s.W, h, { fill: 'violet', label: 'the transcript', sub: '20,748 words' });
      s.text(s.W / 2, 2 + h + 18, '+ five steps', { weight: 600 });
      s.arrow([[s.W / 2, h + 34], [s.W / 2, h + 50]]);
      s.box(0, h + 56, s.W, 34, { fill: 'amber', label: 'Claude 3 Opus' });
      s.arrow([[s.W / 2, h + 95], [s.W / 2, h + 111]]);
      let y = h + 128;
      for (const [step, ask, reply] of rows) {
        s.text(0, y, `${step}. ${ask}`, { anchor: 'start', weight: 600, size: 13.5 });
        s.box(0, y + 13, s.W, 44, { fill: 'green' });
        s.text(10, y + 26.5, reply, { anchor: 'start', size: 13 });
        y += 76;
      }
      return y - 16;
    }
    const left = 210, model = 86, x2 = left + 32, x3 = x2 + model + 32, h = 46, gap = 8, top = 26 + 46 + gap;
    s.text(0, 8, 'What Claude gets', { anchor: 'start', weight: 600 });
    s.text(x3, top - 17, 'What it wrote for Scott Young', { anchor: 'start', weight: 600 });
    s.box(0, 26, left, h, { fill: 'violet', label: 'the transcript', sub: '20,748 words' });
    const bottom = top + 5 * h + 4 * gap;
    s.box(x2, 26, model, bottom - 26, { fill: 'amber', label: 'Claude 3\nOpus' });
    s.arrow([[left + 6, 26 + h / 2], [x2 - 6, 26 + h / 2]]);
    rows.forEach(([step, ask, reply], i) => {
      const y = top + i * (h + gap), mid = y + h / 2;
      s.box(0, y, left, h, { label: `${step}. ${ask}`, align: 'start', weight: 400 });
      s.arrow([[left + 6, mid], [x2 - 6, mid]]);
      s.arrow([[x2 + model + 6, mid], [x3 - 6, mid]]);
      s.box(x3, y, s.W - x3, h, { fill: 'green' });
      s.text(x3 + 12, mid - 8.5, reply, { anchor: 'start', size: 13 });
    });
    return bottom + 2;
  },
};

export const window63 = windowOf([['Matjaž Leonardis, the shortest', 8299], ['An average transcript', 23449], ['Paul Christiano, the longest', 59338]], [63, 1477272]);
export const bill63 = bill(1477272, 20933);

export const wait: Drawing = {
  alt: 'Two pairs of episodes. David Deutsch and Paul Christiano both got summaries of 248 tokens; with 16,416 tokens to read Claude took 21.3 seconds, and with 59,338 it took 42.2 seconds. Brian Potter and Sarah Paine both had transcripts of about 34,300 tokens; a summary of 261 tokens took 35.0 seconds and one of 519 took 46.3 seconds.',
  draw(s) {
    const pairs: [title: string, rows: [name: string, note: string, seconds: number][]][] = [
      ['The same length of summary, 248 tokens', [['David Deutsch', '16,416 tokens to read', 21.3], ['Paul Christiano', '59,338 tokens to read', 42.2]]],
      ['The same length of transcript, 34,300 tokens', [['Brian Potter', '261 tokens to write', 35.0], ['Sarah Paine', '519 tokens to write', 46.3]]],
    ];
    const x = s.pick(172, 0), most = s.pick(420, 230), h = s.pick(30, 22);
    let y = 8;
    pairs.forEach(([title, rows], i) => {
      s.text(0, y, title, { anchor: 'start', weight: 600 });
      y += s.pick(20, 22);
      for (const [name, note, seconds] of rows) {
        const w = most * seconds / 46.3;
        if (s.narrow) { s.text(0, y, `${name}: ${note}`, { anchor: 'start', size: 13 }); y += 13; }
        else {
          s.text(0, y + h / 2 - 8, name, { anchor: 'start', size: 13.5 });
          s.text(0, y + h / 2 + 9, note, { anchor: 'start', size: 12.5, tone: 'soft' });
        }
        s.box(x, y, w, h, { fill: 'amber' });
        s.text(x + w + 9, y + h / 2, `${seconds.toFixed(1)} s`, { anchor: 'start' });
        y += h + s.pick(14, 20);
      }
      if (!i) y += s.pick(18, 14);
    });
    return y - s.pick(10, 16);
  },
};
