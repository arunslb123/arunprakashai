// Cover drawings for posts about language models.
import { INK, WHITE, YELLOW, bar, between, box, dot, n, path, poly, range, text, whole, type Motif, type Point } from './pen';

const curve: Motif = ({ line, tint, rand }) => {
  const count = 15, top = whole(rand, 5, 9), w = 50, gap = 14, x0 = 600 - (count * (w + gap) - gap) / 2;
  const art = range(count).map(i => {
    const h = i === top ? 370 : 340 * Math.exp(-(((i - top) / 3.6) ** 2)) * between(rand, 0.55, 0.85) + 18;
    return box(x0 + i * (w + gap), 455 - h, w, h, i === top ? YELLOW : Math.abs(i - top) < 4 ? tint : WHITE);
  }).join('');
  return { art: art + poly([[x0 - 30, 455], [1200 - x0 + 30, 455]], line), lead: [[x0 + top * (w + gap) + w / 2, 400]], edge: 455 };
};

/** Two models think out loud, and their notes help a third one answer. */
const relay: Motif = ({ line, tint, rand }) => {
  const thought = (cx: number, cy: number) => {
    let turn = `M${cx} ${cy}`;
    for (let i = 1; i <= 34; i++) { const a = i * 0.55, r = 3 + i * 1.9; turn += `L${n(cx + Math.cos(a) * r)} ${n(cy + Math.sin(a) * r)}`; }
    return box(cx - 125, cy - 90, 250, 180, WHITE) + path(turn, INK, 5);
  };
  const art =
    poly([[365, 155], [430, 155], [430, 235], [500, 235]], line) + poly([[365, 365], [430, 365], [430, 290], [500, 290]], line) + poly([[700, 262], [815, 262]], line) +
    thought(240, 155) + thought(240, 365) +
    box(815, 120, 270, 285, tint) + text(855, 170, 190, 7, INK, rand, 30) +
    box(500, 175, 200, 175, YELLOW) + text(530, 215, 140, 4, INK, rand, 26);
  return { art, lead: [[600, 328]], edge: 350 };
};

const candles: Motif = ({ line, tint, rand }) => {
  const count = 17, w = 34, gap = 24, x0 = 600 - (count * (w + gap) - gap) / 2;
  const wide = 4, from = count - wide;
  let level = 340, bars = '';
  for (const i of range(count)) {
    const move = between(rand, -48, 40), a = level, b = Math.max(140, Math.min(390, level + move));
    const top = Math.min(a, b), h = Math.max(18, Math.abs(a - b)), x = x0 + i * (w + gap);
    bars += poly([[x + w / 2, top - between(rand, 12, 38)], [x + w / 2, top + h + between(rand, 10, 34)]], i >= from && i < from + wide ? INK : line) + box(x, top, w, h, b < a ? tint : WHITE);
    level = b;
  }
  const fx = x0 + from * (w + gap) - gap / 2, fw = wide * (w + gap);
  return { art: box(fx, 62, fw, 395, YELLOW) + bars, lead: [[fx + fw / 2, 435]], edge: 457 };
};

const wave: Motif = ({ tint, line, rand }) => {
  const count = 45, w = 12, gap = 10, x0 = 600 - (count * (w + gap) - gap) / 2, from = whole(rand, 12, 28), wide = 5;
  const a = between(rand, 0.25, 0.45), b = between(rand, 0.7, 1.1);
  const bars = range(count).map(i => {
    const h = 24 + 330 * Math.abs(Math.sin(i * a) * Math.cos(i * b)) * between(rand, 0.6, 1), hot = i >= from && i < from + wide;
    return bar(x0 + i * (w + gap), 260 - h / 2, w, h, hot ? INK : i % 7 === 0 ? tint : line);
  }).join('');
  const fx = x0 + from * (w + gap) - gap, fw = wide * (w + gap) + gap;
  return { art: box(fx, 66, fw, 388, YELLOW) + bars, lead: [[fx + fw / 2, 430]], edge: 454 };
};

/** A wall of days, and the one small square that is enough today. */
const wall: Motif = ({ tint, rand }) => {
  const rows = 12, cols = 31, step = 33, size = 25, x0 = 600 - (cols * step - (step - size)) / 2, hot = whole(rand, 11, 19);
  const art = range(rows * cols).map(i => {
    const c = i % cols, r = Math.floor(i / cols), on = r === rows - 1 && c === hot;
    return on ? '' : box(x0 + c * step, 64 + r * step, size, size, rand() < 0.25 ? tint : WHITE, INK, 3);
  }).join('');
  const x = x0 + hot * step - 7, y = 64 + (rows - 1) * step - 7;
  return { art: art + box(x, y, size + 14, size + 14, YELLOW), lead: [[x + size / 2 + 7, y + size / 2 + 7]], edge: y + size + 14 };
};

/** One small tile per item, so the drawing shows the real count. */
const episodes: Motif = ({ tint, rand, count = 84 }) => {
  const rows = 7, cols = Math.ceil(count / rows), step = 56, size = 42, x0 = 600 - (cols * step - (step - size)) / 2, hot = Math.min(whole(rand, Math.floor(cols * 0.25), Math.floor(cols * 0.75)), Math.floor(count / rows) - 1);
  const art = range(count).map(i => {
    const c = Math.floor(i / rows), r = i % rows, x = x0 + c * step, y = 68 + r * step, on = c === hot && r === rows - 1;
    const marks = range(3).map(k => { const h = between(rand, 8, 28); return bar(x + 9 + k * 9, y + 21 - h / 2, 5, h, INK); }).join('');
    return box(x, y, size, size, on ? YELLOW : rand() < 0.2 ? tint : WHITE, INK, 3) + marks;
  }).join('');
  return { art, lead: [[x0 + hot * step + size / 2, 68 + 6 * step + size]] };
};

const transcript: Motif = ({ line, tint, rand }) => {
  const hotCol = whole(rand, 0, 2), hotRow = whole(rand, 6, 11);
  let art = '', lead: Point[] = [];
  for (const c of range(3)) {
    const x = 125 + c * 335;
    for (const r of range(15)) {
      const y = 72 + r * 27, w = r % 5 === 4 ? between(rand, 90, 170) : between(rand, 215, 280), hot = c === hotCol && (r === hotRow || r === hotRow + 1);
      if (hot) art += bar(x - 10, y - 9, w + 20, 28, YELLOW);
      art += bar(x, y, w, 9, hot ? INK : r % 5 === 0 ? tint : line);
      if (hot && r === hotRow + 1) lead = [[x + 6, y + 5], [x - 32, y + 5]];
    }
  }
  return { art, lead };
};

const house: Motif = ({ line, tint, rand }) => {
  const corner = (x: number, y: number, dx: number, dy: number) => poly([[x + 46 * dx, y], [x, y], [x, y + 46 * dy]], line, 7);
  const windows = [[232, 285], [402, 285]].map(([x, y]) => box(x, y, 66, 66, tint) + poly([[x + 33, y], [x + 33, y + 66]], INK) + poly([[x, y + 33], [x + 66, y + 33]], INK)).join('');
  const art =
    corner(130, 72, 1, 1) + corner(570, 72, -1, 1) + corner(130, 452, 1, -1) + corner(570, 452, -1, -1) +
    box(200, 245, 300, 170, WHITE) + path('M170 250L350 115L530 250Z', INK, 4, tint) + windows + box(320, 325, 60, 90, INK) +
    poly([[600, 262], [730, 262]], line) + path('M708 240L732 262L708 284', line) +
    box(765, 72, 300, 382, WHITE) + text(800, 110, 230, 9, INK, rand, 27) + box(765, 370, 300, 84, YELLOW) + bar(800, 392, 150, 12, INK) + bar(800, 418, 100, 12, INK);
  return { art, lead: [[990, 425]], edge: 454 };
};

/** One message built from text, a picture, then text. */
const parts: Motif = ({ tint, rand }) => {
  const art =
    path('M150 66H1050V400H330L250 456V400H150Z', INK, 4, WHITE) +
    text(195, 120, 220, 9, INK, rand, 28) + text(800, 120, 210, 9, tint, rand, 28) +
    box(460, 104, 290, 256, YELLOW) + path('M460 330L560 215L635 295L680 250L750 320V360H460Z', INK, 4, YELLOW) + dot(675, 165, 24, WHITE);
  return { art, lead: [[605, 340]], edge: 400 };
};

const slots: Motif = ({ line, tint, rand }) => {
  const count = 5, hot = whole(rand, 1, 3), step = 190, x0 = 600 - (count * step) / 2;
  const art = box(x0 - 10, 72, count * step + 20, 96, WHITE) + range(count).map(i => {
    const x = x0 + i * step + 30, on = i === hot, y = on ? 168 : between(rand, 235, 275), h = on ? 262 : 185;
    return (on ? '' : poly([[x + 65, 168], [x + 65, y]], line, 3).replace('/>', ' stroke-dasharray="2 12"/>')) +
      box(x, y, 130, h, on ? YELLOW : i % 2 ? tint : WHITE) + text(x + 24, y + 70, 82, 4, INK, rand, 26) + box(x + 30, 128, 70, 40, on ? YELLOW : INK);
  }).join('');
  return { art, lead: [[x0 + hot * step + 95, 405]], edge: 430 };
};

const braces: Motif = ({ line, tint, rand }) => {
  const loose = range(17).map(i => {
    const x = 105 + (i % 5) * 78 + between(rand, -14, 14), y = 95 + Math.floor(i / 5) * 98 + between(rand, -20, 20), s = between(rand, 24, 40);
    return `<g transform="rotate(${n(between(rand, -40, 40))} ${n(x)} ${n(y)})">${i % 3 ? box(x - s / 2, y - s / 2, s * between(rand, 1, 1.7), s, i % 2 ? tint : WHITE) : dot(x, y, s / 2, WHITE)}</g>`;
  }).join('');
  const rows = range(5).map(i => box(735, 92 + i * 72, 110, 48, i === 4 ? YELLOW : tint) + box(865, 92 + i * 72, 170, 48, i === 4 ? YELLOW : WHITE)).join('');
  const art = loose + poly([[520, 262], [610, 262]], line) + path('M590 240L614 262L590 284', line) +
    path('M705 70C655 70 690 262 640 262C690 262 655 452 705 452', line, 9) + path('M1065 70C1115 70 1080 262 1130 262C1080 262 1115 452 1065 452', line, 9) + rows;
  return { art, lead: [[950, 408]], edge: 428 };
};

const stream: Motif = ({ tint, line, rand }) => {
  let art = '', last = 0;
  for (const r of range(6)) {
    let x = 120;
    const end = r === 5 ? between(rand, 480, 700) : between(rand, 960, 1060), y = 72 + r * 66;
    while (x < end) { const w = between(rand, 40, 150); art += box(x, y, w, 40, rand() < 0.22 ? tint : WHITE, INK, 3); x += w + 14; }
    last = x;
  }
  return { art: art + box(last, 402, 120, 40, YELLOW, INK, 3) + bar(last + 136, 396, 8, 52, line), lead: [[last + 60, 422]], edge: 442 };
};

/** A chat that grows. The yellow panel is the history that goes along with every new message. */
const bubbles: Motif = ({ tint, line }) => {
  let art = '';
  range(4).forEach(c => {
    const items = c * 2 + 1, x = 100 + c * 245;
    if (c === 3) art += box(x - 16, 58, 262, 338, YELLOW);
    for (const i of range(items)) art += box(x + (i % 2 ? 0 : 36), 412 - (items - 1 - i) * 55 - (i < items - 1 ? 14 : 0), 170, 42, i % 2 ? tint : WHITE, INK, 3);
    if (c < 3) art += poly([[x + 219, 433], [x + 233, 433]], line, 6);
  });
  return { art, lead: [[1061, 372]], edge: 396 };
};

const crew: Motif = ({ line, tint, rand }) => {
  const hot = whole(rand, 0, 4), xs = range(5).map(i => 220 + i * 190);
  const person = (x: number, y: number, s: number, fill: string) => path(`M${n(x - 52 * s)} ${n(y + 92 * s)}C${n(x - 52 * s)} ${n(y + 22 * s)} ${n(x + 52 * s)} ${n(y + 22 * s)} ${n(x + 52 * s)} ${n(y + 92 * s)}Z`, INK, 4, fill) + dot(x, y, 32 * s, fill);
  const art =
    xs.map(x => poly([[600, 235], [600, 268], [x, 268], [x, 318]], line)).join('') +
    box(690, 66, 260, 140, WHITE) + text(720, 98, 200, 4, INK, rand, 26) + person(600, 104, 1.35, tint) +
    xs.map((x, i) => person(x, 358, 0.95, i === hot ? YELLOW : WHITE)).join('');
  return { art, lead: [[xs[hot], 420]], edge: 445 };
};

const split: Motif = ({ line, tint, rand }) => {
  const art =
    poly([[230, 262], [330, 150], [1080, 150]], line) + poly([[230, 262], [330, 382], [1080, 382]], line) + dot(200, 262, 48, WHITE) +
    range(4).map(i => range(i + 1).map(k => box(370 + i * 178 + k * 24, 104 + k * 9, 70, 80, k === i ? tint : WHITE)).join('')).join('') +
    range(4).map(i => (i === 1 ? '' : box(380 + i * 178, 352, 62, 60, WHITE))).join('') + box(518, 312, 170, 140, YELLOW) + text(544, 340, 118, 3, INK, rand, 25);
  return { art, lead: [[603, 432]], edge: 452 };
};

const hub: Motif = ({ line, tint, rand }) => {
  const ys = [92, 180, 268, 356, 444];
  const art =
    ys.map(y => path(`M330 ${y - 6}C560 ${y - 6} 560 262 790 262`, line, 4)).join('') +
    ys.map((y, i) => box(140 + (i % 2) * 40, y - 38, 190 - (i % 2) * 40, 64, i % 2 ? tint : WHITE) + bar(162 + (i % 2) * 40, y - 20, 26, 28, INK) + text(202 + (i % 2) * 40, y - 18, 100 - (i % 2) * 20, 2, INK, rand, 18)).join('') +
    box(790, 85, 270, 360, YELLOW) + dot(925, 165, 38, WHITE) + range(8).map(i => { const a = (i * Math.PI) / 4; return poly([[925 + Math.cos(a) * 50, 165 + Math.sin(a) * 50], [925 + Math.cos(a) * 64, 165 + Math.sin(a) * 64]], INK, 5); }).join('') + text(830, 265, 190, 5, INK, rand, 28);
  return { art, lead: [[925, 422]], edge: 445 };
};

const route: Motif = ({ line, tint, rand }) => {
  const streets = range(6).map(i => poly([[120 + i * 190 + between(rand, -20, 20), 62], [90 + i * 200 + between(rand, -20, 20), 455]], line, 3)).join('') + range(4).map(i => poly([[90, 110 + i * 95 + between(rand, -14, 14)], [1110, 95 + i * 100 + between(rand, -14, 14)]], line, 3)).join('');
  const stops: Point[] = [[215, 330], [400, 170], [600, 285], [800, 150], [960, 335]];
  const pin = (x: number, y: number, fill: string, s = 1) => path(`M${x} ${y}C${n(x - 62 * s)} ${n(y - 66 * s)} ${n(x - 40 * s)} ${n(y - 122 * s)} ${x} ${n(y - 122 * s)}C${n(x + 40 * s)} ${n(y - 122 * s)} ${n(x + 62 * s)} ${n(y - 66 * s)} ${x} ${y}Z`, INK, 4, fill) + dot(x, y - 78 * s, 15 * s, WHITE);
  const art = `<g opacity=".45">${streets}</g>` + path('M' + stops.map(p => p.join(' ')).join('L'), line, 8, 'none', 'stroke-dasharray="1 18"') + stops.map(([x, y], i) => pin(x, y, i === 4 ? YELLOW : i % 2 ? tint : WHITE, i === 4 ? 1.5 : 1)).join('');
  return { art, lead: [[960, 302]], edge: 333 };
};

const cycle: Motif = ({ line, tint, rand }) => {
  const at = (deg: number): Point => [600 + 330 * Math.cos((deg * Math.PI) / 180), 235 + 145 * Math.sin((deg * Math.PI) / 180)];
  const [a, b, c] = [at(-155), at(-25), at(90)];
  const arrow = (deg: number, turn: number) => { const [x, y] = at(deg); return `<path d="M-16 -14L10 0L-16 14" transform="translate(${n(x)} ${n(y)}) rotate(${turn})" fill="none" stroke="${line}" stroke-width="6" stroke-linejoin="round" stroke-linecap="round"/>`; };
  const card = ([x, y]: Point, fill: string, rows: number) => box(x - 115, y - 62, 230, 124, fill) + text(x - 82, y - 30, 160, rows, INK, rand, 26);
  const art = `<ellipse cx="600" cy="235" rx="330" ry="145" fill="none" stroke="${line}" stroke-width="5"/>` + arrow(-90, 0) + arrow(35, 142) + arrow(146, 212) + card(a, WHITE, 3) + card(b, tint, 3) + card(c, YELLOW, 2);
  return { art, lead: [[c[0], c[1] + 40]], edge: c[1] + 62 };
};

const lanes: Motif = ({ line, tint, rand }) => {
  const ys = [110, 200, 290, 380];
  const art = box(560, 62, 210, 395, YELLOW) +
    ys.map(y => path(`M230 262C360 262 330 ${y} 460 ${y}H1080`, line, 4)).join('') + ys.map(y => poly([[560, y], [770, y]], INK)).join('') + dot(210, 262, 50, WHITE) +
    ys.map((y, i) => box(600, y - 26, 130, 52, WHITE) + text(620, y - 12, 90, 2, INK, rand, 18) + dot(between(rand, 850, 1050), y, 17, i % 2 ? tint : WHITE)).join('');
  return { art, lead: [[665, 434]], edge: 457 };
};

const gather: Motif = ({ line, tint, rand }) => {
  const pages: Point[] = [[150, 70], [290, 175], [130, 300], [310, 345], [1010, 70], [860, 175], [1030, 300], [850, 345], [395, 62], [727, 62]];
  const art =
    pages.map(([x, y]) => poly([[x + 38, y + 48], [600, 265]], line, 3)).join('') +
    pages.map(([x, y], i) => box(x, y, 78, 98, i % 3 === 1 ? tint : WHITE, INK, 3) + text(x + 14, y + 22, 50, 4, INK, rand, 16)).join('') +
    box(500, 130, 200, 322, YELLOW) + text(530, 172, 140, 9, INK, rand, 28);
  return { art, lead: [[600, 430]], edge: 452 };
};

/** One fact is taught (yellow) and every other answer moves a little, up or down. */
const nudge: Motif = ({ line, tint, rand }) => {
  const count = 17, w = 38, gap = 20, x0 = 600 - (count * (w + gap) - gap) / 2, hot = whole(rand, 6, 10), y = 318;
  const art = range(count).map(i => {
    const x = x0 + i * (w + gap);
    if (i === hot) return box(x - 8, 72, w + 16, y - 72, YELLOW);
    const up = rand() < 0.5, h = between(rand, 0.35, 1) * (up ? 128 : 104) * (1 - Math.abs(i - hot) / 16);
    return box(x, up ? y - h : y, w, h, up ? tint : WHITE);
  }).join('');
  return { art: art + poly([[x0 - 32, y], [1200 - x0 + 32, y]], line, 7), lead: [[x0 + hot * (w + gap) + w / 2, y - 34]], edge: y };
};

/** A wall of everything read so far. Only the last few tiles, in the yellow part, are still held. */
const window: Motif = ({ tint, rand }) => {
  const rows = 7, cols = 19, held = 4, step = 56, size = 42, x0 = 600 - (cols * step - (step - size)) / 2, y0 = 68;
  const wall = range(rows * cols - held).map(i => bar(x0 + (i % cols) * step, y0 + Math.floor(i / cols) * step, size, size, tint)).join('');
  const fx = x0 + (cols - held) * step - 9, fy = y0 + (rows - 1) * step - 9, fw = held * step + 4, fh = size + 18;
  const kept = range(held).map(i => box(fx + 9 + i * step, fy + 9, size, size, WHITE, INK, 3) + text(fx + 18 + i * step, fy + 19, 24, 2, INK, rand, 14)).join('');
  return { art: wall + box(fx, fy, fw, fh, YELLOW) + kept, lead: [[fx + 2 * step + 2, fy + fh / 2]], edge: fy + fh };
};

/** A stack of layers read from left to right. The yellow ones are run again before the reader goes on. */
const again: Motif = ({ line, tint, rand }) => {
  const count = 15, w = 34, gap = 24, step = w + gap, x0 = 600 - (count * step - gap) / 2, from = 5, to = 9, top = 206, h = 236;
  const layers = range(count).map(i => box(x0 + i * step, top, w, h, i % 4 === 2 && (i < from || i > to) ? tint : WHITE) + text(x0 + i * step + 9, top + 28, 16, 7, INK, rand, 30)).join('');
  const fx = x0 + from * step - 13, fw = (to - from + 1) * step - gap + 26, a = fx + 24, b = fx + fw - 24;
  const back = path(`M${n(b)} ${top - 34}V122C${n(b)} 84 ${n(b - 20)} 70 ${n(b - 50)} 70H${n(a + 50)}C${n(a + 20)} 70 ${n(a)} 84 ${n(a)} 122V${top - 44}`, line, 7) + path(`M${n(a - 17)} ${top - 62}L${n(a)} ${top - 40}L${n(a + 17)} ${top - 62}`, line, 7);
  return { art: back + box(fx, top - 26, fw, h + 52, YELLOW) + layers, lead: [[fx + fw / 2, top + h + 12]], edge: top + h + 26 };
};

/** A page of notes handed to someone sitting an exam. One line of the notes gives the answer away. */
const crib: Motif = ({ line, tint, rand }) => {
  const rows = 9, hot = 6, x = 190, y = 72, w = 400, gap = 38;
  const notes = range(rows).map(i => {
    const top = y + 34 + i * gap;
    return i === hot ? box(x + 26, top - 13, w - 52, 34, YELLOW) + bar(x + 44, top, 210, 8, INK) : bar(x + 44, top, (w - 88) * (i % 4 === 3 ? 0.55 : 0.8 + rand() * 0.2), 8, INK);
  }).join('');
  const sheet = range(4).map(i => box(765, 142 + i * 66, 34, 34, i === 2 ? INK : WHITE) + bar(822, 155 + i * 66, 105 + rand() * 60, 8, INK)).join('');
  return { art: poly([[x + w, 266], [720, 266]], line, 7) + path('M692 238L720 266L692 294', line, 7) + box(x, y, w, 368, WHITE) + notes + box(735, 112, 275, 300, tint) + sheet, lead: [[x + 330, y + 38 + hot * gap]], edge: 440 };
};

/** Two drawings of the same lamp, side by side. In one the shade has slipped. The other one is picked. */
const versus: Motif = ({ line, tint }) => {
  const y = 72, w = 350, h = 366, left = 190, right = 660;
  const shade = (x: number, fill: string, extra = '') => path(`M${x - 52} ${y + 44}H${x + 52}L${x + 100} ${y + 176}H${x - 100}Z`, INK, 4, fill, extra);
  const foot = (x: number, fill: string) => box(x - 10, y + 176, 20, 104, fill) + box(x - 74, y + 280, 148, 36, fill);
  const a = left + w / 2, b = right + w / 2;
  const art = box(left, y, w, h, WHITE) + foot(a, tint) + shade(a, tint, `transform="rotate(-24 ${a} ${y + 110}) translate(-34 -4)"`) + box(right, y, w, h, YELLOW) + foot(b, WHITE) + shade(b, WHITE) + path('M584 219L616 255L584 291', line, 7);
  return { art, lead: [[b, y + 340]], edge: y + h };
};

/** A row of notes, one for each word. The newest word looks back at all of them, and most of all at one. */
const lookback: Motif = ({ line, tint, rand }) => {
  const count = 8, w = 78, h = 176, gap = 48, x0 = 600 - (count * (w + gap) - gap) / 2, top = 262, hot = 2, last = count - 1;
  const at = (i: number) => x0 + i * (w + gap), mid = (i: number) => at(i) + w / 2;
  const chain = range(last).map(i => poly([[at(i) + w + 6, top + h / 2], [at(i + 1) - 6, top + h / 2]], line, 6)).join('');
  const arcs = range(last).map(i => { const far = mid(last) - mid(i), high = top - 40 - far * 0.19; return path(`M${n(mid(last))} ${top - 14}C${n(mid(last) - far * 0.12)} ${n(high)} ${n(mid(i) + far * 0.12)} ${n(high)} ${n(mid(i))} ${top - 14}`, i === hot ? INK : line, i === hot ? 9 : 4); }).join('');
  const cards = range(count).map(i => box(at(i), top, w, h, i === hot ? YELLOW : i === last ? tint : WHITE) + range(5).map(k => rand() < 0.62 || i === hot ? bar(at(i) + 16, top + 22 + k * 29, 46, 14, INK) : bar(at(i) + 16, top + 22 + k * 29, 46, 14, line)).join('')).join('');
  return { art: chain + arcs + cards, lead: [[mid(hot), top + h - 6]], edge: top + h };
};

/** A short program, one line of it at work, and a film that shows what the line does. */
const program: Motif = ({ line, tint }) => {
  const x = 150, y = 72, w = 440, h = 380, at = 3, rows = [[0, 190], [0, 130], [0, 220], [1, 250], [1, 200], [1, 280], [0, 160]];
  const codes = rows.map(([deep, long], i) => bar(x + 40, y + 47 + i * 44, 14, 14, i === at ? INK : tint) + bar(x + 78 + deep * 44, y + 47 + i * 44, long, 14, INK)).join('');
  const fx = 680, fw = 370, fy = 116, fh = 248, cx = fx + fw / 2, cy = fy + fh / 2;
  const film = box(fx, fy, fw, fh, tint) + path(`M${cx - 38} ${cy - 50}L${cx + 52} ${cy}L${cx - 38} ${cy + 50}Z`, INK, 5, WHITE) + bar(fx, fy + fh + 26, fw, 12, line) + bar(fx, fy + fh + 26, 210, 12, INK);
  const lit = y + 47 + at * 44 + 7;
  return { art: box(x, y, w, h, WHITE) + box(x - 22, lit - 24, w + 44, 48, YELLOW) + codes + poly([[x + w + 30, lit], [fx - 10, lit]], line, 6) + film, lead: [[x + 180, lit + 6]], edge: y + h };
};

/** A ball goes down into a valley in ever smaller steps. The yellow one has arrived. */
const valley: Motif = ({ line, tint }) => {
  const cx = 600, low = 418, reach = 430, high = 330, at = (u: number): [number, number] => [cx + u * reach, low - u * u * high], r = 26;
  const curve = range(61).map(i => at(-1 + i / 30));
  const stops = [-0.93, -0.6, -0.36, -0.19], balls = stops.map(u => { const [x, y] = at(u), tilt = Math.atan2(2 * u * high, reach); return [x - Math.sin(tilt) * r, y - Math.cos(tilt) * r] as [number, number]; });
  const hops = balls.slice(1).map(([x, y], i) => { const [a, b] = balls[i], out = 0.71 * (r + 9), top = y - r - 11; return path(`M${n(a + out)} ${n(b - out)}Q${n(x - (x - a) * 0.12)} ${n(b - r - 14)} ${n(x)} ${n(top)}`, line, 6); }).join('');
  return { art: path('M' + curve.map(point => point.map(n).join(' ')).join('L'), INK, 9) + hops + balls.map(([x, y], i) => dot(x, y, r, i % 2 ? WHITE : tint)).join('') + dot(cx, low - 40, 34, YELLOW, INK, 5), lead: [[cx, low - 22]], edge: low + 6 };
};

/** Neurons side by side in layers, each joined to all of the next. One of the answers is picked. */
const network: Motif = ({ line, tint, rand }) => {
  const layers = [4, 6, 6, 3], y0 = 72, h = 372, r = 25, picked = 1;
  const at = (col: number, row: number): [number, number] => [215 + col * 256, y0 + (h / layers[col]) * (row + 0.5)];
  const wires = layers.slice(1).map((count, col) => range(layers[col]).map(a => range(count).map(b => poly([at(col, a), at(col + 1, b)], rand() < 0.16 || (col === 2 && b === picked) ? INK : line, rand() < 0.2 ? 5 : 2.5)).join('')).join('')).join('');
  const nodes = layers.map((count, col) => range(count).map(row => { const [x, y] = at(col, row), last = col === 3; return last ? box(x - 40, y - 40, 80, 80, row === picked ? YELLOW : WHITE, INK, row === picked ? 5 : 4) : dot(x, y, r, rand() < 0.45 ? tint : WHITE); }).join('')).join('');
  const [x, y] = at(3, picked);
  return { art: wires + nodes, lead: [[x + 24, y], [x + 68, y]], edge: undefined };
};

/** A small window slides over the squares of a seven, and writes down what it finds. */
const filter: Motif = ({ line, tint }) => {
  const seven = ['1111111', '0000011', '0000110', '0001100', '0001100', '0011000', '0011000'], c = 52, x0 = 205, y0 = 76, m = 58, mx = 748, my = 120;
  const squares = seven.flatMap((row, j) => [...row].map((v, i) => box(x0 + i * c, y0 + j * c, c, c, v === '1' ? tint : WHITE, INK, 2.5))).join('');
  const wx = x0 + 3 * c, wy = y0 + 1 * c, pane = box(wx, wy, 3 * c, 3 * c, YELLOW, INK, 7) + range(9).map(i => { const a = 3 + (i % 3), b = 1 + Math.floor(i / 3); return bar(x0 + a * c + 18, y0 + b * c + 18, c - 36, c - 36, seven[b][a] === '1' ? INK : line); }).join('');
  const map = range(25).map(i => { const a = i % 5, b = Math.floor(i / 5), here = a === 3 && b === 1; return box(mx + a * m, my + b * m, m, m, here ? INK : b < 1 || a + b === 5 ? tint : WHITE, INK, 2.5); }).join('');
  return { art: squares + map + poly([[wx + 3 * c + 4, wy + 1.5 * c], [mx + 3 * m - 6, my + 1.5 * m]], INK, 5) + pane, lead: [[wx + 1.5 * c, wy + 2.7 * c]], edge: y0 + 7 * c };
};

export const models = { filter, network, valley, program, versus, lookback, crib, again, nudge, window, curve, relay, candles, wave, episodes, transcript, house, parts, slots, braces, stream, bubbles, crew, split, hub, route, cycle, lanes, gather, wall } satisfies Record<string, Motif>;
