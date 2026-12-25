import type { Drawing, Fill, Sheet } from './kit.ts';

// The drawings of "Build a personalised travel planner with the OpenAI Assistants API".
// Violet is our own Python, amber an assistant, blue its code interpreter and green what comes out.

const FUNCTIONS = ['get_coordinates', 'get_weather', 'create_city_map'];

export const team: Drawing = {
  alt: 'One thread in four steps: we ask for a day in Kyoto, the Travel Assistant answers with ten places, their weather and a map, we ask for a Word document, and the document assistant answers with the guide. The Travel Assistant can use three Python functions of ours and a code interpreter. The document assistant has only a code interpreter.',
  draw(s) {
    const thread: [string, string, Fill][] = [['We ask', 'a day in Kyoto', 'white'], ['Travel Assistant', '10 places and a map', 'white'], ['We ask', 'a Word document', 'white'], ['Document assistant', 'the guide', 'green']];
    // First Python tells the assistant the date, then our three functions run in this order.
    const tools = (x: number, y: number, w: number, gap: number) => {
      const use = (turn: number, box: ReturnType<Sheet['box']>) => s.lit(box, 1.9 + turn * 0.4, 2.5 + turn * 0.4);
      FUNCTIONS.forEach((name, i) => use(i + 1, s.box(x + (i % 2) * (w + gap), y + Math.floor(i / 2) * (30 + gap), w, 30, { fill: 'violet', label: name, size: 13, weight: 400 })));
      use(0, s.box(x + w + gap, y + 30 + gap, w, 30, { fill: 'blue', label: 'code interpreter', size: 13, weight: 400 }));
    };
    // The thread grows message by message. The first assistant reads our question, the second one all that is there by then.
    const written = [0, 4, 5, 8.1], reads = [0.8, 5.6], works = [1.4, 6.2], writes = [3.5, 7.6];
    const message = (i: number, x: number, y: number, w: number, h: number) => {
      const draw = () => s.lit(s.box(x, y, w, h, { fill: thread[i][2], label: thread[i][0], sub: thread[i][1] }), written[i], written[i] + 0.8);
      if (i) s.at(written[i], draw, { faint: true }); else draw();
      if (i < 3) s.lit({ x, y, w, h }, reads[1], works[1]);
    };
    const go = (points: [number, number][], at: number) => { s.arrow(points); s.move(points, { at, seconds: 0.6 }); };
    if (s.narrow) {
      const W = s.W, half = (W - 8) / 2;
      s.text(0, 8, 'One thread, read by both assistants', { anchor: 'start', weight: 600, size: 13.5 });
      message(0, 0, 26, W, 44);
      go([[W / 2, 74], [W / 2, 92]], reads[0]);
      s.lit(s.box(0, 98, W, 36, { fill: 'amber', label: 'Travel Assistant' }), works[0], works[0] + 0.6);
      tools(0, 142, half, 8);
      go([[W / 2, 214], [W / 2, 232]], writes[0]);
      message(1, 0, 238, W, 44);
      s.arrow([[W / 2, 286], [W / 2, 304]]);
      message(2, 0, 310, W, 44);
      go([[W / 2, 358], [W / 2, 376]], reads[1]);
      s.lit(s.box(0, 382, W, 36, { fill: 'amber', label: 'Document assistant' }), works[1], works[1] + 0.6);
      s.lit(s.box(0, 426, W, 30, { fill: 'blue', label: 'code interpreter', size: 13, weight: 400 }), works[1] + 0.6, writes[1]);
      go([[W / 2, 460], [W / 2, 478]], writes[1]);
      message(3, 0, 484, W, 44);
      return 552 + s.key(0, 552, [['violet', 'our functions, run on our computer'], ['blue', 'run in a sandbox at OpenAI']]) - 6;
    }
    const w = 153, gap = 20, top = 28, x = (i: number) => i * (w + gap);
    s.text(0, 8, 'One thread, read by both assistants', { anchor: 'start', weight: 600, size: 13.5 });
    thread.forEach((_, i) => {
      message(i, x(i), top, w, 48);
      if (i < 3) s.line([[x(i) + w + 4, top + 24], [x(i + 1) - 4, top + 24]]);
    });
    const low = 118, wide = 2 * w + gap;
    for (const [i, name] of [[0, 'Travel Assistant'], [2, 'Document assistant']] as const) {
      const start = works[i / 2];
      s.lit(s.box(x(i), low, wide, 40, { fill: 'amber', label: name }), start, start + 0.6);
      go([[x(i) + w / 2, top + 54], [x(i) + w / 2, low - 6]], reads[i / 2]);
      s.text(x(i) + w / 2 + 10, 97, 'reads', { size: 13, anchor: 'start' });
      go([[x(i + 1) + w / 2, low - 6], [x(i + 1) + w / 2, top + 54]], writes[i / 2]);
      s.text(x(i + 1) + w / 2 + 10, 97, 'writes', { size: 13, anchor: 'start' });
    }
    tools(x(0), low + 48, (wide - 8) / 2, 8);
    s.lit(s.box(x(2), low + 48, wide, 30, { fill: 'blue', label: 'code interpreter', size: 13, weight: 400 }), works[1] + 0.6, writes[1]);
    const y = low + 146;
    return y + s.key(0, y, [['violet', 'our functions, run on our computer'], ['blue', 'run in a sandbox at OpenAI']]) - 4;
  },
};

export const run: Drawing = {
  alt: 'One run. The assistant picks ten places, then stops and asks our code for ten coordinates. It continues, stops again for ten weather reports, continues, stops for one map, and then writes its reply and is completed.',
  draw(s) {
    const turns = [['picks 10 places', 'in_progress'], ['reads 10 positions', 'in_progress'], ['reads 10 reports', 'in_progress'], ['writes the reply', 'completed']];
    const calls = [['10 × get_coordinates', 'Kinkaku-ji', '35.04, 135.73'], ['10 × get_weather', '35.04, 135.73', '6.47 °C, overcast'], ['1 × create_city_map', '10 places', 'Kyoto.png']];
    // The run goes back and forth: a box at work, then what it sends. After the first stop it goes a little faster.
    let time = 0, pace = 1;
    const work = (box: ReturnType<Sheet['box']>, seconds: number) => s.lit(box, time, time += seconds * pace);
    const go = (points: [number, number][]) => { s.arrow(points); s.move(points, { at: time, seconds: 0.55 * pace }); time += 0.55 * pace; };
    if (s.narrow) {
      const w = 206, x = 48, mid = x + w / 2;
      let y = 0;
      turns.forEach(([label, status], i) => {
        work(s.box(x, y, w, 46, { fill: i === 3 ? 'green' : 'amber', label, sub: status }), 0.8);
        y += 46;
        if (i === 3) return;
        go([[mid, y + 5], [mid, y + 25]]);
        s.text(mid + 10, y + 14, 'requires_action', { size: 12.5, anchor: 'start', tone: 'soft' });
        y += 31;
        work(s.box(0, y, s.W, 48, { fill: 'violet', label: calls[i][0], sub: `${calls[i][1]}  →  ${calls[i][2]}` }), 1.2);
        y += 48;
        go([[mid, y + 5], [mid, y + 25]]);
        pace = 0.75;
        s.text(mid + 10, y + 14, 'submit_tool_outputs', { size: 12.5, anchor: 'start', tone: 'soft' });
        y += 31;
      });
      return y + 2;
    }
    const w = 144, gap = (s.W - 4 * w) / 3, x = (i: number) => i * (w + gap), top = 28, low = 128;
    s.text(0, 8, 'The assistant, at OpenAI', { anchor: 'start', weight: 600, size: 13.5 });
    turns.forEach(([title, status], i) => {
      work(s.box(x(i), top, w, 50, { fill: i === 3 ? 'green' : 'amber', label: title, sub: status }), 0.8);
      if (i === 3) return;
      const [label, from, to] = calls[i], middle = x(i) + w + gap / 2, down = middle - 52, up = middle + 52;
      go([[down, top + 56], [down, low - 6]]);
      s.at(time, () => {
        s.text(middle, low + 62, from, { size: 13 });
        s.arrow([[middle, low + 72], [middle, low + 88]]);
      }, { faint: true });
      s.at(time + 0.5 * pace, () => s.text(middle, low + 100, to, { size: 13 }), { faint: true });
      work(s.box(middle - 78, low, 156, 44, { fill: 'violet', label, size: 13 }), 1.2);
      go([[up, low - 6], [up, top + 56]]);
      pace = 0.75;
    });
    s.text(0, low + 22, 'Our code', { anchor: 'start', weight: 600, size: 13.5 });
    return low + 108;
  },
};

// Where the ten places are, in kilometres east and north, from the coordinates in the saved output.
const PLACES = [[35.03952925, 135.72953725], [35.03346305, 135.71808845], [35.0268996, 135.79837137], [34.9771706, 135.77457538], [34.96751925, 135.77971008], [35.018018, 135.67450038], [35.0116959, 135.75917635], [35.0050244, 135.76556993], [35.0080674, 135.7710399], [35.0046897, 135.77840296]].map(([lat, lon]) => [(lon - 135.6745) * 91.1, (35.03953 - lat) * 111.2]);
/** `sides` says on which side of its dot each number stands: right, left, above or below. The route is drawn from `start` on, in seconds, at the same speed on every map. */
function route(s: Sheet, x: number, y: number, scale: number, order: number[], sides: string, title: string, start: number) {
  s.text(x, y, title, { anchor: 'start', weight: 600, size: 13.5 });
  const at = (i: number): [number, number] => [x + 12 + PLACES[i][0] * scale, y + 34 + PLACES[i][1] * scale];
  let time = start;
  order.slice(1).forEach((to, i) => {
    const [a, b] = [at(order[i]), at(to)], length = Math.hypot(b[0] - a[0], b[1] - a[1]), cut = 7, speed = 7.4 * scale;
    // Each leg lies flat in a group that is turned, so that it can be uncovered from one stop to the next.
    s.raw(`<g transform="translate(${a[0]} ${a[1]}) rotate(${(Math.atan2(b[1] - a[1], b[0] - a[0]) * 180) / Math.PI})">`);
    s.wipe(time + cut / speed, (length - 2 * cut) / speed, { x: cut, y: -2, w: length - 2 * cut, h: 4 }, () => s.raw(`<path d="M${cut} 0H${length - cut}" class="l-${length > 11 * scale ? 'coral' : 'soft'}"/>`));
    s.raw('</g>');
    time += length / speed;
  });
  // a small dot, because the numbers stand close to the lines
  s.move(order.map(at), { at: start, seconds: time - start, even: true, draw: () => s.dot(0, 0, 3, 'deep') });
  PLACES.forEach((_, i) => {
    const [cx, cy] = at(i), [dx, dy] = ({ r: [9, 0], l: [-9, 0], a: [0, -14], b: [0, 14] } as Record<string, [number, number]>)[sides[i]];
    s.raw(`<circle cx="${cx}" cy="${cy}" r="5" class="f-${i ? 'violet' : 'deep'}"/>`);
    s.text(cx + dx, cy + dy, String(i + 1), { size: 13, weight: 600, anchor: dx > 0 ? 'start' : dx < 0 ? 'end' : 'middle' });
  });
  const low = y + 34 + PLACES[4][1] * scale;
  s.line([[x + 7, low], [x + 7 + 2 * scale, low]]);
  s.text(x + 7 + scale, low - 12, '2 km', { size: 12.5, tone: 'soft' });
  return { end: low + 8, time };
}

export const order: Drawing = {
  alt: 'Two maps of the same ten places in Kyoto. In the assistant’s order the line crosses the city from west to east, runs south, and then goes back across to the far west before it ends in the centre: about 37 kilometres. The shortest order from the same start does the west first and ends in the south: about 25 kilometres.',
  draw(s) {
    const scale = s.pick(26, 24.5), given = PLACES.map((_, i) => i), best = [0, 1, 5, 6, 7, 8, 2, 9, 3, 4];
    const { end, time } = route(s, 0, 8, scale, given, 'rarrrbabab', 'The assistant’s order: 37 km', 0);
    return route(s, s.pick(346, 0), s.pick(8, end + 34), scale, best, 'rarrrbabar', 'The shortest order: 25 km', time + 0.4).end;
  },
};

export const files: Drawing = {
  alt: 'The map Kyoto.png is saved on our computer. We upload it with client.files.create and OpenAI gives it a file id. The code interpreter runs Python in a sandbox at OpenAI and puts the map in the Word guide. We copy the guide back with openai.files.content and save it as Kyoto.docx.',
  draw(s) {
    const narrow = s.narrow, a = s.pick(168, 124), b = s.pick(210, 148), x2 = s.W - b, mid2 = x2 + b / 2;
    s.text(0, 8, 'Our computer', { anchor: 'start', weight: 600, size: 13.5 });
    s.text(x2, 8, 'OpenAI', { anchor: 'start', weight: 600, size: 13.5 });
    const y1 = 28, y2 = s.pick(100, 114), y3 = s.pick(172, 200), h = 48;
    s.box(0, y1, a, h, { fill: 'violet', label: 'Kyoto.png', sub: s.pick('from create_city_map', 'our map') });
    s.box(x2, y1, b, h, { fill: 'white', label: 'a copy', sub: 'known by its file id' });
    s.box(x2, y2, b, h, { fill: 'blue', label: 'code interpreter', sub: s.pick('writes the document', 'writes the guide') });
    s.box(x2, y3, b, h, { fill: 'green', label: 'the guide', sub: s.pick('with a file id of its own', 'with its own file id') });
    s.box(0, y3, a, h, { fill: 'green', label: 'Kyoto.docx' });
    if (narrow) {
      s.arrow([[a + 5, y1 + h / 2], [x2 - 6, y1 + h / 2]]);
      s.text(0, y1 + h + 18, 'client.files.create()', { size: 13, anchor: 'start' });
      s.arrow([[x2 - 5, y3 + h / 2], [a + 6, y3 + h / 2]]);
      s.text(0, y3 - 18, 'openai.files.content()', { size: 13, anchor: 'start' });
    } else {
      s.arrow([[a + 6, y1 + h / 2], [x2 - 6, y1 + h / 2]], { label: 'client.files.create()' });
      s.arrow([[x2 - 6, y3 + h / 2], [a + 6, y3 + h / 2]], { label: 'openai.files.content()' });
    }
    s.arrow([[mid2, y1 + h + 5], [mid2, y2 - 6]]);
    s.arrow([[mid2, y2 + h + 5], [mid2, y3 - 6]]);
    return y3 + h + 2;
  },
};
