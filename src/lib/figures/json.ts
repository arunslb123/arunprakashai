import { measure, type Drawing, type Fill, type Sheet } from './kit.ts';

// The drawings of "Anthropic Claude 3: Messages API with JSON Mode".
// Violet is what you write, green is what Claude writes.

/** Lines of code from the left, inside a box. With `when`, each line is written at its own second. */
function code(s: Sheet, x: number, y: number, lines: string[], size = 12.5, when?: number[]) {
  lines.forEach((line, i) => {
    const wide = measure('0', size, 400, true), left = x + (line.length - line.trimStart().length) * wide, middle = y + i * size * 1.5;
    const write = () => s.text(left, middle, line.trimStart(), { size, mono: true, anchor: 'start' });
    if (when) s.wipe(when[i], line.length * 0.03, { x: left, y: middle - size * 0.75, w: x + line.length * wide - left, h: size * 1.5 }, write); else write();
  });
}

export const prefill: Drawing = {
  alt: 'A conversation of two turns. You write the user turn, which holds the recipe and the question, and the start of the assistant turn: Here is the JSON requested, and an opening brace. Claude continues the same assistant turn from "ingredients" to the closing brace. Only the part Claude writes comes back.',
  draw(s) {
    const x = s.pick(84, 0), w = s.pick(436, 312), pad = 14;
    const role = (y: number, name: string) => s.text(0, y, name, { anchor: 'start', size: 13.5, weight: 600 });
    const top = s.pick(4, 24);
    if (s.narrow) role(8, 'user'); else role(top + 18, 'user');
    s.box(x, top, w, 74, { fill: 'violet' });
    s.text(x + pad, top + 19, 'RECIPE: Banana Bread Recipe …', { anchor: 'start', size: 13.5 });
    s.text(x + pad, top + 40, 'Give me a JSON dictionary of\ningredients and quantities.', { anchor: 'start', size: 13.5 });
    const turn = top + 74 + s.pick(16, 40);
    if (s.narrow) role(turn - 16, 'assistant'); else role(turn + 18, 'assistant');
    const ours = s.box(x, turn, w, 52, { fill: 'violet' });
    code(s, x + pad, turn + 17, ['Here is the JSON requested:', '{']);
    const rest = turn + 52, area = { x, y: rest, w, h: 112 };
    // You send both violet parts. Then Claude goes on right after the brace, line by line.
    s.lit({ x, y: top, w, h: 74 }, 0.2, 1.2);
    s.lit(ours, 1.2, 2.2);
    s.at(2.4, () => s.box(x, rest, w, 112, { fill: 'green' }), { faint: true });
    s.lit(area, 2.4, 6.4);
    code(s, x + pad, rest + 18, s.pick(['  "ingredients":[', '    { "item":"ripe bananas", "amount":"3", … },', '    … 7 more', '  ]', '}'], ['  "ingredients":[', '    { "item":"ripe bananas", … },', '    … 7 more', '  ]', '}']), 12.5, [2.8, 3.5, 5.1, 5.7, 6]);
    if (s.narrow) {
      const y = rest + 112 + 20;
      return y + s.key(0, y, [['violet', 'you send this'], ['green', 'Claude writes the rest']], { gap: 18 }) - 4;
    }
    s.brace(top, rest - 5, x + w + 14, 'you send this');
    s.at(6.4, () => s.brace(rest + 5, rest + 112, x + w + 14, 'Claude writes this,\nand only this\ncomes back'));
    return rest + 116;
  },
};

export const parse: Drawing = {
  alt: 'The reply starts at "ingredients" and has no opening brace. The parsing line puts the brace back in front, keeps everything up to the last closing brace and drops any text after it. json.loads then turns the text into a Python dictionary.',
  draw(s) {
    const h = 34, brace = s.pick(38, 34), after = s.pick(150, 70), body = s.W - 2 * brace - after - 12, a = brace + 4, b = a + body, c = b + brace + 8;
    const head = (y: number, text: string) => s.text(0, y, text, { anchor: 'start', size: 13.5, weight: 600 });
    const inner = s.pick('"ingredients":[ … 8 items … ]', '"ingredients":[ … ]'), mono = { size: s.pick(13, 12), mono: true };
    // The code takes the reply as it is, puts the brace in front, cuts after the last brace and parses.
    const [take, front, find, cut, load] = [0.6, 1.8, 3, 3.9, 5.2];
    const piece = (x: number, y: number, w: number, text: string, fill: Fill, dash = false) => { s.box(x, y, w, h, { fill, dash }); s.text(x + w / 2, y + h / 2, text, mono); };

    head(8, 'The text that comes back');
    let y = 24;
    s.box(0, y, brace, h, { fill: 'none', dash: true });
    piece(a, y, body, inner, 'green');
    piece(b, y, brace, '}', 'green');
    const extra = { fill: 'grey', dash: true, label: s.pick('any words after it', 'extra'), size: 13, weight: 400 } as const;
    s.box(c, y, after, h, extra);
    s.text(0, y + h + 15, 'no { here', { size: 12.5, tone: 'soft', anchor: 'start' });

    y = 134;
    head(y - 16, 'What the code puts together');
    const under = y + h + 9;
    s.at(front, () => {
      piece(0, y, brace, '{', 'violet');
      s.text(brace / 2, under + 13, s.pick('"{" +', '"{"+'), { size: 12, mono: true });
    });
    s.lit({ x: 0, y, w: brace, h }, front, front + 1);
    s.at(take, () => { piece(a, y, body, inner, 'green'); piece(b, y, brace, '}', 'green'); }, { faint: true });
    s.only(take, cut, () => s.box(c, y, after, h, extra));
    s.lit({ x: b, y, w: brace, h }, find, cut + 0.5);
    s.at(cut, () => {
      s.line([[c + 1, y - 6], [c + 1, y + h + 6]], { tone: 'coral' });
      s.text(c + 10, y + h / 2, s.pick('cut after the last }', 'cut here'), { size: 12.5, tone: 'soft', anchor: 'start' });
      s.line([[a + 1, under - 3], [a + 1, under], [b + brace - 1, under], [b + brace - 1, under - 3]]);
      s.text((a + b + brace) / 2, under + 13, s.pick('message[:message.rfind("}") + 1]', 'message[: last } + 1]'), { size: 12, mono: true });
    });

    const low = under + 30, mid = (a + b + brace) / 2;
    s.arrow([[mid, low], [mid, low + 26]]);
    s.move([[mid, low], [mid, low + 26]], { at: load, seconds: 0.6 });
    s.text(mid + 12, low + 12, 'json.loads', { size: 12, mono: true, anchor: 'start' });
    const out = low + 33, tall = s.pick(52, 72);
    s.box(0, out, s.W, tall, { fill: 'white' });
    s.at(load + 0.6, () => {
      if (s.narrow) code(s, 12, out + 18, ["output_json[\"ingredients\"][0]", "→ {'item': 'ripe bananas',", "   'amount': '3', …}"], 12);
      else code(s, 16, out + 17, ["output_json[\"ingredients\"][0]", "→ {'item': 'ripe bananas', 'amount': '3', 'notes': 'mashed'}"], 12.5);
    }, { faint: true });
    return out + tall + 2;
  },
};

// Four lines of the recipe, cut into the parts Claude sorted them into, and the values in its answer.
type Part = [text: string, fill?: Fill];
const LINES: { parts: Part[]; values: [string, string, string] }[] = [
  { parts: [['3', 'amber'], ['ripe bananas', 'blue'], [','], ['mashed', 'grey']], values: ['ripe bananas', '3', 'mashed'] },
  { parts: [['1/3 cup', 'amber'], ['melted', 'grey'], ['butter', 'blue']], values: ['butter', '1/3 cup', 'melted'] },
  { parts: [['1', 'amber'], ['egg', 'blue'], [','], ['beaten', 'grey']], values: ['egg', '1', 'beaten'] },
  { parts: [['Pinch', 'amber'], ['of'], ['salt', 'blue']], values: ['salt', '1 pinch', ''] },
];

export const fields: Drawing = {
  alt: 'Four lines of the recipe and the record each became. 3 ripe bananas, mashed became item ripe bananas, amount 3 and notes mashed. 1/3 cup melted butter became butter, 1/3 cup, melted. 1 egg, beaten became egg, 1, beaten. Pinch of salt became salt, 1 pinch, with no notes.',
  draw(s) {
    const size = 13.5, h = 26, fills: Fill[] = ['blue', 'amber', 'grey'], names = ['"item"', '"amount"', '"notes"'];
    const left = s.pick(290, 0), gap = 8, widths = s.pick([142, 116, 108], [118, 94, 84]), step = s.pick(42, 86);
    const at = widths.map((_, i) => left + widths.slice(0, i).reduce((sum, w) => sum + w + gap, 0));
    if (!s.narrow) s.text(0, 8, 'The recipe says', { anchor: 'start', size: 13.5, weight: 600 });
    if (!s.narrow) names.forEach((name, i) => s.text(at[i] + widths[i] / 2, 8, name, { size: 13, mono: true }));
    LINES.forEach(({ parts, values }, row) => {
      const y = s.pick(26, 2) + row * step, records = s.pick(y, y + h + 8);
      let x = 0;
      for (const [text, fill] of parts) {
        const w = measure(text, size);
        if (fill) { s.box(x, y, w + 12, h, { fill }); s.text(x + 6 + w / 2, y + h / 2, text, { size }); x += w + 18; }
        else { s.text(x + (text === ',' ? -4 : 0), y + h / 2, text, { size, anchor: 'start' }); x += w + (text === ',' ? 2 : 6); }
      }
      if (!s.narrow) s.arrow([[Math.max(x + 4, 214), y + h / 2], [left - 10, y + h / 2]]);
      values.forEach((value, i) => s.box(at[i], records, widths[i], h, value ? { fill: fills[i], label: value, size: 13, weight: 400 } : { fill: 'none', dash: true }));
    });
    if (!s.narrow) return 26 + 3 * step + h + 2;
    const y = 2 + 4 * step + 2;
    return y + s.key(0, y, names.map((name, i) => [fills[i], name.replaceAll('"', '')] as [Fill, string]), { gap: 22 }) - 4;
  },
};
