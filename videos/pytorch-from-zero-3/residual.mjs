import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// The 5, the 0.1 and the blame of 2 are made up, the same as in the drawing. The counts of wrong digits are the averages of three runs each (results.json, deep/norm/train_wrong).
// The maps are real: one of the 16 maps of the first test digit, a 7, in the two trained networks with 32 layers, after layer 1, 3, 5 … 31. A letter for each of the 7 × 7 squares, from a (far below 0) over i (0) to q (far above).
const WITHOUT = [
  'iiiiiiiihhiiiiigdcafiiiiidhiiiiffiiiiheiiiiifeiii', 'iijkkjhigfgfgfihmnikkihhjdikiifafihjkhchmgjihgkhi', 'ihffefhklmjfggllmegifggeajcfgjhkkbhhiildgiifgifii', 'jjjljhgmknolkiqmkhdijnlpnjihfciideebafgeeigiigegh',
  'ikllkkkjkkkiijlmqpmljjikjkjijkjjkjiikkkjijijjjhii', 'ahmiihijmkkjlkcggehmkihgceggimoqmhjgjjljhkjlijjjl', 'hjiiijiiejighjinqpkhiiknqmkjijiljkjijkjijiijjjhii', 'fkeejjhhlgdjpkjqqgihhilmiolillgilljlkhknjhjhijjih',
  'hihjlhhlqmkmmjkhgheijihgeedgkhggjfgijgihggigijihi', 'ghhggihgigldhjmggqokikpljmnkigmhikjgjiigjiihihgii', 'lijhffiogdmnmhjqfdefhieffdefghhgihihgihggiigiiigi', 'gffefghfcdddfifacfgihghhjhhijklhlkhhihhghhiiiiiih',
  'iigiggiigmggjhqkdkhhfmofgdgfjodgeghkkjhijihiiiiii', 'jnpnmjijlljmjiglmlhkhonhqkiigpmlmigidmhhhgliiihhh', 'migcfghjieecghjkbhiejehdcjejqbhddiijhbkihlgifjjij', 'fiigkhjgihkkjifneojhjfgiiijikalihhjflhkjighkhlhig',
];
const WITH = [
  'iiiiiiiihhiiiiigdcagiiiiidhiiiiffiiiiheiiiiiefiii', 'iijjjhhhgeefgjhfdcaeiiiklfhjhhjedgiiijdejjiihehii', 'ihijjhiigeffgigfdeaghhhkmhijhikfffjijjegkkijgfhjj', 'iiijjiiigfgfhihfdfaghiimnhijhjmgfgjikkeekkijhffji',
  'kkkkjjihfefehigebeagiijnqjilijnhgfljmlfemljkhffki', 'kjkjjihhgfgfhhhdafbfihhnqjikhjniffljlmedmljliefmj', 'kklkjjhhgfgghhhdbgcgihhnqjhlgiojggljlmgemljkieflj', 'kklkjjhgfegfghgcafbfiggloihlgiojghljklgemljkieflj',
  'kklkjjhhffhggggcaebfjggkmhhkgiojhhkiklgflkijiefkj', 'kklkjihgffggfggcadbfjggkmhhlgiqkhhkikmhflljkiefkj', 'kjkjihhgeegffggcadcfjgfikggjgiojghjiklhgjkjjifgkj', 'jjjiihhgefgffgfbadcfjffhifgjgioiggiijkggjkjjhfgki',
  'jjkiihhgefgffgfcaccfjgfhifgjgjoihhiiklhhkjjjhghji', 'kjkiihhfeffffgfbaccfjgfhifgjgjoihiiiklhhkjjjhghji', 'kjkihigfeffffgfcaccfkffhiegjgjojijijkmiiljjjhgiji', 'kjkihigfeffffgfcaccfkffgiehjgjpjijijknijljjjggiji',
];
const VIOLET = '#5b3fd0', GREY = '#717b9e';
const painted = text => [...text].map((letter, i) => { const v = (letter.charCodeAt(0) - 105) / 8; return v ? `<rect x="${i % 7}" y="${Math.floor(i / 7)}" width="1.03" height="1.03" fill="color-mix(in srgb, ${v > 0 ? VIOLET : GREY} ${Math.round(Math.abs(v) * 100)}%, #fff)"/>` : ''; }).join('');
const OLD = WITHOUT.map(painted), NEW = WITH.map(painted);
const map = (s, paths, x, y, size, { o = 1, lit = 0 } = {}) => {
  if (o < 0.01) return;
  s.raw(`<g opacity="${o.toFixed(2)}"><rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${size}" height="${size}" fill="#fff"/><g transform="translate(${x.toFixed(1)} ${y.toFixed(1)}) scale(${(size / 7).toFixed(4)})">${paths}</g><rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${size}" height="${size}" fill="none" stroke="${lit > 0.3 ? '#14204a' : '#aab6d8'}" stroke-width="${1.25 + 2 * lit}"/></g>`);
};

export default {
  title: 'A block that only adds',
  alt: 'A network with 32 layers gets 534 of 10,000 training digits wrong, one with 8 layers only 204. A map of a 7 is painted anew by every layer of the deep one. So two layers become a block that adds: x goes through the layers and also around them, and a plus joins both. With 5 going in and layers that make a tenth of it, 5.5 comes out. If the layers make 0, the 5 stays a 5. On the way back a blame of 2 takes both roads and arrives as 2.2, and through the layers alone only as 0.2. With shortcuts the map soon changes only a little from block to block, and 32 layers get 208 digits wrong.',
  code: `class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            layer(), layer())

    def forward(self, x):
        return x + self.layers(x)`,
  steps: [
    { name: 'Deeper is worse', rest: 0.2, lines: [], say: '8 layers read digits well. Do 32 layers read them better? | No. They get more of them wrong, even of those they have learned from.' },
    { name: 'Painted anew', rest: 0.2, lines: [], say: 'Follow one map of a 7 through the 32 layers. | Every layer paints it anew. To keep what was good, it would have to learn to copy it.' },
    { name: 'Two roads', rest: 0.2, lines: [[4, 5], [7], [8], [8]], say: 'So let two layers be a block. | x goes in, | and the last line uses it twice: once through the layers, once around them. | The plus joins both.' },
    { name: 'Only a change', rest: 0.2, lines: [[8], [8]], say: 'Say 5 goes in, and the layers make 0.5. Out comes 5.5. | If they have nothing to add, they make 0, and the 5 stays a 5.' },
    { name: 'The way back', rest: 0.2, lines: [[8], [8]], say: 'The blame for a mistake comes back on both roads. The plus passes on all of it. | Through the layers alone, only 0.2 would arrive.' },
    { name: 'Deep and good', lines: [[], [], [], [8]], say: 'Back to the deep network and its map. | With shortcuts, the map soon changes only a little from block to block. | 32 layers get 208 digits wrong, not 534. | A block doesn’t start again. It adds.' },
  ],
  poster: [3, 0],
  stage(s, T) {
    const t = T.t, at = (step, cue, late = 0) => T.time(step, cue) + late, go = (from, seconds = 0.4) => { const p = clamp((t - from) / seconds); return p < 0.5 ? 2 * p * p : 1 - 2 * (1 - p) ** 2; };

    // ---- 8 layers and 32 layers, and what each gets wrong
    const race = T.off(1, 0, 0.4);
    if (race > 0.01) s.group({ o: race }, () => {
      [[8, 40, 204, 0.3], [32, 206, 534, 2.3]].forEach(([many, y, wrong, late]) => {
        s.text(24, y, `${many} layers`, { size: 21, weight: 600, anchor: 'start', o: go(at(0, 0, late)) });
        for (let i = 0; i < many; i++) s.box(24 + i * 16, y + 22, 11, 52, { fill: 'violet', radius: 2, o: go(at(0, 0, late + 0.1 + i * 0.03), 0.25) });
        const bar = go(at(0, 1, 0.3), 1.1);
        s.raw(`<rect x="24" y="${y + 88}" width="${(wrong * 0.75 * bar).toFixed(1)}" height="28" rx="2" fill="${FILL.coral[0]}" stroke="#dc6f57" opacity="${go(at(0, 1, 0.2), 0.2)}"/>`);
        s.text(34 + wrong * 0.75 * bar, y + 102, `${Math.round(wrong * bar)} wrong`, { size: 20, weight: 600, tone: 'coral', anchor: 'start', o: go(at(0, 1, 0.3)) });
      });
      s.text(24, 366, 'of 10,000 digits they have learned from,\nafter 60,000 digits of training', { size: 19, tone: 'soft', anchor: 'start', o: go(at(0, 1, 2)) });
    });

    // ---- one map on its way through the deep network
    const film = T.on(1, 0, 0.4) * T.off(2, 0, 0.4);
    if (film > 0.01) s.group({ o: film }, () => {
      s.text(280, 38, 'one map, after layer 1, 3, 5 … 31', { size: 20, weight: 500 });
      OLD.forEach((paths, i) => {
        const x = 18 + (i % 8) * 67, y = 90 + Math.floor(i / 8) * 134, o = i ? go(at(1, 1, 0.1 + (i - 1) * 0.24), 0.2) : go(at(1, 0, 0.6), 0.4);
        map(s, paths, x, y, 56, { o, lit: i ? 0 : T.off(1, 1, 0.3) * o }); s.text(x + 28, y + 74, String(2 * i + 1), { size: 18, tone: 'soft', o });
        if (i % 8) s.arrow([[x - 10, y + 28], [x - 2, y + 28]], { o, width: 1.5 });
      });
      s.text(280, 370, 'violet is above 0, grey is below', { size: 18, tone: 'soft', o: T.on(1, 0, 0.4, 1.2) });
    });

    // ---- the same map in both deep networks, one above the other, after every second block
    const pair = T.on(5, 0, 0.4) * T.off(5, 2, 0.4);
    if (pair > 0.01) s.group({ o: pair }, () => {
      [['without shortcuts: painted anew', OLD, 40, at(5, 0, 0.3)], ['with shortcuts: soon only small changes', NEW, 212, at(5, 1, 0.1)]].forEach(([title, maps, y, from], k) => {
        s.text(18, y, title, { size: 21, weight: 600, anchor: 'start', o: go(from) });
        for (let i = 0; i < 8; i++) {
          const x = 18 + i * 67, o = go(from + 0.1 + i * 0.07, 0.25);
          map(s, maps[2 * i], x, y + (k ? 46 : 28), 56, { o }); s.text(x + 28, y + (k ? 46 : 28) + 74, String(4 * i + 1), { size: 18, tone: 'soft', o });
          if (i) s.arrow([[x - 10, y + (k ? 74 : 56)], [x - 2, y + (k ? 74 : 56)]], { o, width: 1.5 });
          if (i && k) s.arrow([[x - 39, y + 43], [x - 39, y + 28], [x + 24, y + 28], [x + 24, y + 42]], { o, width: 2, tone: 'ink' });
        }
      });
      s.text(280, 374, 'the number of the layer is under each map', { size: 18, tone: 'soft', o: go(at(5, 0, 0.8)) });
    });

    // ---- the block
    const X = 20, W = 58, Y = 146, H = 60, MID = Y + H / 2, FORK = 106, BX = 184, BW = 164, PLUS = 410, OX = 472, OW = 68, ARC = 62;
    const block = T.on(2, 0, 0.5, 0.2) * T.off(5, 0, 0.4), number = T.on(3, 0, 0.4), back = T.on(4, 0, 0.4), zero = T.on(3, 1, 0.5, 0.9) * T.off(4, 0, 0.3), nothing = zero > 0.5;
    const AROUND = [[FORK, MID], [FORK, ARC], [PLUS, ARC], [PLUS, MID - 36]], THROUGH = [[X + W, MID], [BX + 20, MID]], AFTER = [[BX + BW - 10, MID], [PLUS - 42, MID]];
    // when a value sets out, is made by the layers, and is added: in step 2 with x, then with a 5, then with layers that make 0
    const trip = t < at(3, 0, 0.3) ? { start: at(2, 2, 1), around: at(2, 2, 2.6), made: at(2, 2, 1.8), sum: at(2, 3, 0.5), end: at(3, 0) } : t < at(3, 1, 0.6) ? { start: at(3, 0, 0.6), around: at(3, 0, 0.9), made: at(3, 0, 2.2), sum: at(3, 0, 3.2), end: at(3, 1), values: ['5', '0.5', '5.5'] } : { start: at(3, 1, 1.5), around: at(3, 1, 1.8), made: at(3, 1, 2.5), sum: at(3, 1, 3.4), end: at(4, 0), values: ['5', '0', '5'] };
    if (block > 0.01) s.group({ o: block }, () => {
      const enter = T.on(2, 1, 0.5), joins = T.on(2, 3, 0.4), dim = lerp(1, 0.3, back), stay = 1 - go(trip.end, 0.3), [one, two, both] = trip.values ?? ['x', undefined, undefined];
      // the roads
      s.arrow([[X + W + 2, MID], [BX - 4, MID]], { p: enter, o: dim });
      s.arrow([[FORK, MID], [FORK, ARC], [PLUS, ARC], [PLUS, MID - 19]], { p: T.on(2, 2, 1.3, 2.5), width: 3, o: dim, tone: 'ink' });
      s.arrow([[BX + BW + 2, MID], [PLUS - 18, MID]], { p: T.on(2, 2, 0.5, 1.6), o: dim });
      s.arrow([[PLUS + 18, MID], [OX - 4, MID]], { p: T.on(2, 3, 0.4, 0.3), o: dim });
      // the block with its two layers
      s.box(BX, Y - 28, BW, H + 56, { fill: 'violet', radius: 8, lit: T.show([2, 0], [2, 1]) });
      [0, 1].forEach(i => s.box(BX + 9 + i * 76, Y - 4, 70, 42, { label: 'layer', size: 18, o: T.on(2, 0, 0.4, 0.5 + i * 0.3) }));
      s.text(BX + BW / 2, Y + H + 8, number < 0.5 ? 'self.layers' : nothing ? '× 0' : '× 0.1', { mono: number < 0.5, size: number < 0.5 ? 18 : 23, weight: number < 0.5 ? 400 : 600, o: Math.abs(number - 0.5) * 2 * Math.max(0.05, Math.abs(zero - 0.5) * 2) });
      s.box(X, Y, W, H, { fill: 'blue', label: number < 0.5 ? 'x' : '5', mono: number < 0.5, size: 26, weight: 600, o: enter });
      s.text((FORK + PLUS) / 2, ARC - 22, 'the shortcut', { size: 19, weight: 500, o: T.on(2, 2, 0.4, 2.9) * T.off(4, 0, 0.3) });
      s.sign(PLUS, MID, '+', { r: 17, size: 24, fill: t > trip.sum - 0.3 && t < trip.sum + 0.9 && back < 0.01 ? 'amber' : 'white', o: T.on(2, 2, 0.4, 3.2) });
      if (back < 0.01) s.box(OX, Y, OW, H, { fill: both ? 'green' : 'white', dash: !both, label: both ?? 'sum', size: both ? 26 : 19, weight: both ? 600 : 500, o: go(trip.sum, 0.4) * stay, lit: both ? go(trip.sum, 0.3) * (1 - go(trip.sum + 1, 0.4)) : 0 });

      // what travels on the two roads
      const chip = (path, p, label, { fill = 'blue', o = 1, w = 44 } = {}) => { if (p <= 0 || o < 0.01) return; const far = [0]; for (let i = 1; i < path.length; i++) far.push(far[i - 1] + Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])); const gone = p * far.at(-1), i = Math.max(1, far.findIndex(f => f >= gone - 1e-6)), q = (gone - far[i - 1]) / (far[i] - far[i - 1]), x = lerp(path[i - 1][0], path[i][0], q), y = lerp(path[i - 1][1], path[i][1], q); s.box(x - w / 2, y - 16, w, 32, { fill, label, size: 19, weight: 600, radius: 10, o }); };
      if (back < 0.99 && t > trip.start) {
        chip(THROUGH, go(trip.start, 0.7), one, { o: (1 - go(trip.start + 0.75, 0.2)) * stay }); chip(AROUND, go(trip.around, 1.3), one, { o: stay });
        if (two) chip(AFTER, go(trip.made, 0.6), two, { fill: 'violet', o: stay * go(trip.made, 0.15), w: 50 });
      }

      // the same thing as line 8 writes it, with the value under each part
      const line = T.on(2, 2, 0.4) * T.off(4, 0, 0.3), LY = 298, VY = 330, glow = from => go(from, 0.3) * (1 - go(from + 1.5, 0.4)) * line;
      s.text(79, LY, 'x', { mono: true, size: 22, weight: 600, o: line }); s.text(148, LY, '+', { mono: true, size: 22, o: line }); s.text(278, LY, 'self.layers(x)', { mono: true, size: 22, weight: 600, o: line });
      s.box(44, VY, 70, 50, { fill: 'blue', label: one, mono: !two, size: 25, weight: 600, o: line * go(trip.around, 0.4) * stay, lit: glow(trip.around) * stay });
      s.text(148, VY + 25, '+', { size: 25, o: line * go(Math.max(trip.made, trip.around), 0.4) * stay });
      s.box(178, VY, 200, 50, { fill: 'violet', label: two ?? 'what they make', size: two ? 25 : 19, weight: two ? 600 : 500, o: line * go(trip.made, 0.4) * stay, lit: glow(trip.made) * stay });
      s.text(409, VY + 25, '=', { size: 25, o: line * go(trip.sum, 0.4) * stay }); s.box(440, VY, 100, 50, { fill: 'green', label: both ?? 'the sum', size: both ? 25 : 19, weight: both ? 600 : 500, o: line * go(trip.sum, 0.4) * stay, lit: glow(trip.sum) * stay });

      // the blame, on its way back
      if (back > 0.01) {
        const b0 = at(4, 0, 0.4), low = MID + 72, coral = (path, start, seconds) => s.arrow(path, { tone: 'coral', width: 3, p: go(start, seconds) }), tag = (x, y, label, start, w = 48) => s.box(x - w / 2, y - 16, w, 32, { fill: 'coral', label, size: 20, weight: 600, radius: 10, o: go(start, 0.3) });
        s.box(OX, Y, OW, H, { fill: 'green', label: '5.5', size: 26, weight: 600, o: back });
        coral([[OX + OW / 2, Y + H + 3], [OX + OW / 2, low], [PLUS, low], [PLUS, MID + 20]], b0, 0.7); tag(460, low, '2', b0 + 0.3); s.text(460, low + 30, 'the blame', { size: 18, tone: 'coral', weight: 500, o: go(b0 + 0.3) });
        coral([[PLUS - 13, MID - 14], [PLUS - 13, ARC + 15], [FORK + 15, ARC + 15], [FORK + 15, MID - 8]], b0 + 1.9, 1.3); tag((FORK + PLUS) / 2, ARC + 15, '2', b0 + 2.5);
        coral([[PLUS - 18, MID + 10], [BX + BW + 3, MID + 10]], b0 + 1.9, 0.4); tag((PLUS + BX + BW) / 2 - 4, MID + 28, '2', b0 + 2.1, 36);
        coral([[BX - 3, MID + 10], [FORK + 10, MID + 10]], b0 + 3, 0.4); tag((BX + FORK) / 2 + 4, MID + 28, '0.2', b0 + 3.1);
        coral([[FORK, MID + 10], [X + W + 3, MID + 10]], b0 + 3.7, 0.3); tag(X + W / 2 + 2, Y + H + 26, '2.2', b0 + 3.8, 58); s.text(X + W / 2 + 4, Y + H + 58, '2 + 0.2', { size: 18, tone: 'coral', weight: 500, o: go(b0 + 4) });
      }
    });
    // the same without the shortcut
    const alone = T.on(4, 1, 0.4) * T.off(5, 0, 0.4);
    if (alone > 0.01) s.group({ o: alone }, () => {
      const y = 352, h = 52, m = y + h / 2;
      s.text(X, y - 26, 'without the shortcut', { size: 19, weight: 500, anchor: 'start' });
      s.box(X, y, W, h, { fill: 'blue', label: '5', size: 24, weight: 600 }); s.box(BX, y, BW, h, { fill: 'violet', label: '× 0.1', size: 23, weight: 600, radius: 8 }); s.box(OX, y, OW, h, { fill: 'green', label: '0.5', size: 24, weight: 600 });
      s.arrow([[OX - 3, m], [BX + BW + 3, m]], { tone: 'coral', width: 3, p: T.on(4, 1, 0.4, 0.5) }); s.box(388, m - 16, 44, 32, { fill: 'coral', label: '2', size: 20, weight: 600, radius: 10, o: T.on(4, 1, 0.3, 0.7) });
      s.arrow([[BX - 3, m], [X + W + 3, m]], { tone: 'coral', width: 3, p: T.on(4, 1, 0.5, 1.5) }); s.box(108, m - 16, 52, 32, { fill: 'coral', label: '0.2', size: 20, weight: 600, radius: 10, o: T.on(4, 1, 0.3, 1.8), lit: T.on(4, 1, 0.3, 1.8) });
    });

    // ---- the count once more, now with the third network
    const last = T.on(5, 2, 0.4);
    if (last > 0.01) s.group({ o: last }, () => [[8, '8 layers', 204], [32, '32 layers', 534], [32, '32 layers with shortcuts', 208]].forEach(([many, name, wrong], k) => {
      const y = 24 + k * 108, here = k < 2 ? 1 : go(at(5, 2, 0.3), 0.3), bar = k < 2 ? 1 : go(at(5, 2, 0.9), 0.9);
      s.text(24, y, name, { size: 20, weight: 600, anchor: 'start', o: here });
      for (let i = 0; i < many; i++) s.box(24 + i * 16, y + 24, 11, 30, { fill: 'violet', radius: 2, o: here });
      if (k === 2) for (let i = 0; i < 15; i++) s.raw(`<path d="M${24 + (2 * i + 1) * 16 - 2.5} ${y + 23}v-7h32v7" fill="none" stroke="#14204a" stroke-width="1.75" opacity="${go(at(5, 2, 0.4 + i * 0.03), 0.2).toFixed(2)}"/>`);
      s.raw(`<rect x="24" y="${y + 60}" width="${(wrong * 0.75 * bar).toFixed(1)}" height="28" rx="2" fill="${FILL.coral[0]}" stroke="#dc6f57" opacity="${k < 2 ? 1 : go(at(5, 2, 0.9), 0.1)}"/>`);
      s.text(34 + wrong * 0.75 * bar, y + 74, `${Math.round(wrong * bar)} wrong`, { size: 20, weight: 600, tone: 'coral', anchor: 'start', o: k < 2 ? 1 : go(at(5, 2, 0.9), 0.3) });
      if (k === 2) s.text(24, y + 112, 'as many weights, the same training', { size: 18, tone: 'soft', anchor: 'start', o: go(at(5, 2, 1.8)) * T.off(5, 3, 0.3) });
      if (k === 2) s.text(24, y + 112, 'each block: x + a change', { size: 21, weight: 600, anchor: 'start', o: T.on(5, 3, 0.4, 0.3) });
    }));
    s.text(24, 388, 'of 10,000 digits they have learned from,\nafter 60,000 digits of training', { size: 18, tone: 'soft', anchor: 'start', o: last });
  },
};
