import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// Everything here is real: the plain RNN of the post (start 0 of the run that reads 72% of the new names right), one character for each number.
// 0 to z is -1 to 1 for the notes and for weight times note, -3 to 3 for the table, and -0.5 to 0.5 for the weights of the last layer. "westerburg" is a name from the test, "westerbury" is made up.
const LETTERS = " '-abcdefghijklmnopqrstuvwxyz", NAME = 'westerburg', WIDE = 115;
// the notes after w, e, s, t, e, r, b, u, r and g, 115 numbers each, and the tenth note when the last letter is a y
const NOTES = 'gbdj7f93a29wq4ua5kg9nxtvov6c3cdu2eke7i6oj55gt6tox7kddh4k7q93wurwkdhk4xmq7dsnl5q5g1no86m5j6bhet4sgurlpsrs9ircga4sgdhc2w47i45d2mpofzm9xuwttzvc2dm1rctdhmxn62vm2zoy03keikm9a1hc5vnw8way6a1i3j5atyaao125avyodgc0no11z284ioej4owtwuhrit25qgvc2urg0926jdy7tphy5ilyk1huye5y7dbtm61gmi1g5luwwrt05tb37dz01hgdcbg1g851i6pry2sa12bqwv08v208q199s500254ee464ef3p1ly9y94dydro1w3mps9y22gt3uzsxn3lzjm3ik5pza2hs041ug2wcogbyjg38z1qwtopyygym62wz6ql1r870vxfem11d05505zfw73bufb5xpxc2ev3xuyvq1ro4n7a92wlooysdy5ggxzg7fvz1g8aa9vz02wyd32hz0ty6r8ua13tc5z2vhzuxczjyiv1qgya1i80bv7p9k2h0it10z760sy2j92j5pxlusp28tcz26kw58811r4q2y3dbbdayw1wvzu7ym2ex25168z1r2z4yxxj01ky683yq5wucntr8tr81p3tax4w101mwxg0f3y01i19mu50k9nuqb01vff0v2wzji804l3t2188dy74s13ol5kymkw8qxo473v3oz23by105xj0ztuj6yqskvyky3p08uy6z6fxzlbf37oxj2ut7b413579520zxy68ymqr5hfuiddw6qlxtw1j3jlr0ayttg4q1nrh0bezw50wy65s6k60a4r4l1a0zu9dh2kqzya8mz15v80ouikzjv8vw18k201e22wrre51910a11k8a1yhm5rbvyf3h0y03ox3x95xybyx218iy7o02zc9xz22kzzy593seov81qry4y6rwourr0dya7s4u7nul0zlx2uzz1v4zko6i120uzqe0u2z01e77wrc0ffsz7200hu1wytgzaqj15s7ua094qws0yd31v2nzmhaxmqcbc1w23z35jz121o65xtw3oxxrw2yyyct56zvszvdwfy6462grn6vxk1b2152r213yxt6wzkmu4vwq26qd2uiwy'.match(/.{115}/g);
const NOTE_Y = '820u2yo2z5vwx0y101x09zniha3x6wt5s20z63fp0230p1z3y7jevvu4zuggqr3zufz3witz387poyx4xzs1f4313w111vzo7yzp390uy90kgtcw9uz';
// the table: 30 rows of 16 numbers. Row 0 is the empty place, then come the signs of LETTERS
const TABLE = 'bbgfmlg6jajjioog96klj9eumcfisslecgikjeqnimdimpeacophfbniforz87shenoo8xfk7fefcpgnikcinfmjhs7ibeilq7km47ihlekmkdmch3hhnichdeteinmragellmuaghdcjaekkghojeijii6fagfjnchendjlhmhieeg9jf6eqipobdthjc8bbmlkhqeqgajmo9leohkmbod9npdljkcggtillmb8gcgpaon496hbqhnginmebjxjjedgncdggomhebpshkkj6ieakolf9fm9moibgekfapdpsfnhfgfnj8fbcjbaojgefellpmohephgl5odlzgjkdcota46metcpqnqkronohmeaghkkmjqlchmidf7gkghiprmjbhpozo8glnfbjj3ogpfqalmfisukm5thanccmosmjp8wmiimhjinjj9keojcfsfzbhnidrthtgol6hnkilg9maji9s0'.match(/.{16}/g);
// for each country its 115 weights, and the same times the last note
const COUNTRIES = ['Brazil', 'Britain', 'France', 'Germany', 'India', 'Italy', 'Japan', 'Poland', 'Spain', 'Turkey'];
const WEIGHTS = 'hlf8afhkltk95uebwiai89fahivcsjndkiabtpr2jchrjdcggtfbegpseomhg7mbayq6lnk9wjjqppns7gjkhuurwhmshcn9re9qkjmkaeekeoaobik7addko76ob8esgo9bamyjpeoq5eght88ofkp5cjv5d21fkjru6cckf7aukllewkenginleuqgqqii5ffgdopm97ei5nggqi3e8qh85lm8ohkhe7mcrjcjlajnj0hullr9irs6gaqn6shoqqkmgqekiqjmeniw6jsmjgzffnjgomldng6s5ulfikpakkjjcoedjsopmi7eaqmdaccpofrkk7berakhgflrhjltpla7maef5aj8rt9nldjl9mofmlz96aj2blcum8dajn09sgdco9cgogbj7wdxad67eqmrqfgol7er7beffjnm8ike9fd9cirdf9romvrfbvqhfcihhrmsn86mk9lsofgejpdaklwnlgm7dgpcdf8msf5celonkanfbct5betmooicqtftskc8ldihpj9rf8mdi8ifrhktpq9flthjlk69d3brsidgafcan5t7m9pqki8lrijfcnfdrdmjkalgif9tgkmokp9lwdnofmkenldgkfp7qgd68ojakg9efmidldicgl69gcskjndemaacapfmjmqf9ogkcpnnfpknfjlfjmafgb67zrr4jioeng8jizzsfeciot5bfstans4derib95ydr9lqc96ss1kfauk3jipmoq6e9imeam1mfclo3dc0lsqnvxaiehsbfeko0qbtg7q4z795j9gafhpjr2hoi2cfqobqn1jiqpoxqsf6t8smkd9vdjhcfreoirgiki8et7d9j9i0euumnpf55adef3qumqgheeeldfit2hlp9jxet8ovfhgawstknahgsb2lnoifggaq9l6bghceckfaf6dffideoekmnmfgmnoldnmo3hfkfjcsmvjl7j6dd8famaingkeasdagaunodmbdfgcaeqfnkfskogggcjqgfjjcdq8hbkieilrnhyzpbtha8h8gejbifnhkj5dfakk7fn9fjigbllglkmimqmdltgf69lorfrkagho7qclrkf7gj3duri7k9af6ab5s09zcng3ie3ide6xqftryg3'.match(/.{115}/g);
const FOR_G = 'igifkhighdieebgichfigehiihjgghhkjhkedfiahkijhjfhhdhfghldgkjihlgefnmdhkhedhhdhkiedhigiccebhfcifkfegeiiigifhjhhhlkhijhljghkkngkfgliljkljailhhgchhifjmkihlnjionkpfihilnmhfjhdloijhgchgjhhkhggliefhiehihgiehlmjhefiimidjelhgdgjdjihhimjhlihhgfhkhsidijklhgdnhljkghiljkhhiegghmhghkhbniegihpjhkihkgjfkieemojhhigfhjhhjfigieklihjjleggkkklkhejjhhgefihiiigiiimlilljkgiojhfmlmkhjhjlilhhhqgfjhkljkckljhifpmkijfkekhlhgimogpjgmlgljmlihhjljfmihhiikimhgjkjglkimghkmlijlifnjiigiihijnimmjhfhcgihgiefihgnfihiijhjgiijfmjnfjgikglfhkjndfjkkljikmnhglhjdjgihgiimilgkhfiilhicgeliglihgjcfjceijijhfhkkjjceielihhfglhhikjhgdfhhgfghihifhijghgmjbkkfiijjfghiggkdehgcfkhejhjgigigifiihhckijdhiijgjhlileigigdielhhfliihfikhhghhgfhhehnbkfdhhgjjhfhhfadgjhiihkfhkgjhccjjmhkhbakdggeffddjaihecjbihkgfldgdihgikngikhjfjf9idgfbclijidfhghk9ihmielealfjhfhfhhehkmhghlkhljllhohiejljhfhgkjghhglcfhihgdjfheiiiimhndgehdi7ildglkhbcigigmedfhhhiggijiicniielhogmlkohhhknmkgggiilhcjiehhihjdjgffhifikgglhchiiihhgihgkfihgfijkffjmigihhhmkligdicigliejfhkijieejkiilifgkhkiikkjkifghmifhhhhiehhihjhgmhhiihhgkghe7gklhfmhjijikhgiihiggijhhdjfdjhihkgghggkijeifjlhjcejgkiejfhhkjlijehiniifjmminhllimfknd9eojkhhignighnckiclihb'.match(/.{115}/g);
const SCORE_G = [-6.42, 3.34, 2.71, 9.06, 1.19, -3.18, -7.53, 0.70, -0.49, 0.61], SHARE_G = [0, 0.003, 0.002, 0.994, 0, 0, 0, 0, 0, 0];
const SHARE_Y = [0, 0.645, 0.091, 0.16, 0.006, 0, 0, 0.091, 0, 0.006];

const r2 = value => String(Math.round(value * 100) / 100), hex = rgb => `#${rgb.map(v => Math.round(v).toString(16).padStart(2, '0')).join('')}`;
const ramp = (light, dark, steps = 9) => Array.from({ length: steps }, (_, i) => hex(light.map((v, k) => lerp(v, dark[k], (i / (steps - 1)) ** 1.15))));
const VIOLET = ramp([245, 242, 255], [86, 58, 196]), BLUE = ramp([236, 241, 255], [56, 92, 226]), GREEN = ramp([244, 247, 250], [22, 138, 114]), RED = ramp([244, 247, 250], [222, 88, 62]);
const value = sign => parseInt(sign, 36) / 35;                                                    // 0 to 1
const plain = colours => sign => colours[Math.round(value(sign) * (colours.length - 1))];
const votes = sign => { const v = value(sign) * 2 - 1, strong = Math.min(8, Math.round(Math.abs(v) / 0.36 * 8)); return (v >= 0 ? GREEN : RED)[strong]; };
/** A row of numbers as coloured stripes. `part` uncovers it from the left. */
function strip(s, x, y, wide, high, signs, paint, { o = 1, part = 1, line = '#8369e0', lit = 0, strong = '#14204a' } = {}) {
  if (o < 0.01 || part < 0.005) return;
  const paths = {}, some = Math.round(signs.length * part);
  for (let i = 0; i < some; i++) (paths[paint(signs[i])] ??= []).push(`M${r2(x + i * wide)} ${r2(y)}h${r2(wide + 0.12)}v${r2(high)}h${r2(-wide - 0.12)}z`);
  s.raw(`<g opacity="${r2(o)}">${Object.entries(paths).map(([colour, d]) => `<path d="${d.join('')}" fill="${colour}"/>`).join('')}<rect x="${r2(x)}" y="${r2(y)}" width="${r2(wide * some)}" height="${r2(high)}" fill="none" stroke="${lit > 0.01 ? strong : line}" stroke-width="${r2(1 + 1.8 * lit)}"/></g>`);
}
const arc = (s, x, y0, y1, bend, p, o) => { const points = Array.from({ length: 13 }, (_, i) => { const a = (i / 12) * Math.PI; return [x + bend * Math.sin(a), lerp(y0, y1, (1 - Math.cos(a)) / 2)]; }); s.arrow(points, { p, o, tone: 'violet', width: 2.5 }); };

export default {
  title: 'Many letters in, one country out',
  alt: 'A reader gets the name westerburg letter by letter. Each letter takes its row of 16 numbers from a table. The RNN writes a note of 115 numbers after each letter, drawn as a row of coloured stripes, and each new note is made from the letter and the note before. Only the tenth note goes into the last layer, which gives ten scores. Germany wins with a share of 99 percent. When the last letter is changed to y, the first nine notes stay the same, the tenth is new, and the answer is Britain with 65 percent.',
  code: `class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(30, 16)
        self.rnn = nn.RNN(
            16, 115, batch_first=True)
        self.out = nn.Linear(115, 10)

    def forward(self, x):
        x = self.table(x)
        notes, last = self.rnn(x)
        return self.out(last[-1])`,
  steps: [
    { name: 'The question', rest: 0.3, lines: [[1], [9]], say: 'Which country is the town of westerburg in? | This model has never seen the name. All it gets is ten letters.' },
    { name: 'Letters to numbers', rest: 0.6, lines: [[4], [10], [10]], say: 'It has a table with 16 numbers for every letter. | The w takes its row, | and so do the others.' },
    { name: 'A note grows', rest: 0.6, lines: [[5, 6], [11], [11], [11]], say: 'Then the RNN keeps a note, 115 numbers long. | It reads the w, and writes the first note. | It reads the e together with that note, and writes the next one. | And so on, down to the g.' },
    { name: 'Only the last note', rest: 0.3, lines: [[12], [7, 12], [7, 12], [7, 12]], say: 'Only the last note goes on. Every letter has left something in it. | The last layer has 115 weights for each country. | Times the note, green speaks for the country, and red against it. | Added up, Germany gets the highest score, and a share of 99 percent.' },
    { name: 'One other letter', rest: 0, lines: [[10], [11], [12], [10], [11], [12]], say: 'Now we change one letter, the g into a y. | The first nine notes stay as they were. Only the last one is new. | And the answer is Britain. | Many letters go in, | one note comes out, | and the answer is read from that note.' },
  ],
  poster: [3, 3],
  stage(s, T) {
    const X = 116, W = 3.24, RIGHT = X + WIDE * W;                                   // the stripes of the notes, 115 of them
    const RX = 58, RW = 2.6;                                                         // the 16 numbers of a letter
    const back = T.on(4, 0, 0.8), away = T.on(3, 1, 0.7) * (1 - back);          // the roll makes room for the last layer, and comes back
    const roll = 1 - away, Y0 = 46, pitch = lerp(37, 28, back), high = lerp(29, 23, back), rowY = k => Y0 + k * pitch;

    // ---- the question: a name, and ten countries
    const first = T.off(1, 0, 0.5), spread = T.on(1, 0, 0.8, 0.1);
    s.text(280, 40, 'Which country?', { size: 24, weight: 600, o: first });
    COUNTRIES.forEach((name, i) => s.box(24 + (i % 5) * 103, 250 + Math.floor(i / 5) * 62, 100, 46, { fill: 'white', label: name, size: 19, o: first * T.on(0, 0, 0.5, 1 + i * 0.06) }));

    // ---- the letters: a word first, then a column
    const when = k => (k === 0 ? [2, 1, 0.2] : k === 1 ? [2, 2, 0.2] : [2, 3, 0.1 + (k - 2) * 0.23]), on = (k, seconds, late = 0) => T.on(when(k)[0], when(k)[1], seconds, when(k)[2] + late);
    let now = -1; for (let k = 0; k < 10; k++) if (on(k, 0.01) > 0) now = k;
    const swap = T.on(4, 0, 0.5, 1.6);                                               // g becomes y
    [...NAME].forEach((letter, k) => {
      const x = lerp(43 + k * 48, 20, spread), y = lerp(122, rowY(k), spread), w = lerp(42, 28, spread), h = lerp(46, high, spread), o = T.on(0, 0, 0.3, 0.1) * roll;
      const working = now === k && T.off(3, 0) > 0.5 || (k === 9 && T.on(4, 0, 0.3, 1.2) > 0.5 && T.off(4, 2) > 0.5);
      const taken = k === 0 ? T.show([1, 1], [1, 2]) : 0;
      if (k < 9 || swap < 0.5) s.box(x, y, w, h, { fill: working || taken > 0.5 ? 'amber' : 'blue', label: letter, mono: true, size: lerp(26, 19, spread), weight: 600, o });
      else s.box(x, y, w, h, { fill: working ? 'amber' : 'blue', label: 'y', mono: true, size: 19, weight: 600, o });
    });

    // ---- the table, and the rows that are taken from it
    const table = T.on(1, 0, 0.6, 0.6) * T.off(2, 0, 0.5), TX = 330, TW = 7.4, TH = 11.6, TY = 56, index = letter => LETTERS.indexOf(letter) + 1;
    if (table > 0.01) {
      s.text(TX + 8 * TW, 30, 'self.table', { mono: true, size: 19, weight: 600, o: table });
      TABLE.forEach((row, i) => strip(s, TX, TY + i * TH, TW, TH, row, plain(BLUE), { o: table, line: '#c9d5f8', part: T.on(1, 0, 0.5, 0.6 + i * 0.025) }));
      s.raw(`<rect x="${TX}" y="${TY}" width="${r2(16 * TW)}" height="${r2(30 * TH)}" fill="none" stroke="${FILL.blue[1]}" stroke-width="1.25" opacity="${r2(table)}"/>`);
      s.text(TX + 8 * TW, TY + 30 * TH + 20, '16 numbers', { size: 18, tone: 'soft', o: table });
      s.text(TX + 16 * TW + 14, TY + 15 * TH - 12, '30 rows:', { size: 18, tone: 'soft', anchor: 'start', o: table }); s.text(TX + 16 * TW + 14, TY + 15 * TH + 12, '26 letters', { size: 18, tone: 'soft', anchor: 'start', o: table }); s.text(TX + 16 * TW + 14, TY + 15 * TH + 36, 'and 4 more', { size: 18, tone: 'soft', anchor: 'start', o: table });
      s.text(TX - 12, TY + 4.5 * TH, 'a', { mono: true, size: 18, tone: 'soft', anchor: 'end', o: table }); s.text(TX - 12, TY + 29.5 * TH + 1, 'z', { mono: true, size: 18, tone: 'soft', anchor: 'end', o: table });
      [...NAME].forEach((letter, k) => {
        const at = k === 0 ? T.show([1, 1], [1, 2]) : T.on(1, 2, 0.1, (k - 1) * 0.08) * T.off(1, 2, 0.3, 0.25 + (k - 1) * 0.08), y = TY + index(letter) * TH;
        s.raw(`<rect x="${TX - 2}" y="${r2(y - 1.5)}" width="${r2(16 * TW + 4)}" height="${r2(TH + 3)}" fill="none" stroke="${FILL.amber[1]}" stroke-width="3" opacity="${r2(at * table)}"/>`);
        if (k === 0) s.text(TX - 12, y + TH / 2 - 3, 'w', { mono: true, size: 20, weight: 700, tone: 'amber', anchor: 'end', o: at * table });
      });
    }
    [...NAME].forEach((letter, k) => {
      const p = k === 0 ? T.on(1, 1, 0.9, 0.5) : T.on(1, 2, 0.55, 0.05 + (k - 1) * 0.08), code = TABLE[index(k === 9 && swap > 0.5 ? 'y' : letter)];
      if (p > 0) strip(s, lerp(TX, RX, p), lerp(TY + index(letter) * TH, rowY(k), p), lerp(TW, RW, p), lerp(TH, high, p), code, plain(BLUE), { o: roll, line: FILL.blue[1] });
    });

    // ---- the notes, one row for each letter
    const heads = T.on(2, 0, 0.4) * roll;
    s.text(X + 57 * W, 25, 'the note after each letter: 115 numbers', { size: 18, tone: 'soft', o: heads });
    NOTES.forEach((note, k) => {
      const empty = T.on(2, 0, 0.4, 0.3 + k * 0.04) * roll, y = rowY(k);
      if (empty > 0.01) s.raw(`<rect x="${X}" y="${r2(y)}" width="${r2(WIDE * W)}" height="${r2(high)}" fill="#fafbff" stroke="#d3dbf2" opacity="${r2(empty)}"/>`);
      const quick = k > 1, grow = on(k, quick ? 0.2 : 0.7, quick ? 0.06 : k ? 1.1 : 0.5), last = k === 9;
      if (last && away > 0.01) return;                                                // it is drawn below, on its way
      const fresh = last ? T.on(4, 1, 0.8, 1.7) : 0, lit = Math.max(now === k && (last || T.off(3, 0) > 0.5) && !back ? grow : 0, last ? Math.max(T.on(4, 1, 0.3, 1.5) * T.off(4, 2, 0.4, 0.8), T.on(4, 4, 0.3)) : 0);
      const calm = last ? 1 : back ? lerp(1, 0.42, T.on(4, 1, 0.5)) : lerp(1, 0.5, T.on(3, 0, 0.5));
      if (fresh < 1) strip(s, X, y, W, high, note, plain(VIOLET), { o: roll * calm, part: grow, lit });
      if (fresh > 0) strip(s, X, y, W, high, NOTE_Y, plain(VIOLET), { o: roll, part: fresh, lit });
      // what the new note is made of: the letter at the left, the old note above
      const works = on(k, 0.2) * (quick ? 1 - on(k, 0.2, 0.4) : k ? T.off(2, 3, 0.3) : T.off(2, 2, 0.3)), chain = k ? T.on(3, 0, 0.25, 1.7 + k * 0.16) * T.off(3, 1, 0.3) : 0;
      if (k) arc(s, RIGHT + 5, rowY(k - 1) + high / 2, y + high / 2, 24, chain || on(k, quick ? 0.15 : 0.6, 0.05), Math.max(chain, works * T.off(3, 0)));
      s.arrow([[RX + 16 * RW + 2, y + high / 2], [X - 3, y + high / 2]], { p: on(k, 0.25), o: works, width: 2.5, tone: 'blue' });
    });
    s.text(RIGHT + 36, rowY(1) - 11, 'old', { size: 17, tone: 'violet', anchor: 'start', o: T.show([2, 2], [2, 3]) }); s.text(RIGHT + 36, rowY(1) + 9, 'note', { size: 17, tone: 'violet', anchor: 'start', o: T.show([2, 2], [2, 3]) });

    // ---- the last layer: ten countries, 115 weights each
    if (away > 0.01) {
      const CY = 104, CP = 33, CH = 25, p = T.on(3, 1, 0.8), y = lerp(rowY(9), 46, p), done = T.on(3, 3, 0.5, 0.2);
      strip(s, X, y, W, lerp(high, 30, p), NOTES[9], plain(VIOLET), { o: 1 - back, lit: 1 });
      s.text(X + 57 * W - 6, 25, 'last[-1]', { mono: true, size: 19, weight: 600, anchor: 'end', o: away }); s.text(X + 57 * W + 6, 25, 'the note after the g', { size: 18, tone: 'soft', anchor: 'start', o: away });
      COUNTRIES.forEach((name, i) => {
        const yy = CY + i * CP, there = T.on(3, 1, 0.4, 0.7 + i * 0.06) * away, sum = T.on(3, 2, 1.1, 0.3 + i * 0.16), best = i === 3;
        s.text(X - 10, yy + CH / 2, name, { size: 18, weight: best && done > 0.5 ? 700 : 500, anchor: 'end', o: there * (best ? 1 : lerp(1, 0.5, done)) });
        if (there > 0.01) s.raw(`<rect x="${X}" y="${r2(yy)}" width="${r2(WIDE * W)}" height="${CH}" fill="#fafbff" stroke="#d3dbf2" opacity="${r2(there)}"/>`);
        strip(s, X, yy, W, CH, WEIGHTS[i], plain(VIOLET), { o: there * T.off(3, 3, 0.3), part: T.on(3, 1, 0.7, 0.9 + i * 0.08) });
        strip(s, X, yy, W, CH, FOR_G[i], votes, { o: there * (best ? 1 : lerp(1, 0.4, done)), part: sum, line: '#aab6d8', lit: best ? done : 0, strong: FILL.green[1] });
        const says = T.on(3, 3, 0.4, 1.7);
        s.text(RIGHT + 57, yy + CH / 2, SCORE_G[i].toFixed(1).replace('-', '−'), { size: 18, weight: best ? 700 : 400, anchor: 'end', o: T.on(3, 2, 0.3, 1.2 + i * 0.16) * away * (1 - says) });
        s.text(RIGHT + 57, yy + CH / 2, `${Math.round(SHARE_G[i] * 100)}%`, { size: best ? 21 : 18, weight: best ? 700 : 400, tone: best ? 'green' : 'soft', anchor: 'end', o: says * away });
      });
      s.text(RIGHT + 57, 80, 'share', { size: 17, tone: 'soft', anchor: 'end', o: T.on(3, 3, 0.4, 1.7) * away }); s.text(RIGHT + 57, 80, 'score', { size: 17, tone: 'soft', anchor: 'end', o: T.on(3, 2, 0.3, 1.1) * away * T.off(3, 3, 0.3, 1.6) });
    }

    s.text(X + 57 * W, 427, 'the darker, the bigger', { size: 17, tone: 'soft', o: T.on(2, 0, 0.4, 1) * T.off(3, 1, 0.3) });
    const same = T.on(4, 1, 0.5, 0.2);
    s.line([[RIGHT + 6, rowY(0) + 2], [RIGHT + 14, rowY(0) + 2], [RIGHT + 14, rowY(8) + high - 2], [RIGHT + 6, rowY(8) + high - 2]], { o: same }); s.text(RIGHT + 21, (rowY(0) + rowY(8) + high) / 2, 'same', { size: 18, tone: 'soft', anchor: 'start', o: same });
    s.text(RIGHT + 8, rowY(9) + high / 2, 'new', { size: 18, weight: 600, anchor: 'start', o: T.on(4, 1, 0.4, 2) });

    // ---- the two answers, side by side
    const answer = (y, end, country, share, tone, o) => {
      if (o < 0.01) return;
      s.text(20, y, 'westerbur', { mono: true, size: 21, weight: 500, anchor: 'start', o }); s.text(20 + 9 * 12.6, y, end, { mono: true, size: 21, weight: 700, anchor: 'start', tone, o });
      s.arrow([[162, y], [196, y]], { o });
      s.text(208, y, country, { size: 21, weight: 700, anchor: 'start', tone, o });
      s.bar(314, y - 11, 172, 22, share, { fill: 'green', o }); s.text(540, y, `${Math.round(share * 100)}%`, { size: 20, weight: 600, anchor: 'end', o });
    };
    answer(352, 'g', 'Germany', SHARE_G[3], 'green', T.on(4, 0, 0.5, 0.9) * lerp(1, 0.35, T.on(4, 3, 0.4)));
    answer(396, 'y', 'Britain', SHARE_Y[1], 'green', T.on(4, 2, 0.4, 0.3));

    // ---- the way once more: the letters, the last note, the answer
    const letters = T.on(4, 3, 0.3), read = T.on(4, 5, 0.5, 0.2);
    s.box(16, rowY(0) - 4, 36, rowY(9) + high - rowY(0) + 8, { fill: 'none', lit: letters, o: letters });
    s.arrow([[540, rowY(9) + high / 2], [552, rowY(9) + high / 2], [552, 376]], { p: read, tone: 'ink', width: 3 });
    s.box(201, 379, 352, 34, { fill: 'none', lit: T.on(4, 5, 0.3, 0.6), o: T.on(4, 5, 0.3, 0.6) });
  },
};
