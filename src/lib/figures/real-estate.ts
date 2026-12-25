import { measure, type Drawing, type Fill } from './kit.ts';

// The drawings of the post on drafting property appraisals and newsletters with Claude 3.
// Violet is what we give, amber is Claude, green is what it writes, coral is what it made up.

export const three: Drawing = {
  alt: 'Three functions, one call to Claude 3 Opus each. summarize_text() sends a description to Claude as a property appraiser and gets an appraisal. appraise_property() sends a description and photos to the same appraiser and gets an appraisal. create_event_newsletter() sends an event and its properties to Claude as a marketing assistant and gets a newsletter.',
  draw(s) {
    const rows: [name: string, give: string, role: string, back: string][] = [
      ['summarize_text()', 'a description', 'a property appraiser', 'an appraisal'],
      ['appraise_property()', 'a description\nand photos', 'a property appraiser', 'an appraisal'],
      ['create_event_newsletter()', 'an event and\nits properties', 'a marketing assistant', 'a newsletter'],
    ];
    const h = 50, side = s.pick(152, 0), w = 232;
    let y = 8;
    rows.forEach(([name, give, role, back], i) => {
      s.text(0, y, name, { anchor: 'start', size: 13, mono: true });
      y += 16;
      if (s.narrow) {
        const [a, b, c] = [94, 80, 90], gap = 24, tall = 58, mid = y + tall / 2;
        s.box(0, y, a, tall, { fill: 'violet', label: give, size: 13 });
        s.arrow([[a + 5, mid], [a + gap - 5, mid]]);
        s.box(a + gap, y, b, tall, { fill: 'amber', label: 'Claude', sub: role.replace(/^a /, '').replace(' ', '\n'), size: 13 });
        s.arrow([[a + gap + b + 5, mid], [s.W - c - 5, mid]]);
        s.box(s.W - c, y, c, tall, { fill: 'green', label: back, size: 13 });
        y += tall + (i < 2 ? 32 : 2);
        return;
      }
      const x = (s.W - w) / 2, mid = y + h / 2;
      s.box(0, y, side, h, { fill: 'violet', label: give });
      s.arrow([[side + 6, mid], [x - 6, mid]]);
      s.box(x, y, w, h, { fill: 'amber', label: 'Claude 3 Opus', sub: `as ${role}` });
      s.arrow([[x + w + 6, mid], [s.W - side - 6, mid]]);
      s.box(s.W - side, y, side, h, { fill: 'green', label: back });
      y += h + (i < 2 ? 32 : 2);
    });
    return y;
  },
};

export const sources: Drawing = {
  alt: 'Parts of the first draft in the order they appear. From our description: constructed in 2015; 4 bedrooms, 2 bathrooms; a landscaped garden, a patio and a single-car garage. Made up: a train station within a 10-minute walk; brick and rendered finishes; an en-suite bathroom and built-in wardrobes; a 190 square metre house on a 580 square metre lot. Placeholders: address, price, month and year of a sale; the estimated value.',
  draw(s) {
    const kinds: Record<string, Fill> = { ours: 'violet', made: 'coral', open: 'white' };
    const rows: [part: string, kind: string, quote: string][] = [
      ['The property', 'ours', '“Constructed in 2015 … 4 bedrooms, 2 bathrooms”'],
      ['', 'ours', '“landscaped garden, a patio, and a single-car garage”'],
      ['Transport', 'made', '“train station is located within a 10-minute walk”'],
      ['Features', 'made', '“a combination of brick and rendered finishes”'],
      ['', 'made', '“a private en-suite bathroom and built-in wardrobes”'],
      ['Similar sales', 'open', '“[Address], sold for $[X] in [Month, Year]”'],
      ['', 'made', '“190 sq. m. house on a 580 sq. m. lot”'],
      ['Conclusion', 'open', '“between $[A] and $[B]”'],
    ];
    const names: [string, string][] = [['ours', 'in our description'], ['made', 'made up by Claude'], ['open', 'a placeholder, as we asked']];
    const left = s.pick(120, 0), h = 32;
    let y = 0;
    names.forEach(([kind, name], i) => {
      const x = s.pick([0, 178, 356][i], 0), at = 8 + s.pick(0, i * 21);
      s.box(x, at - 6, 12, 12, { fill: kinds[kind], dash: kind === 'open', radius: 1 });
      s.text(x + 20, at, name, { anchor: 'start', size: 13 });
    });
    y = s.pick(34, 76);
    for (const [part, kind, quote] of rows) {
      if (part) {
        if (s.narrow) { s.text(0, y + 6, part, { anchor: 'start', size: 13, weight: 600 }); y += 20; }
        else { if (y > 40) { s.rule(y + 1); y += 9; } s.text(0, y + h / 2, part, { anchor: 'start', size: 13.5, weight: 600 }); }
      }
      const two = measure(quote, 13) > s.W - left - 22, tall = two ? 46 : h;
      s.box(left, y, s.W - left, tall, { fill: kinds[kind], dash: kind === 'open' });
      s.text(left + 12, y + tall / 2 - (two ? 8.5 : 0), quote, { anchor: 'start', size: 13, wrap: s.W - left - 22 });
      y += tall + 6;
      const next = rows[rows.findIndex(row => row[2] === quote) + 1];
      if (next?.[0] && s.narrow) y += 8;
      if (next?.[0] && !s.narrow) y += 2;
    }
    return y - 4;
  },
};

export const message: Drawing = {
  alt: 'The message for the second appraisal is a list of five blocks: a text with the instructions and the description, the text “Image 1:”, the front photo, the text “Image 2:”, the side photo. Each photo is a .webp file that is saved as PNG and written out as base64 text first. The whole list goes to Claude 3 Opus.',
  draw(s) {
    const blocks: [type: string, what: string][] = [['text', 'instructions, description'], ['text', '“Image 1:”'], ['image', 'PNG as base64'], ['text', '“Image 2:”'], ['image', 'PNG as base64']];
    const h = 42, gap = 8, top = 26, line = (i: number) => top + i * (h + gap);
    const w1 = s.pick(150, 116), x2 = s.pick(232, 154), w2 = s.pick(270, s.W - 154), bottom = line(4) + h;
    s.text(0, 8, 'We have', { anchor: 'start', weight: 600 });
    s.text(x2, 8, s.pick('The content list', 'content'), { anchor: 'start', weight: 600 });
    ([['a description', 0], ['front_view.webp', 2], ['side_view.webp', 4]] as [string, number][]).forEach(([name, at]) => {
      s.box(0, line(at), w1, h, { fill: 'violet', label: name, size: s.pick(14, 13) });
      s.arrow([[w1 + 6, line(at) + h / 2], [x2 - 6, line(at) + h / 2]]);
    });
    blocks.forEach(([type, what], i) => {
      const y = line(i), photo = type === 'image';
      s.box(x2, y, w2, h, { fill: photo || !i ? 'violet' : 'white' });
      if (s.narrow) {
        s.text(x2 + 10, y + h / 2 - 8.5, type, { anchor: 'start', size: 12, tone: 'soft' });
        s.text(x2 + 10, y + h / 2 + 8, i ? what : 'the description', { anchor: 'start', size: 13, weight: 500 });
      } else {
        s.text(x2 + 12, y + h / 2, type, { anchor: 'start', size: 13, tone: 'soft' });
        s.text(x2 + 66, y + h / 2, what, { anchor: 'start', weight: 500 });
      }
    });
    if (s.narrow) {
      s.arrow([[x2 + w2 / 2, bottom + 6], [x2 + w2 / 2, bottom + 24]]);
      s.box(x2, bottom + 30, w2, 40, { fill: 'amber', label: 'Claude 3 Opus' });
      return bottom + 72;
    }
    const x3 = s.W - 112;
    s.arrow([[x2 + w2 + 6, (top + bottom) / 2], [x3 - 6, (top + bottom) / 2]]);
    s.box(x3, top, 112, bottom - top, { fill: 'amber', label: 'Claude 3\nOpus' });
    return bottom + 2;
  },
};

export const app: Drawing = {
  alt: 'The app’s page for an appraisal with images, from top to bottom, with the call that draws each part: the title with st.title, the choice of three projects with st.radio, a box for the description with st.text_area, an upload field for photos with st.file_uploader, the button Generate Appraisal with st.button, and the finished draft with st.markdown. The button calls appraise_property().',
  draw(s) {
    const page = s.pick(410, s.W), pad = 16, inner = page - 2 * pad, x2 = page + 34;
    const code = (y: number, call: string) => {
      if (s.narrow) return;
      s.line([[page + 6, y], [x2 - 8, y]], { dash: true });
      s.text(x2, y, call, { anchor: 'start', size: 13, mono: true });
    };
    const head = (y: number, label: string, call: string) => {
      s.text(pad, y, label, { anchor: 'start', size: 12.5, tone: 'soft' });
      if (s.narrow) s.text(page - pad, y, call, { anchor: 'end', size: 12, mono: true });
    };
    const height = s.pick(388, 406);
    s.box(0, 1, page, height);
    let y = 24;
    s.text(pad, y, s.pick('Property Appraisal and Newsletter Generator', 'Property Appraisal and\nNewsletter Generator'), { anchor: 'start', weight: 600, size: 14 });
    if (s.narrow) s.text(page - pad, y + 18, 'st.title', { anchor: 'end', size: 12, mono: true });
    code(y, 'st.title');
    y += s.pick(32, 46);
    head(y, 'Select a project', 'st.radio');
    ['Property Appraisal', 'Property Appraisal with Images', 'Event Newsletter'].forEach((name, i) => {
      const at = y + 22 + i * 21;
      s.dot(pad + 6, at, 6, 'white');
      if (i === 1) s.dot(pad + 6, at, 3, 'deep');
      s.text(pad + 20, at, name, { anchor: 'start', size: 13 });
    });
    code(y + 43, 'st.radio');
    y += 94;
    head(y, 'Enter property description', 'st.text_area');
    s.box(pad, y + 12, inner, 40, { fill: 'violet', label: s.pick('This property is a residential home …', 'This property is a … home'), size: 13, weight: 400, align: 'start' });
    code(y + 32, 'st.text_area');
    y += 74;
    head(y, 'Upload property images', 'st.file_uploader');
    s.box(pad, y + 12, inner, 34, { fill: 'violet', label: 'front.png, side.png', size: 13, weight: 400, align: 'start' });
    code(y + 29, 'st.file_uploader');
    y += 64;
    s.box(pad, y, 152, 32, { fill: 'amber', label: 'Generate Appraisal', size: 13 });
    if (s.narrow) s.text(page - pad, y + 16, 'st.button', { anchor: 'end', size: 12, mono: true });
    else {
      code(y + 16, 'st.button');
      s.text(x2, y + 34, 'runs appraise_property()', { anchor: 'start', size: 13, tone: 'soft' });
    }
    y += 44;
    s.box(pad, y, inner, 40, { fill: 'green', label: s.pick('Property Appraisal Report …', 'Appraisal Report …'), size: 13, weight: 400, align: 'start' });
    if (s.narrow) s.text(page - pad - 10, y + 20, 'st.markdown', { anchor: 'end', size: 12, mono: true });
    code(y + 20, 'st.markdown');
    return height + 3;
  },
};
