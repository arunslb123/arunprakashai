import type { Drawing, Sheet } from './kit.ts';

// The drawings of "Data Science Meets the Marvel Cinematic Universe". Violet is the prompt, amber the report.

type Row = [label: string, wide: string, narrow: string];
const ASKED: Row[] = [
  ['10 to 15 film scenes', 'in a table, with quote and principle', 'in a table, with\nquote and principle'],
  ['Data science links', 'one more column in that table', 'one more column\nin that table'],
  ['Evidence', 'studies, with sample size and findings', 'studies, with their\nsample size'],
  ['A conclusion', 'with practical advice for teams', 'with practical\nadvice for teams'],
  ['Sources', '“academic or industry-based”', '“academic or\nindustry-based”'],
];
const REPORT: Row[] = [
  ['1. Introduction', 'not in the prompt', 'not in the\nprompt'],
  ['2. Key moments', '11 scenes, with the extra column', '11 scenes, with\nthe extra column'],
  ['3. Evidence', 'teamwork, ethics, creativity', 'teamwork, ethics,\ncreativity'],
  ['4. Conclusion', 'advice for each of three values', 'advice for each\nof three values'],
  ['5. References', '11 sources and 10 films', '11 sources and\n10 films'],
];

export const prompt: Drawing = {
  alt: 'The five things the prompt asks for and the sections of the report that answer them. Scenes and data science links both land in section 2, evidence in section 3, the conclusion in section 4 and the sources in section 5. Section 1, the introduction, was not in the prompt.',
  draw(s) {
    const w = s.pick(272, 142), h = s.pick(50, 66), step = h + 12, top = 26, right = s.W - w;
    const y = (i: number) => top + i * step, middle = (i: number) => y(i) + h / 2;
    s.text(0, 8, s.pick('What the prompt asks for', 'The prompt asks for'), { size: 13.5, weight: 600, anchor: 'start' });
    s.text(right, 8, s.pick('What the report has', 'The report has'), { size: 13.5, weight: 600, anchor: 'start' });
    ASKED.forEach(([label, wide, narrow], i) => s.box(0, y(i), w, h, { fill: 'violet', label, sub: s.pick(wide, narrow) }));
    REPORT.forEach(([label, wide, narrow], i) => s.box(right, y(i), w, h, { fill: i ? 'amber' : 'white', dash: !i, label, sub: s.pick(wide, narrow) }));
    for (let i = 1; i < 5; i++) s.arrow([[w + 5, middle(i)], [right - 6, middle(i)]]);
    const turn = (w + right) / 2 - s.pick(8, 2);
    s.line([[w + 5, middle(0)], [turn, middle(0)], [turn, middle(1)]]);
    return y(4) + h + 2;
  },
};

type Scene = [film: string, words: string, again?: boolean];
const GROUPS: { name: string; scenes: Scene[] }[] = [
  { name: 'Teamwork', scenes: [['The Avengers', '“We have a Hulk.”'], ['Endgame', '“Assemble!”'], ['Guardians', '“We…are…Groot.”'], ['Black Panther', '“the wise build bridges”']] },
  { name: 'Ethics', scenes: [['No Way Home', '“great responsibility”'], ['Age of Ultron', '“didn’t think it through”'], ['Infinity War', '“We don’t trade lives”']] },
  { name: 'Ingenuity', scenes: [['Black Panther', 'Shuri’s lab'], ['Doctor Strange', '“I’ve come to bargain.”']] },
  { name: 'Perseverance', scenes: [['The First Avenger', '“I can do this all day.”'], ['Doctor Strange', 'the same scene again', true]] },
];

export const moments: Drawing = {
  alt: 'The 11 scenes of the report by principle. Teamwork: The Avengers, Endgame, Guardians of the Galaxy and Black Panther at the U.N. Ethics: No Way Home, Age of Ultron and Infinity War. Ingenuity: Black Panther in Shuri’s lab and Doctor Strange. Perseverance: The First Avenger, and Doctor Strange again. Iron Man stands for purpose, which is none of the four.',
  draw(s) {
    const gap = s.pick(16, 12), w = s.pick((672 - 3 * 16) / 4, 150), h = 46, step = h + 10;
    const group = (s: Sheet, x: number, y: number, name: string, scenes: Scene[], fill: 'amber' | 'white' = 'amber') => {
      s.text(x, y + 8, name, { size: 13.5, weight: 600, anchor: 'start' });
      scenes.forEach(([film, words, again], i) => s.box(x, y + 24 + i * step, w, h, { fill, label: film, sub: words, dash: again, faint: again, size: 13.5 }));
      return y + 24 + scenes.length * step - 10;
    };
    const iron: Scene[] = [['Iron Man', '“don’t waste your life”']];
    if (s.narrow) {
      const second = w + gap;
      const low = Math.max(group(s, 0, 0, GROUPS[0].name, GROUPS[0].scenes), group(s, second, 0, GROUPS[1].name, GROUPS[1].scenes)) + 26;
      const end = Math.max(group(s, 0, low, GROUPS[2].name, GROUPS[2].scenes), group(s, second, low, GROUPS[3].name, GROUPS[3].scenes)) + 26;
      return group(s, 0, end, 'None of the four', iron, 'white') + 2;
    }
    GROUPS.forEach(({ name, scenes }, i) => group(s, i * (w + gap), 0, name, scenes));
    return group(s, 3 * (w + gap), 3 * step, 'None of the four', iron, 'white') + 2;
  },
};
