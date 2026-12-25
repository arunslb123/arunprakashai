import type { Drawing, Fill } from './kit.ts';

// The drawings of "Simulating a classroom with CrewAI agents".
// Amber is the teacher, blue a student and white the words that go from one task to the next.

const TASKS: [task: string, who: string, fill: Fill][] = [
  ['teach1', 'Teacher', 'amber'],
  ['question1', 'Advanced\nstudent 1', 'blue'],
  ['question2', 'Advanced\nstudent 2', 'blue'],
  ['question3', 'Intermediate\nstudent 1', 'blue'],
  ['question4', 'Intermediate\nstudent 2', 'blue'],
  ['question5', 'Beginner', 'blue'],
  ['teach2', 'Teacher', 'amber'],
];
const PASSED = ['the lesson', 'a question', 'the same\nquestion', 'a question', 'a question', 'an answer'];
/** When a task starts, in seconds, and when it hands its words on. The first two take longer. The last also gets the summary. */
const start = (i: number) => i * 0.9 + Math.min(i, 2) * 0.5, handed = (i: number) => (i < 6 ? start(i + 1) - 0.5 : 8.1);

export const relay: Drawing = {
  alt: 'Seven tasks run one after the other. The teacher writes the lesson and hands it to advanced student 1, whose question goes to advanced student 2, who hands on the same question. It goes on through two intermediate students to the beginner, who hands an answer to the teacher. The teacher also has a summary of its first lesson, and writes the final script.',
  draw(s) {
    if (s.narrow) {
      const x = 92, w = 104, h = 32, step = 62, right = 230;
      TASKS.forEach(([task, who, fill], i) => {
        const y = i * step;
        s.lit(s.box(x, y, w, h, { fill, label: task }), start(i) + (i < 6 ? -0.15 : 0.75), handed(i));
        const lines = who.split('\n').length;
        s.text(x - 10, y + h / 2 - (lines - 1) * 8, who, { size: 12.5, anchor: 'end' });
        if (i === 6) return;
        s.arrow([[x + w / 2, y + h + 5], [x + w / 2, y + step - 6]]);
        s.move([[x + w / 2, y + h + 3], [x + w / 2, y + step]], { at: handed(i), seconds: 0.5 });
        s.at(handed(i), () => s.text(x + w / 2 - 10, y + h + 15, PASSED[i].replace('\n', ' '), { size: 12.5, anchor: 'end', tone: 'soft' }));
      });
      const from = h / 2, to = 6 * step + h / 2, kept: [number, number][] = [[x + w + 5, from], [right, from], [right, to], [x + w + 6, to]];
      s.arrow(kept, { dash: true });
      s.move(kept, { at: start(6), seconds: 0.9 });
      s.text(right + 8, (from + to) / 2 - 24, 'the teacher\nkeeps a\nsummary of\nits lesson', { size: 12.5, anchor: 'start' });
      const end = 6 * step + h;
      s.arrow([[x + w / 2, end + 5], [x + w / 2, end + 24]]);
      s.move([[x + w / 2, end], [x + w / 2, end + 30]], { at: handed(6), seconds: 0.5 });
      s.at(handed(6) + 0.4, () => s.box(x - 20, end + 30, w + 40, 34, { fill: 'green', label: 'the final script' }), { faint: true });
      return end + 66;
    }
    const w = 76, gap = (s.W - 7 * w) / 6, x = (i: number) => i * (w + gap), top = 90, h = 40;
    TASKS.forEach(([task, who, fill], i) => {
      s.lit(s.box(x(i), top, w, h, { fill, label: task, size: 13 }), start(i) + (i < 6 ? -0.15 : 0.75), handed(i));
      const lines = who.split('\n').length;
      s.text(x(i) + w / 2, top - 16 - (lines - 1) * 16.5, who, { size: 12.5 });
      if (i === 6) return;
      s.arrow([[x(i) + w + 5, top + h / 2], [x(i + 1) - 6, top + h / 2]]);
      s.move([[x(i) + w + 3, top + h / 2], [x(i + 1), top + h / 2]], { at: handed(i), seconds: 0.5 });
      s.at(handed(i), () => s.text(x(i) + w + gap / 2, top + h + 18, PASSED[i], { size: 12.5, tone: 'soft' }));
    });
    const a = x(0) + w / 2, b = x(6) + w / 2, kept: [number, number][] = [[a, top - 32], [a, 22], [b, 22], [b, top - 32]];
    s.arrow(kept, { dash: true });
    s.move(kept, { at: start(6), seconds: 0.9 });
    s.text(s.W / 2, 8, 'the teacher keeps a summary of its own lesson', { size: 13 });
    s.arrow([[b, top + h + 6], [b, top + h + 40]]);
    s.move([[b, top + h], [b, top + h + 46]], { at: handed(6), seconds: 0.5 });
    s.at(handed(6) + 0.4, () => s.box(s.W - 118, top + h + 46, 118, 36, { fill: 'green', label: 'the final script' }), { faint: true });
    return top + h + 84;
  },
};

const SCRIPT: [title: string, from: string[]][] = [
  ['The Essence of Deep Learning', ['Understanding the Basics', 'Why Deep Learning?']],
  ['Key Components and Challenges', ['Key Components', 'Challenges and Solutions']],
  ['Addressing\nEnvironmental Concerns', []],
  ['Ethical Considerations and\nFuture Potential', ['Ethics and\nFuture Perspectives']],
  ['Continuous Learning\nand Exploration', ['Conclusion']],
];

export const sources: Drawing = {
  alt: 'The five sections of the final script. Four of them have the same subjects as the first lesson. Only the third, Addressing Environmental Concerns, is new, and its four points come from the beginner’s answer: efficient algorithms, pruning and quantization, renewable energy and transfer learning. Questions 1 to 4 did not reach the teacher.',
  draw(s) {
    const top = 28, row = 52;
    if (s.narrow) {
      const gap = 10;
      s.text(0, 8, 'Sections of the final script', { anchor: 'start', weight: 600, size: 13.5 });
      SCRIPT.forEach(([title, from], i) => s.box(0, top + i * (row + gap), s.W, row, { fill: from.length ? 'amber' : 'blue', label: title.replace('\n', ' '), sub: from.length ? 'from the first lesson' : 'from the beginner’s answer' }));
      const y = top + 5 * (row + gap) + 14;
      s.box(0, y, s.W, row, { fill: 'none', dash: true, label: 'Questions 1 to 4', sub: 'the teacher never saw them' });
      return y + row + 2;
    }
    const a = 193, b = 248, c = 170, xb = 217, xc = s.W - c, gap = 12;
    s.text(0, 8, 'The first lesson', { anchor: 'start', weight: 600, size: 13.5 });
    s.text(xb, 8, 'The final script', { anchor: 'start', weight: 600, size: 13.5 });
    s.text(xc, 8, 'From the students', { anchor: 'start', weight: 600, size: 13.5 });
    SCRIPT.forEach(([title, from], i) => {
      const y = top + i * (row + gap), each = (row - (from.length - 1) * 4) / from.length;
      from.forEach((name, n) => {
        const box = s.box(0, y + n * (each + 4), a, each, { fill: 'amber', label: name, size: 13, weight: 400 });
        s.line([[a + 4, box.right[1]], [xb - 4, box.right[1]]]);
      });
      s.box(xb, y, b, row, { fill: from.length ? 'amber' : 'blue', label: title, size: 13.5 });
    });
    const y = top + 2 * (row + gap) + row / 2;
    s.box(xc, y - 48, c, 96, { fill: 'blue', label: 'The beginner’s answer', sub: 'efficient algorithms\npruning, quantization\nrenewable energy\ntransfer learning', size: 13.5 });
    s.arrow([[xc - 5, y], [xb + b + 6, y]]);
    const low = top + 4 * (row + gap);
    s.box(xc, low, c, row, { fill: 'none', dash: true, label: 'Questions 1 to 4', sub: 'never reached the teacher', size: 13.5 });
    return low + row + 2;
  },
};
