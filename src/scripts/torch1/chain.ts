// "Who is to blame?": one ride goes through four small boxes, and then the blame comes back through the same boxes.
// Upper road: the numbers on the way forward. Lower road: the blame on the way back. On a phone the two roads lie side by side.
import { calm, make, wait } from '../demo';
import { inSum, num } from './rides';

type Name = 'w' | 'b' | 'x' | 'y';
/** RATE: the learning rate of the nudge. USUAL: the one of the post up to here. TEST: how far a test turn goes, only to measure the slope.
 * The weights after a nudge are kept to two decimals, so that every sum on the screen can be checked. */
const RATE = 0.01, USUAL = 0.05, TEST = 0.01, two = (value: number) => Math.round(value * 100) / 100;

const INPUTS: Record<Name, { label: string; name: string; from: number; to: number; step: number; unit: string }> = {
  w: { label: 'w', name: 'The weight w', from: 0, to: 5, step: 0.5, unit: '' },
  b: { label: 'b', name: 'The weight b', from: 0, to: 5, step: 0.5, unit: '' },
  x: { label: 'floors', name: 'Floors of this ride', from: 1, to: 6, step: 1, unit: '' },
  y: { label: 'stopwatch', name: 'Seconds on the stopwatch', from: 2, to: 24, step: 1, unit: ' s' },
};

/** The chain from left to right: numbers, and the boxes between them. */
const NODES = ['x', 'times', 'product', 'plus', 'guess', 'minus', 'error', 'square', 'loss'] as const;
const LABELS: Record<string, string> = { x: 'floors', product: 'w × floors', guess: 'guess', error: 'error', loss: 'loss', w: 'weight w', b: 'weight b', y: 'stopwatch' };
const SIGNS: Record<string, [sign: string, name: string]> = { times: ['×', 'times'], plus: ['+', 'plus'], minus: ['−', 'minus'], square: ['( )²', 'square'] };
const SIDE: Record<string, Name> = { times: 'w', plus: 'b', minus: 'y' };
/** What is coral on the way forward too: how wrong the guess is. */
const WRONG = new Set<string>(['error', 'loss']);
type Node = (typeof NODES)[number] | Name;

type Sum = (string | [look: string, number: string, name: string])[];
type Step = { at: Node; go: [from: Node, to: Node][]; bring?: [from: Node, to: Node][]; sum: Sum; say: string; text: string };

const ARROW = '<svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"/></svg>';

export function chain(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  const value: Record<Name, number> = { w: 2, b: 1, x: 4, y: 14 };
  let at = 0, turn = 0, moving = false, was: number | undefined; // moving: the numbers of the next step are on their way

  /* the picture: a node has an upper half for its number and a lower half for its blame */
  const road = make('div', 'road'), node = {} as Record<Node, { box: HTMLElement; front: HTMLElement; back: HTMLElement }>, roads: Record<string, [front: HTMLElement, back: HTMLElement]> = {};
  const half = (look: string, name = '') => { const box = make('span', look); if (name) box.append(make('small', '', name)); box.append(make('b')); return box; };
  function place(name: Node, look: string, column: number, label: string) {
    const box = make('div', `node ${look} ${name}`), front = half('front', label), back = half('back');
    box.style.setProperty('--i', String(column));
    box.append(front, back);
    road.append(box);
    node[name] = { box, front: front.querySelector('b')!, back: back.querySelector('b')! };
  }
  function wires(name: string, look: string, column: number, both: boolean) {
    const box = make('div', `wires ${look}`), lanes = ['front', 'back'].map(lane => { const part = make('i', lane); part.innerHTML = ARROW; return part; });
    box.style.setProperty('--i', String(column));
    box.append(lanes[0], ...(both ? [lanes[1]] : []));
    road.append(box);
    roads[name] = [lanes[0], lanes[1]];
  }
  NODES.forEach((name, i) => {
    const column = 2 * i + 1;
    if (i) wires(`${NODES[i - 1]} ${name}`, 'along', column - 1, i > 1);
    if (name in SIGNS) {
      place(name, 'step', column, SIGNS[name][1]);
      node[name].front.textContent = SIGNS[name][0];
      node[name].front.classList.add('sign');
      const side = SIDE[name];
      if (side) { place(side, `aside ${side === 'y' ? 'clock' : 'weight'}`, column, LABELS[side]); wires(`${side} ${name}`, 'across', column, side !== 'y'); }
    } else place(name, name === 'x' ? 'data' : WRONG.has(name) ? 'made wrong' : 'made', column, LABELS[name]);
  });
  road.setAttribute('role', 'img');

  /** Every number of the chain, there and back. */
  function run({ w, b, x, y } = value) {
    const product = w * x, guess = product + b, error = guess - y, loss = error ** 2, back = 2 * error;
    return { product, guess, error, loss, back, blameW: back * x, blameB: back };
  }

  function steps(): Step[] {
    const { w, b, x, y } = value, { product, guess, error, loss, back, blameW, blameB } = run(), up = run({ ...value, w: w + TEST }), down = run({ ...value, w: w - TEST });
    const right = Math.abs(error) < 1e-9, how = right ? 'The guess is exactly right.' : `The guess is ${num(Math.abs(error))} seconds too ${error < 0 ? 'low' : 'high'}.`;
    // Near the bottom of the bowl a turn to one side says too little, so there we turn to both sides.
    const near = Math.abs(error) < 0.5, [change, way, digits] = near ? [up.loss - down.loss, 2 * TEST, 2] : [up.loss - loss, TEST, 1];
    const tried = right ? `Turn w a little up or a little down, to ${num(w + TEST)} or ${num(w - TEST)}: both times the loss goes from 0 to ${num(up.loss, 4)}. It rises on both sides, so this is the bottom of the bowl. The slope is 0, as the way back said.`
      : near ? `We are close to the bottom of the bowl, so we turn w to both sides. At ${num(w + TEST)} the loss is ${num(up.loss, 4)}, and at ${num(w - TEST)} it is ${num(down.loss, 4)}. The slope is ${num(blameW)}, as the way back said.`
      : `Turn w from ${num(w)} to ${num(w + TEST)} and go forward again: the loss goes from ${num(loss)} to ${num(up.loss, 3)}. So the slope is about ${num(change / way, 1)}, and the way back said ${num(blameW)}.`;
    return [
      { at: 'times', go: [['x', 'times'], ['w', 'times']], bring: [['times', 'product']], say: 'Forward through “times”.', sum: [['violet', num(w), 'weight w'], '×', ['blue', num(x), 'floors'], '=', ['green', num(product), 'goes on']], text: `${num(x)} ${x === 1 ? 'floor comes' : 'floors come'} in, and the weight w is ${num(w)}. The box multiplies them and passes on ${num(product)}.` },
      { at: 'plus', go: [['product', 'plus'], ['b', 'plus']], bring: [['plus', 'guess']], say: 'Forward through “plus”.', sum: [['green', num(product), 'comes in'], '+', ['violet', num(b), 'weight b'], '=', ['green', num(guess), 'the guess']], text: `The box adds the weight b. That makes the guess: this ride takes ${num(guess)} seconds.` },
      { at: 'minus', go: [['guess', 'minus'], ['y', 'minus']], bring: [['minus', 'error']], say: 'Forward through “minus”.', sum: [['green', num(guess), 'the guess'], '−', ['', num(y), 'stopwatch'], '=', ['coral', num(error), 'the error']], text: `The stopwatch said ${num(y)} seconds. ${how}` },
      { at: 'square', go: [['error', 'square']], bring: [['square', 'loss']], say: 'Forward through “square”.', sum: [['coral', num(error), 'the error'], '×', ['coral', inSum(error), 'the error'], '=', ['coral', num(loss), 'the loss']], text: `The error times itself is the loss.${was === undefined ? '' : ` Before the nudge it was ${num(was)}.`} That is the end of the way forward. What would the loss do if we turned w or b a little? We go back to find out.` },
      { at: 'square', go: [['loss', 'square']], bring: [['square', 'error']], say: 'Back through “square”.', sum: [['coral', '1', 'blame of the loss'], '×', ['amber', num(back), `slope of the box: 2 × ${inSum(error)}`], '=', ['coral', num(back), 'blame of the error']], text: `The way back starts with a 1: when the loss moves by 1, the loss moves by 1. ${right ? 'If the error moves by 0.01 away from 0, the loss hardly moves at all. So the slope of this box is 0, and no blame goes back.' : `If the error goes up by 0.01, from ${num(error)} to ${num(error + TEST)}, the loss ${back < 0 ? 'falls' : 'grows'} by about ${num(Math.abs(back) * TEST, 4)}. That is ${num(Math.abs(back))} times as much, so the slope of this box is ${num(back)}, twice the error.`}` },
      { at: 'minus', go: [['error', 'minus']], bring: [['minus', 'guess']], say: 'Back through “minus”.', sum: [['coral', num(back), 'blame that comes in'], '×', ['amber', '1', 'slope of the box'], '=', ['coral', num(back), 'blame of the guess']], text: 'If the guess goes up by 0.01, the error goes up by 0.01 too. So the slope of this box is 1, and the blame passes through as it is.' },
      { at: 'plus', go: [['guess', 'plus']], bring: [['plus', 'b'], ['plus', 'product']], say: 'Back through “plus”.', sum: [['coral', num(back), 'blame that comes in'], '×', ['amber', '1', 'slope of the box'], '=', ['coral', num(blameB), 'blame of b']], text: `If b goes up by 0.01, the guess goes up by 0.01 too, so the slope is 1. So b has its blame: ${num(blameB)}. The ${num(product)} gets the same ${num(back)}, and we take that on to “times”.` },
      { at: 'times', go: [['product', 'times']], bring: [['times', 'w']], say: 'Back through “times”.', sum: [['coral', num(back), 'blame that comes in'], '×', ['amber', num(x), 'slope of the box: the floors'], '=', ['coral', num(blameW), 'blame of w']], text: `If w goes up by 0.01, the result goes up by ${num(x * TEST)}, because ${num(x)} ${x === 1 ? 'floor comes' : 'floors come'} in. So the slope is ${num(x)}, and w has its blame: ${num(blameW)}. The floors get none: they are data, and nobody turns them.` },
      { at: 'w', go: [], say: 'Check it with a test turn.', sum: [['coral', num(change, near ? 4 : 3), 'change of the loss'], '÷', ['violet', num(way), 'change of w'], '=', ['coral', num(change / way, digits), 'slope for w']], text: `${tried} A test turn needs such a run for every single weight. The way back finds the slopes of all of them at once.` },
    ];
  }

  /* the buttons, the sum of the box at work, and what it means */
  const task = make('p', 'task'), key = make('p', 'key'), acts = make('p', 'acts'), next = make('button', 'act'), all = make('button', 'act plain'), back = make('button', 'act plain', 'One back');
  for (const [look, text] of [['green', 'guess'], ['coral', 'error, loss and blame'], ['amber', 'slope of a box']]) { const item = make('span'); item.append(make('i', look), text); key.append(item); }
  acts.append(next, back, all);
  const sum = make('p', 'sum'), look = make('p', 'look'), said = make('p', 'unseen');
  said.setAttribute('aria-live', 'polite');

  function fill() {
    const { product, guess, error, loss, back: blame, blameW, blameB } = run();
    const front: [Node, number, number][] = [['x', value.x, 0], ['w', value.w, 0], ['b', value.b, 0], ['y', value.y, 0], ['product', product, 1], ['guess', guess, 2], ['error', error, 3], ['loss', loss, 4]];
    for (const [name, number, from] of front) { const there = at >= from; node[name].front.textContent = there ? num(number) : ''; node[name].box.classList.toggle('there', there); }
    const behind: [Node, string, number][] = [['loss', '1', 5], ['square', `× ${num(blame)}`, 5], ['error', num(blame), 5], ['minus', '× 1', 6], ['guess', num(blame), 6], ['plus', '× 1', 7], ['b', num(blameB), 7], ['product', num(blame), 7], ['times', `× ${num(value.x)}`, 8], ['w', num(blameW), 8]];
    for (const [name, text, from] of behind) { const there = at >= from; node[name].back.textContent = there ? text : ''; node[name].back.classList.toggle('tight', text.length > 6); node[name].box.classList.toggle('back', there); }
    const lanes: [string, number, number][] = [['x times', 1, 99], ['w times', 1, 8], ['times product', 1, 8], ['product plus', 2, 7], ['b plus', 2, 7], ['plus guess', 2, 7], ['guess minus', 3, 6], ['y minus', 3, 99], ['minus error', 3, 6], ['error square', 4, 5], ['square loss', 4, 5]];
    const there = [`${num(value.w)} × ${num(value.x)} = ${num(product)}`, `${num(product)} + ${num(value.b)} = ${num(guess)}`, `${num(guess)} − ${num(value.y)} = ${num(error)}`, `the square of ${num(error)} is ${num(loss)}`].slice(0, at);
    const home = [`the error has the blame ${num(blame)}`, `the guess ${num(blame)}`, `the weight b ${num(blameB)}`, `the weight w ${num(blameW)}`].slice(0, Math.max(0, at - 4));
    road.setAttribute('aria-label', `A chain of four boxes: times, plus, minus, square.${there.length ? ` Forward: ${there.join(', ')}.` : ''}${home.length ? ` Back: ${home.join(', ')}.` : ''}`);
    for (const [name, there, gone] of lanes) { roads[name][0].classList.toggle('on', at >= there); roads[name][1].classList.toggle('on', at >= gone); }
  }
  const parts = (sums: Sum) => sums.map(part => {
    if (typeof part === 'string') return make('i', '', part);
    const box = make('span', part[0]);
    box.append(make('b', '', part[1]), make('span', '', part[2]));
    return box;
  });

  function show(speak = true) {
    const list = steps(), now = list[at - 1], ready = at === 0, end = at === list.length;
    fill();
    for (const { box } of Object.values(node)) box.classList.remove('now');
    if (now) node[now.at].box.classList.add('now');
    task.textContent = ready ? (was === undefined ? 'Press “Next step” and go through the chain, one box at a time.' : 'Both weights are turned. Go through again: is the loss smaller now?') : end ? 'Now turn both weights against their blame, or change a number below.' : at < 4 ? 'Forward: every box makes one number out of what comes in.' : at === 4 ? 'The loss is there. Which way should w and b turn?' : 'Back: blame that comes in × slope of the box = blame that goes out.';
    if (now) sum.replaceChildren(...parts(now.sum));
    else {
      const { w, b } = value;
      sum.replaceChildren(...parts([['violet', num(w), 'weight w'], '×', ['blue', num(value.x), 'floors'], '+', ['violet', num(b), 'weight b'], '=', ['later', '?', 'the guess']]));
    }
    look.replaceChildren(make('b', '', now ? now.say : was === undefined ? 'One ride.' : 'After the nudge.'), ` ${now ? now.text : was === undefined ? `${num(value.x)} floors took ${num(value.y)} seconds. The weights stand at ${num(value.w)} and ${num(value.b)}. What does the model guess, how wrong is it, and which way should the weights turn?` : nudged}`);
    next.textContent = end ? 'Nudge w and b' : 'Next step';
    all.textContent = end ? 'Start again' : 'All steps';
    back.disabled = ready;
    if (speak) said.textContent = `${look.textContent} ${sum.textContent}`;
  }

  /** A number that travels from one node to another, on the upper or the lower road. */
  async function fly(from: Node, to: Node, side: 'front' | 'back', text: string, time: number) {
    const colour = side === 'back' || WRONG.has(from) || WRONG.has(to) ? 'coral' : from === 'w' || from === 'b' ? 'violet' : from === 'x' ? 'blue' : from === 'y' ? 'white' : 'green';
    const field = road.getBoundingClientRect(), chip = make('span', `fly ${colour}`, text);
    const [transform, end] = [from, to].map(name => { const box = node[name][side].getBoundingClientRect(); return `translate(${box.left + box.width / 2 - field.left}px, ${box.top + box.height / 2 - field.top}px) translate(-50%, -50%)`; });
    road.append(chip);
    await chip.animate([{ transform }, { transform: end }], { duration: time, easing: 'ease-in-out', fill: 'forwards' }).finished.catch(() => undefined);
    chip.remove();
  }
  function still() {
    turn++;
    moving = false;
    for (const chip of road.querySelectorAll('.fly')) for (const run of chip.getAnimations()) run.cancel();
  }

  /** One box: its numbers come in, and then its result goes out. */
  async function step(time = 420) {
    const mine = ++turn, { at: here, go, bring = [] } = steps()[at], side = at < 4 ? 'front' : 'back';
    if (!calm.matches) {
      moving = true;
      for (const [name, { box }] of Object.entries(node)) box.classList.toggle('now', name === here);
      if (at === 4) { node.loss.back.textContent = '1'; node.loss.box.classList.add('back'); }
      await Promise.all(go.map(([from, to]) => fly(from, to, side, node[from][side].textContent!, time)));
      if (mine !== turn) return;
      moving = false;
    }
    at++;
    show();
    if (calm.matches) return;
    // The result has its place already, but it can't be seen there until it arrives.
    await Promise.all(bring.map(async ([from, to]) => {
      const place = node[to][side];
      place.style.visibility = 'hidden';
      await fly(from, to, side, place.textContent!, time);
      place.style.removeProperty('visibility');
    }));
  }

  let nudged = '';
  function nudge() {
    const { loss, blameW, blameB } = run(), before = { ...value };
    was = loss;
    value.w = two(value.w - RATE * blameW);
    value.b = two(value.b - RATE * blameB);
    nudged = `w went from ${num(before.w)} to ${num(value.w)}, because ${num(before.w)} − ${RATE} × ${inSum(blameW)} = ${num(before.w - RATE * blameW, 3)}. In the same way b went from ${num(before.b)} to ${num(value.b)}. The loss was ${num(loss)}. (The learning rate is ${RATE} here. With the ${USUAL} from before, a ride of 4 floors or more would jump over the goal.)`;
    at = 0;
    set();
    show();
  }

  next.addEventListener('click', () => {
    const quick = moving, last = steps().length;
    still();
    // A quick reader doesn't wait for the numbers: that step is done at once.
    if (quick) { at++; show(); if (at === last) return; }
    if (at === last) nudge(); else void step();
  });
  back.addEventListener('click', () => { still(); at = Math.max(0, at - 1); show(); });
  all.addEventListener('click', async () => {
    still();
    const last = steps().length;
    if (at === last) { was = undefined; at = 0; Object.assign(value, { w: 2, b: 1, x: 4, y: 14 }); set(); show(); return; }
    if (calm.matches) { at = last; show(); return; }
    while (at < last) {
      const mine = turn + 1; // the number that this step will have
      await step(300);
      await wait(700);
      if (mine !== turn) return;
    }
  });

  /* the four numbers that the reader can change. Everything that is already on the screen follows. */
  const sliders = (Object.keys(INPUTS) as Name[]).map(name => {
    const { label, name: full, from, to, step, unit } = INPUTS[name], row = make('label', `slide ${name === 'x' ? 'blue' : name === 'y' ? 'grey' : 'violet'}`), input = make('input'), output = make('b');
    Object.assign(input, { type: 'range', min: String(from), max: String(to), step: String(step) });
    input.setAttribute('aria-label', full);
    input.addEventListener('input', () => { still(); value[name] = Number(input.value); was = undefined; set(); show(); });
    row.append(make('span', '', label), input, output);
    return { row, set: () => { input.value = String(value[name]); output.textContent = num(value[name]) + unit; input.setAttribute('aria-valuetext', output.textContent); } };
  });
  const set = () => { for (const each of sliders) each.set(); };
  const numbers = make('div', 'four');
  numbers.append(...sliders.map(({ row }) => row));

  set();
  show(false);
  panel.replaceChildren(task, key, road, acts, sum, look, numbers, said);
}
