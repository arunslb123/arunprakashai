// "Will it run on my machine, and how fast?" The reader sets the memory of the card, the free RAM and the kind of machine.
// The figure puts the 172 GiB of the file into them and divides what one token has to read by the speed of the memory it is in.
// All of it is that one division. The sizes are those of the file, the measured speeds are from the tests in the post.
import { choices, make, settings, slider } from '../demo';

const GiB = 2 ** 30, EXPERT = 8_749_056, LAYERS = 75, LOOPED = 28, PICKS = 8;
/** What every token uses besides experts, the table of input tokens (always in RAM), and the experts of one layer. In GiB. */
const SHARED = 14.9, INPUT = 0.9, LAYER = (256 * EXPERT) / GiB;
/** What has to stay free for the context and llama.cpp itself. With it, a 16 GiB card holds 14.3 GiB of the file, as in our run by hand. */
const ROOM = 1.7;
const ANSWER = 128;

type Kind = 'server' | 'desktop';
/** Bytes per second in the best case, as in the post: a quarter of an EPYC 9005 chip and the disk we measured, or two channels of DDR5-5600 and a fast SSD. */
const SPEED: Record<Kind, { ram: number; disk: number; name: string; diskName: string }> = {
  server: { ram: 153.5, disk: 0.334, name: 'our Colab server', diskName: 'Colab’s disk' },
  desktop: { ram: 89.6, disk: 7.45, name: 'a desktop PC', diskName: 'a fast SSD' },
};
const CARDS = [8, 16, 24, 48, 96], RAM = [32, 64, 96, 128, 162, 192];
/** For how many layers the experts go on the card too. On 96 GB it is what we ran. The layers that run twice come first. */
const ONCARD: Record<number, number> = { 8: 0, 16: 0, 24: 3, 48: 15, 96: 35 };

type State = { kind: Kind; card: number; ram: number };
type Run = State & { name: string; speed: number; says: string };
const RUNS: Run[] = [
  { kind: 'server', card: 16, ram: 162, name: '16 GiB card', speed: 9.8, says: 'Tuned by hand. 7.1 on automatic' },
  { kind: 'server', card: 96, ram: 96, name: 'Whole card', speed: 17.2, says: '20 to 23 with 162 GiB of RAM' },
  { kind: 'server', card: 16, ram: 64, name: 'Only 64 GiB of RAM', speed: 0.07, says: 'One answer, about 14 seconds for each token' },
];

function work({ kind, card, ram }: State) {
  const layers = ONCARD[card], twice = Math.min(layers, LOOPED);
  const shared = Math.min(SHARED, card - ROOM), left = SHARED - shared; // what of the shared parts has to stay in RAM
  const onCard = shared + layers * LAYER, first = INPUT + left; // first: what goes into RAM before any expert, because every token needs it
  const waits = (LAYERS - layers) * LAYER, fit = Math.min(waits, ram - first), inRam = first + fit, onDisk = waits - fit;
  const uses = (LAYERS - layers + LOOPED - twice) * PICKS; // experts one token takes from RAM or disk
  const share = onDisk / waits, speed = SPEED[kind], experts = (uses * EXPERT) / 1e9; // GB
  const fromRam = experts * (1 - share) + (left * GiB) / 1e9, fromDisk = experts * share, ramTime = fromRam / speed.ram, diskTime = fromDisk / speed.disk;
  return { layers, left, onCard, inRam, onDisk, uses, share, fromRam, fromDisk, ramTime, diskTime, time: ramTime + diskTime };
}

/** 21, 9.8 or 0.08: as many digits as such a rough sum can carry. */
const rate = (value: number) => (value >= 10 ? String(Math.round(value)) : value >= 1 ? value.toFixed(1) : value.toFixed(2));
const span = (seconds: number) => {
  if (seconds < 0.0005) return '0';
  if (seconds < 0.995) return `${Math.round(seconds * 1000)} ms`;
  return seconds < 99.5 ? `${seconds < 9.95 ? seconds.toFixed(1) : Math.round(seconds)} s` : `${Math.round(seconds / 60)} min`;
};
/** A place on a scale from 0.01 to 100 tokens per second on which every step to the right is ten times as fast. */
const at = (value: number) => `${((Math.log10(Math.min(100, Math.max(0.01, value))) + 2) / 4) * 100}%`;

function demo(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  const state: State = { kind: 'server', card: 16, ram: 162 };
  const find = <T extends HTMLElement = HTMLElement>(name: string) => panel.querySelector<T>(`[data-is="${name}"]`)!;
  const say = (name: string, text: string) => { find(name).textContent = text; };
  const result = make('p', 'unseen');
  result.setAttribute('aria-live', 'polite');

  const kinds = choices<Kind>('Machine', [['server', 'Our Colab server'], ['desktop', 'A desktop PC']], state.kind, kind => set({ kind }));
  const cards = choices('Memory of the graphics card', CARDS.map(size => [String(size), size === 8 ? '8 GiB' : String(size)] as const), String(state.card), size => set({ card: Number(size) }));
  const ram = slider('Free RAM', RAM, RAM.indexOf(state.ram), size => `${size} GiB`, size => set({ ram: size }));
  const controls = settings(['Machine', kinds], ['Card', cards], ['Free RAM', ram]);

  /* The three runs we can check the sum with. */
  const runs = find('runs');
  const jumps = RUNS.map(run => {
    const button = make('button', '', run.name);
    button.addEventListener('click', () => {
      (kinds.children[run.kind === 'server' ? 0 : 1] as HTMLElement).click();
      (cards.children[CARDS.indexOf(run.card)] as HTMLElement).click();
      const input = ram.querySelector('input')!;
      input.value = String(RAM.indexOf(run.ram));
      input.dispatchEvent(new Event('input'));
    });
    return button;
  });
  runs.replaceChildren(make('span', '', 'Runs we timed'), ...jumps);

  let pause = 0;
  function set(change: Partial<State>) {
    Object.assign(state, change);
    show();
    clearTimeout(pause);
    pause = window.setTimeout(() => {
      const { time } = work(state), run = measured();
      result.textContent = `${SPEED[state.kind].name}, a card of ${state.card} GiB, ${state.ram} GiB of free RAM: at most ${rate(1 / time)} tokens per second.${run ? ` We measured ${run.speed}.` : ''}`;
    }, 400);
  }
  /** The run with these settings. More RAM than the model fills doesn't make it another machine. */
  const measured = () => RUNS.find(run => run.kind === state.kind && run.card === state.card && (run.ram === state.ram || (state.ram > run.ram && !work(run).onDisk)));

  function show() {
    const { layers, left, onCard, inRam, onDisk, uses, share, fromRam, fromDisk, ramTime, diskTime, time } = work(state);
    const speed = SPEED[state.kind], run = measured(), most = 1 / time;
    for (const [name, size] of [['card', onCard], ['ram', inRam], ['disk', onDisk]] as const) {
      find(`${name}-bar`).style.width = `${(size / (onCard + inRam + onDisk)) * 100}%`;
      find(`${name}-bar`).hidden = size < 0.05;
      say(`${name}-size`, `${Math.round(size)} GiB`);
    }
    say('ram-reads', `${fromRam.toFixed(1)} GB`); say('ram-speed', `${Math.round(speed.ram)} GB/s`); say('ram-time', span(ramTime));
    say('disk-reads', `${fromDisk.toFixed(1)} GB`); say('disk-speed', `${speed.disk === 0.334 ? '0.33' : speed.disk.toFixed(1)} GB/s`); say('disk-time', span(diskTime));
    say('time', span(time));
    say('most', `At most ${rate(most)} tokens per second`);
    say('answer', span(ANSWER * time));
    say('measured', run ? String(run.speed) : '–');
    say('measured-says', run ? `measured. ${run.says}` : 'We didn’t test this one');
    find('open').style.width = at(most);
    find('dot').hidden = !run;
    if (run) find('dot').style.left = at(run.speed);
    say('note', share > 0.005
      ? `${Math.round(share * 100)}% of the experts that wait outside the card don’t fit in RAM. So the disk has to bring ${Math.round(share * 100)}% of those a token reads.`
      : left > 0.05 && left < 1
        ? `The card holds nearly all that every token uses. The last ${left.toFixed(1)} GiB waits in RAM with the experts, and each token reads ${uses} of those.`
      : left >= 1
        ? `The card is too small for the parts that every token uses. ${left.toFixed(0)} GiB of them wait in RAM as well, so there is more to read.`
        : layers
          ? `The card has room for the experts of ${layers} layers too. That leaves ${uses} experts to read from RAM for each token.`
          : 'The card holds what every token uses. All the experts wait in RAM, and each token reads 824 of them.');
    jumps.forEach((button, i) => button.setAttribute('aria-pressed', String(RUNS[i] === run)));
  }

  panel.prepend(controls);
  panel.append(result);
  show();
}

for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="colab"]')) demo(figure);
