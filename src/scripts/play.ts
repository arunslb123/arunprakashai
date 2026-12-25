// Plays the drawings that move, made with src/lib/figures/kit.ts. Each plays once when a reader gets to it, one at a time,
// and ends as the still picture. With "reduce motion" switched on, a drawing only plays when its button is pressed.

type Part = { node: SVGElement; at: number; to: number; faint: boolean; even: boolean; path?: { x: number; y: number; far: number }[] };
type Wipe = { node: SVGRectElement; at: number; seconds: number; side: 'width' | 'height'; full: number };
type Picture = { seconds: number; parts: Part[]; wipes: Wipe[] };

const between = (value: number) => Math.max(0, Math.min(1, value));
const ease = (p: number) => (p < 0.5 ? 2 * p * p : 1 - 2 * (1 - p) ** 2);

function read(svg: SVGSVGElement): Picture {
  const parts = [...svg.querySelectorAll<SVGElement>('[data-at]')].map(node => {
    const { at, to, path, faint, even } = node.dataset;
    let far = 0;
    const points = path?.split(' ').map(point => point.split(',').map(Number)).map(([x, y], i, all) => ({ x, y, far: (far += i ? Math.hypot(x - all[i - 1][0], y - all[i - 1][1]) : 0) }));
    return { node, at: Number(at), to: to ? Number(to) : Infinity, faint: faint !== undefined, even: even !== undefined, path: points };
  });
  const wipes = [...svg.querySelectorAll<SVGRectElement>('[data-wipe]')].map(node => {
    const [at, seconds] = node.dataset.wipe!.split(' ').map(Number), side = node.dataset.down !== undefined ? 'height' as const : 'width' as const;
    return { node, at, seconds, side, full: Number(node.getAttribute(side)) };
  });
  return { seconds: Number(svg.dataset.seconds ?? 0), parts, wipes };
}

/** Puts a picture in the state it has after `time` seconds. */
function show({ parts, wipes }: Picture, time: number) {
  for (const { node, at, to, faint, even, path } of parts) {
    const quick = path ? 0.12 : 0.35, there = Math.min(at > 0 || path ? between((time - at) / quick) : 1, between((to - time) / 0.12));
    node.style.opacity = String(faint ? 0.18 + 0.82 * there : there);
    if (!path || !there) continue;
    const way = between((time - at) / (to - at)), gone = (even ? way : ease(way)) * path.at(-1)!.far, next = Math.max(1, path.findIndex(point => point.far >= gone));
    const [a, b] = [path[next - 1], path[next]], part = b.far > a.far ? (gone - a.far) / (b.far - a.far) : 0;
    node.setAttribute('transform', `translate(${(a.x + (b.x - a.x) * part).toFixed(1)} ${(a.y + (b.y - a.y) * part).toFixed(1)})`);
  }
  for (const { node, at, seconds, side, full } of wipes) node.setAttribute(side, (full * between((time - at) / (seconds || 0.01))).toFixed(1));
}

/** Back to the still picture. */
function rest({ parts, wipes }: Picture) {
  for (const { node } of parts) node.style.removeProperty('opacity');
  for (const { node, side, full } of wipes) node.setAttribute(side, String(full));
}

const calm = matchMedia('(prefers-reduced-motion: reduce)');
const players: Player[] = [];
let busy: Player | undefined;

class Player {
  box: HTMLElement;
  /** Plays by itself when it comes into view: once, and not after the reader has used its controls. */
  waits = !calm.matches;
  seen = false;
  private played = false;
  private pictures: Picture[];
  private button: HTMLButtonElement;
  private slider: HTMLInputElement;
  /** How far it is, from 0 to 1. Both pictures follow, so turning a phone does no harm. */
  private far = 1;
  private last = 0;
  private frame = 0;

  constructor(box: HTMLElement) {
    this.box = box;
    this.pictures = [...box.querySelectorAll('svg')].map(read);
    this.button = box.querySelector('button')!;
    this.slider = box.querySelector('input')!;
    this.button.addEventListener('click', () => {
      this.waits = false;
      if (this.frame) this.stop(); else this.play(this.far < 1 ? this.far : 0);
    });
    this.slider.addEventListener('input', () => {
      this.waits = false;
      this.stop();
      this.go(Number(this.slider.value) / 1000);
    });
    if (this.waits) this.go(0); else this.name();
  }

  get seconds() { return Math.max(...this.pictures.map(picture => picture.seconds)); }

  go(far: number) {
    this.far = between(far);
    this.box.classList.toggle('on', this.far < 1);
    for (const picture of this.pictures) if (this.far < 1) show(picture, this.far * this.seconds); else rest(picture);
    this.slider.value = String(Math.round(this.far * 1000));
    this.slider.setAttribute('aria-valuetext', `${Math.round(this.far * this.seconds)} of ${Math.round(this.seconds)} seconds`);
    this.name();
  }

  play(from = 0) {
    if (busy !== this) busy?.stop();
    busy = this;
    this.waits = false;
    this.played = true;
    this.go(from);
    this.last = performance.now();
    const step = (now: number) => {
      // a page that was in the background goes on where it was
      this.go(this.far + Math.min(100, now - this.last) / 1000 / this.seconds);
      this.last = now;
      if (this.far < 1) this.frame = requestAnimationFrame(step); else this.stop();
    };
    this.frame = requestAnimationFrame(step);
    this.name();
  }

  /** Stops where it is. */
  stop() {
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    if (busy === this) busy = undefined;
    this.name();
    next();
  }

  private name() {
    const text = this.frame ? 'Pause' : this.far === 1 && this.played ? 'Replay' : 'Play';
    if (this.button.textContent !== text) { this.button.textContent = text; this.button.setAttribute('aria-label', `${text} the animation`); }
  }
}

/** Starts the first drawing on screen that has not played yet, unless another one is playing. */
function next() {
  if (!busy) players.find(player => player.seen && player.waits)?.play();
}

const view = new IntersectionObserver(entries => {
  for (const { target, isIntersecting, intersectionRatio, intersectionRect } of entries) {
    const player = players.find(({ box }) => box === target)!;
    player.seen = isIntersecting && (intersectionRatio >= 0.6 || intersectionRect.height >= innerHeight * 0.6);
    // out of sight: it ends, so it never plays to nobody
    if (!isIntersecting && busy === player) { player.stop(); player.go(1); }
  }
  next();
}, { threshold: [0, 0.2, 0.4, 0.6, 0.8] });

export function playDrawings(boxes: Iterable<HTMLElement>) {
  for (const box of boxes) { const player = new Player(box); players.push(player); view.observe(box); }
  addEventListener('beforeprint', () => { busy?.stop(); for (const player of players) player.go(1); });
}
